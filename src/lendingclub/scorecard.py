"""A traditional credit scorecard, and measures of how well a score ranks risk.

Each feature is split into a few bins, and each bin replaced by its weight of evidence
(WoE), ln(share of goods / share of bads), which is higher for safer bins. A logistic
regression on the WoE values then predicts default.
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import ks_2samp
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from lendingclub.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES


class _Bins:
    """Bins of one feature, with the weight of evidence of each.

    Numeric features are split at their quantiles. Levels of a categorical feature with
    under 1% of loans are grouped as `other`. Missing values have a bin of their own.
    """

    def __init__(self, values, bad, n_bins):
        self.numeric = values.name in NUMERIC_FEATURES
        if self.numeric:
            known = values.dropna()
            edges = np.unique(known.quantile(np.linspace(0, 1, n_bins + 1)[1:-1]))
            self.edges = edges[edges < known.max()] if len(known) else edges
            limits = [
                f'{edge:,.0f}' if abs(edge) >= 1000 else f'{edge:.4g}' for edge in self.edges]
            self.labels = (
                [f'up to {limits[0]}']
                + [f'{low} to {high}' for low, high in zip(limits, limits[1:])]
                + [f'over {limits[-1]}'] if limits else ['any'])
        else:
            share = values.value_counts(normalize=True)
            self.labels = [*sorted(share[share >= 0.01].index), 'other']
        self.labels = [*self.labels, 'missing']

        codes = self.codes(values)
        loans = np.bincount(codes, minlength=len(self.labels))
        bads = np.bincount(codes, weights=bad, minlength=len(self.labels))
        # bins with too few loans to measure are neutral
        measured = loans >= 50
        # half a loan is added so that the WoE of a bin without goods or bads is finite
        good_share = (loans - bads + 0.5)/(len(bad) - bad.sum())
        bad_share = (bads + 0.5)/bad.sum()
        self.woe = np.where(measured, np.log(good_share/bad_share), 0.0)
        self.iv = np.where(measured, (good_share - bad_share)*self.woe, 0.0).sum()
        self.table = pd.DataFrame({
            'bin': self.labels, 'loans': loans,
            'bad_rate': bads/np.maximum(loans, 1), 'woe': self.woe,
        })[loans > 0]

    def codes(self, values):
        missing = len(self.labels) - 1
        if self.numeric:
            codes = np.searchsorted(self.edges, values.to_numpy(float), side='left')
        else:
            lookup = {label: i for i, label in enumerate(self.labels[:-1])}
            codes = values.map(lookup).fillna(missing - 1).to_numpy(int)
        return np.where(values.isna(), missing, codes)


class Scorecard(ClassifierMixin, BaseEstimator):
    """WoE logistic regression with the usual steps of feature selection.

    Features are dropped if their information value is below `min_iv`, then if their WoE
    has a correlation above `max_corr` with that of a more informative feature, and lastly
    if their coefficient has the wrong sign, so that safer bins would score worse.
    """

    def __init__(self, n_bins=5, min_iv=0.001, max_corr=0.7, C=np.inf):
        self.n_bins = n_bins
        self.min_iv = min_iv
        self.max_corr = max_corr
        self.C = C

    def fit(self, X, y):
        bad = np.asarray(y, dtype=float)
        self.classes_ = np.array([False, True])
        self.bins_ = {
            col: _Bins(X[col], bad, self.n_bins)
            for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES}
        iv = pd.Series({col: bins.iv for col, bins in self.bins_.items()})
        self.iv_ = iv.sort_values(ascending=False)
        self.dropped_ = {col: 'low information value' for col in iv[iv < self.min_iv].index}

        woe = self._woe(X, [col for col in self.iv_.index if col not in self.dropped_])
        # undefined for a feature with no values in training, which is constant
        corr = woe.corr().abs().fillna(0)
        kept = []
        for col in woe:
            rival = corr.loc[col, kept].idxmax() if kept else None
            if rival is not None and corr.loc[col, rival] > self.max_corr:
                self.dropped_[col] = f'correlated with {rival}'
            else:
                kept.append(col)

        while True:
            self.model_ = self._logistic().fit(woe[kept], bad > 0)
            coef = pd.Series(self.model_.coef_[0], index=kept)
            if coef.max() <= 0 or len(kept) == 1:
                break
            self.dropped_[coef.idxmax()] = 'wrong sign'
            kept.remove(coef.idxmax())
        self.features_ = kept
        self.coef_ = coef
        return self

    def _logistic(self):
        if np.isinf(self.C):
            return LogisticRegression(penalty=None, max_iter=500)
        return LogisticRegression(C=self.C, max_iter=500)

    def _woe(self, X, columns):
        return pd.DataFrame(
            {col: self.bins_[col].woe[self.bins_[col].codes(X[col])] for col in columns},
            index=X.index)

    def transform(self, X) -> pd.DataFrame:
        """WoE of the selected features."""
        return self._woe(X, self.features_)

    def decision_function(self, X):
        return self.model_.decision_function(self.transform(X))

    def predict_proba(self, X):
        return self.model_.predict_proba(self.transform(X))

    def predict(self, X):
        return self.predict_proba(X)[:, 1] > 0.5

    def selection(self) -> pd.DataFrame:
        """Information value of each feature, and whether it was kept."""
        return pd.DataFrame({
            'iv': self.iv_,
            'outcome': [self.dropped_.get(col, 'kept') for col in self.iv_.index],
        }).rename_axis('feature').reset_index()

    def points(self, base=600, base_odds=50, double=20) -> pd.DataFrame:
        """Points for each bin of the selected features. A loan's score is their sum:
        `base` at good:bad odds of `base_odds`, with `double` more points doubling them."""
        factor = double/np.log(2)
        offset = base - factor*np.log(base_odds)
        constant = (offset - factor*self.model_.intercept_[0])/len(self.features_)
        tables = []
        for col in self.features_:
            table = self.bins_[col].table
            points = (constant - factor*self.coef_[col]*table.woe).round().astype(int)
            tables.append(table.assign(points=points).assign(feature=col))
        return pd.concat(tables, ignore_index=True).set_index(['feature', 'bin'])


def build_time_series_cv(df: pd.DataFrame) -> TimeSeriesSplit:
    """Three folds, each testing on a quarter of `df`, which must be in date order."""
    return TimeSeriesSplit(n_splits=3, test_size=len(df.index)//4)


def _fold_auc(model, df, train, test):
    model.fit(df.iloc[train], df.bad.iloc[train])
    auc = roc_auc_score(df.bad.iloc[test], model.decision_function(df.iloc[test]))
    return auc, len(model.features_)


def compare_scorecards(df, settings, cv) -> pd.DataFrame:
    """ROC AUC on each fold of a `Scorecard` with each of `settings`, a list of dicts."""
    folds = list(cv.split(df))
    results = Parallel(n_jobs=4, backend='threading')(
        delayed(_fold_auc)(clone(Scorecard(**params)), df, train, test)
        for params in settings for train, test in folds)
    rows = []
    for i, params in enumerate(settings):
        aucs, sizes = zip(*results[i*len(folds):(i + 1)*len(folds)])
        rows.append({
            **params, 'features': np.mean(sizes),
            **{f'auc_fold_{k}': auc for k, auc in enumerate(aucs, 1)}, 'auc': np.mean(aucs)})
    return pd.DataFrame(rows)


def ranking_power(bad, scores) -> pd.DataFrame:
    """ROC AUC, Gini and KS of each score in the dict `scores`, where higher is riskier."""
    bad = np.asarray(bad)
    rows = {}
    for label, score in scores.items():
        score = np.asarray(score, dtype=float)
        auc = roc_auc_score(bad, score)
        rows[label] = {
            'auc': auc, 'gini': 2*auc - 1,
            'ks': ks_2samp(score[bad], score[~bad], method='asymp').statistic}
    return pd.DataFrame(rows).T


def auc_difference(bad, first, second, repeats=200, seed=0) -> pd.Series:
    """AUC of `first` less that of `second`, with a 95% bootstrap interval."""
    bad, first, second = (np.asarray(x) for x in (bad, first, second))
    seeds = np.random.SeedSequence(seed).spawn(repeats)

    def resample(child):
        i = np.random.default_rng(child).integers(len(bad), size=len(bad))
        return roc_auc_score(bad[i], first[i]) - roc_auc_score(bad[i], second[i])

    draws = Parallel(n_jobs=4, backend='threading')(delayed(resample)(child) for child in seeds)
    lower, upper = np.quantile(draws, [0.025, 0.975])
    return pd.Series({
        'difference': roc_auc_score(bad, first) - roc_auc_score(bad, second),
        'lower': lower, 'upper': upper})


def calibration(bad, predicted, groups=10) -> pd.DataFrame:
    """Predicted and actual default rate by decile of predicted risk."""
    data = pd.DataFrame({'predicted': predicted, 'actual': np.asarray(bad, dtype=float)})
    decile = pd.qcut(data.predicted, groups, labels=range(1, groups + 1)).rename('decile')
    return data.groupby(decile, observed=True).mean()


def assign_bands(risk, sub_grade_rank) -> np.ndarray:
    """Band `risk` from 1 (safest) to 35, putting as many loans in each band as Lending
    Club put in the sub-grade of that rank."""
    order = np.argsort(np.asarray(risk), kind='stable')
    bands = np.empty(len(order), dtype=int)
    bands[order] = np.sort(np.asarray(sub_grade_rank))
    return bands

"""Gradient boosting benchmarks, and estimates of the effect of APR on default.

Every effect is the change in default, in % points, for each extra point of APR.
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import sparse
from scipy.special import expit
from scipy.stats import norm, t as student_t
from sklearn.base import clone
from sklearn.ensemble import (
    HistGradientBoostingClassifier, HistGradientBoostingRegressor)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from lendingclub.features import build_borrower_frame, issue_month


def predict_from_borrower(df, seed=0) -> pd.DataFrame:
    """Out-of-fold predictions of sub-grade and default from what the borrower features
    and issue month say alone. The difference from the actual sub-grade is the part of
    Lending Club's assessment which those features don't explain."""
    X = build_borrower_frame(df).assign(issue_month=issue_month(df))
    cv = KFold(3, shuffle=True, random_state=seed)
    return pd.DataFrame({
        'sub_grade_rank': cross_val_predict(
            HistGradientBoostingRegressor(max_iter=300, random_state=seed),
            X, df.sub_grade_rank, cv=cv),
        'bad': cross_val_predict(
            HistGradientBoostingClassifier(random_state=seed),
            X, df.bad, cv=cv, method='predict_proba')[:, 1],
    }, index=df.index)


def _add_rate(scorecard, df):
    return scorecard.transform(df).assign(int_rate=df.int_rate)


def prepare_rate_folds(df, development, scorecard, cv) -> dict:
    """Scorecard features and APR for each fold of `development`, and for all of `df`.

    The scorecard is refitted, and its features scaled, on the training loans only.
    Returns (X, y, X_test, y_test, APR standard deviation) for each fold.
    """
    def prepare(train, test):
        card = clone(scorecard).fit(train, train.bad)
        scaler = StandardScaler().set_output(transform='pandas')
        X = scaler.fit_transform(_add_rate(card, train))
        X_test = None if test is None else scaler.transform(_add_rate(card, test))
        return X, train.bad, X_test, None if test is None else test.bad, scaler.scale_[-1]

    folds = {
        i: prepare(development.iloc[train], development.iloc[test])
        for i, (train, test) in enumerate(cv.split(development), 1)}
    return {**folds, 'all': prepare(df, None)}


def _logistic(penalty, C):
    if penalty == 'none':
        return LogisticRegression(penalty=None, max_iter=500)
    if penalty == 'l1':
        # this solver visits the coefficients in random order
        return LogisticRegression(penalty='l1', C=C, solver='liblinear', random_state=0)
    return LogisticRegression(penalty=penalty, C=C, max_iter=500)


def _implied_effect(model, X, step):
    """Average change in predicted default from one more point of APR."""
    score = model.decision_function(X)
    return 100*(expit(score + model.coef_[0][-1]*step) - expit(score)).mean()


def rate_penalty_path(folds, penalties) -> pd.DataFrame:
    """Fit the scorecard features and APR for each (penalty, C), where penalty is none,
    l1 or l2.

    Returns the ROC AUC on each fold and, for a refit on all loans, the number of
    features kept, the standardised APR coefficient, its share of the total absolute
    coefficients, and the effect of APR on default which it implies.
    """
    def fit(penalty, C, label):
        X, y, X_test, y_test, scale = folds[label]
        model = _logistic(penalty, C).fit(X, y)
        if label != 'all':
            return {f'auc_fold_{label}': roc_auc_score(y_test, model.decision_function(X_test))}
        coef = model.coef_[0]
        return {
            'features': (coef != 0).sum(), 'rate_coef': coef[-1],
            'rate_share': abs(coef[-1])/max(np.abs(coef).sum(), 1e-12),
            'effect': _implied_effect(model, X, 1/scale)}

    results = Parallel(n_jobs=4, backend='threading')(
        delayed(fit)(penalty, C, label) for penalty, C in penalties for label in folds)
    rows = []
    for i, (penalty, C) in enumerate(penalties):
        row = {'penalty': penalty, 'C': C}
        for result in results[i*len(folds):(i + 1)*len(folds)]:
            row.update(result)
        row['auc'] = np.mean([v for k, v in row.items() if k.startswith('auc_fold')])
        rows.append(row)
    return pd.DataFrame(rows)


def logistic_rate_effect(folds) -> pd.Series:
    """Effect of APR implied by the unpenalised model on all loans, with a 95% interval."""
    X, y, _, _, scale = folds['all']
    model = _logistic('none', None).fit(X, y)
    effect = _implied_effect(model, X, 1/scale)
    design = np.column_stack([np.ones(len(X)), X])
    p = model.predict_proba(X)[:, 1]
    cov = np.linalg.inv((design*(p*(1 - p))[:, None]).T @ design)
    relative = norm.ppf(0.975)*np.sqrt(cov[-1, -1])/model.coef_[0][-1]
    return pd.Series({
        'estimate': effect, 'lower': effect*(1 - relative), 'upper': effect*(1 + relative)})


def _residual_effect(default, rate, clusters, explained) -> pd.Series:
    """Regress what is left of default on what is left of APR, with errors clustered by
    sub-grade."""
    estimate = (rate @ default)/(rate @ rate)
    sums = pd.Series(rate*(default - estimate*rate)).groupby(np.asarray(clusters)).sum()
    n = len(sums)
    margin = student_t.ppf(0.975, n - 1)*np.sqrt(n/(n - 1)*(sums**2).sum())/(rate @ rate)
    return pd.Series({
        'estimate': estimate, 'lower': estimate - margin, 'upper': estimate + margin,
        'rate_explained': explained})


def ols_rate_effect(df, scorecard, sub_grade=False) -> pd.Series:
    """Effect of APR after removing what linear regressions on the controls explain of
    both APR and default.

    The controls are the scorecard features and issue month by term, along with the
    sub-grade by term if `sub_grade`.
    """
    groups = [df.term + df.issue_d.astype(str)]
    if sub_grade:
        groups.append(df.term + df.sub_grade)
    X = sparse.hstack([
        sparse.csr_matrix(scorecard.transform(df).to_numpy()),
        OneHotEncoder().fit_transform(pd.concat(groups, axis=1).to_numpy()),
    ]).tocsr()
    targets = np.column_stack([100.0*df.bad, df.int_rate])
    targets -= targets.mean(axis=0)
    fitted = X @ np.linalg.lstsq((X.T @ X).toarray(), X.T @ targets, rcond=None)[0]
    default, rate = (targets - fitted).T
    return _residual_effect(default, rate, df.sub_grade, 1 - rate.var()/df.int_rate.var(ddof=0))


def dml_rate_effect(df, sub_grade=False, seed=0) -> pd.Series:
    """Effect of APR by double machine learning, where gradient boosting replaces the
    linear regressions of `ols_rate_effect`.

    Folds are shuffled rather than in date order, so that the models see every month.
    `rate_explained` is the out-of-fold share of APR variation explained by the controls:
    the closer to 1, the less is left to estimate the effect from.
    """
    from econml.dml import DML
    from econml.sklearn_extensions.linear_model import StatsModelsLinearRegression

    controls = build_borrower_frame(df).assign(issue_month=issue_month(df))
    if sub_grade:
        controls['sub_grade_rank'] = df.sub_grade_rank
    dml = DML(
        model_y=HistGradientBoostingClassifier(random_state=seed),
        model_t=HistGradientBoostingRegressor(max_iter=300, random_state=seed),
        model_final=StatsModelsLinearRegression(fit_intercept=False),
        discrete_outcome=True,
        cv=KFold(3, shuffle=True, random_state=seed),
        random_state=seed,
        allow_missing=True,
    )
    dml.fit(Y=df.bad.to_numpy(), T=df.int_rate.to_numpy(), X=None,
            W=controls.to_numpy(float), cache_values=True)
    default, rate = (np.ravel(residual) for residual in dml.residuals_[:2])
    # econml's own interval treats loans in the same sub-grade as independent
    return _residual_effect(
        100*default, rate, df.sub_grade, 1 - rate.var()/df.int_rate.var(ddof=0))

"""Model pipelines, feature selection and treatment effects."""

from typing import NamedTuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import (
    HistGradientBoostingClassifier, HistGradientBoostingRegressor)
from sklearn.feature_selection import RFE, VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    KFold, TimeSeriesSplit, cross_val_predict, cross_val_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from lendingclub.features import build_borrower_frame, build_dml_controls


def build_transformer(preproc) -> Pipeline:
    """Preprocess, remove features which are constant in the training data, then scale.

    The coefficient of a constant feature is arbitrary, which does damage if the feature
    varies in later data.
    """
    return Pipeline([
        ('preproc', preproc),
        ('variance', VarianceThreshold()),
        ('scale', StandardScaler()),
    ])


def build_model(preproc, estimator, selector=None) -> Pipeline:
    """Transform as above, optionally select features, then fit `estimator`."""
    steps = build_transformer(preproc).steps
    if selector is not None:
        steps.append(('selector', selector))
    steps.append(('model', estimator))
    return Pipeline(steps)


def build_time_series_cv(df: pd.DataFrame) -> TimeSeriesSplit:
    """Three folds, each testing on a quarter of `df`, which must be in date order."""
    return TimeSeriesSplit(n_splits=3, test_size=int(np.floor(len(df.index)/4)))


def get_coef_frame(model: Pipeline) -> pd.DataFrame:
    """Coefficients of a fitted model, with the source column of each in `grp`."""
    coef = pd.DataFrame({
        'coef': model.named_steps['model'].coef_[0],
        'feat': model[:-1].get_feature_names_out()
    })
    coef = coef.merge(pd.Series(model.feature_names_in_).rename('grp'), how='cross')
    return coef[coef.apply(lambda x: '__'+x.grp in x.feat, axis=1)]


def predict_from_borrower(df, seed=0) -> pd.DataFrame:
    """Out-of-fold predictions of sub-grade and default from what the borrower features
    and issue month say alone. The difference from the actual sub-grade is the part of
    Lending Club's assessment which those features don't explain."""
    X = build_dml_controls(df).drop(columns='sub_grade_rank')
    cv = KFold(3, shuffle=True, random_state=seed)
    return pd.DataFrame({
        'sub_grade_rank': cross_val_predict(
            HistGradientBoostingRegressor(max_iter=300, random_state=seed),
            X, df.sub_grade_rank, cv=cv),
        'bad': cross_val_predict(
            HistGradientBoostingClassifier(random_state=seed),
            X, df.bad, cv=cv, method='predict_proba')[:, 1],
    }, index=df.index)


def score_information(df, cv, seed=0) -> pd.DataFrame:
    """ROC AUC on each fold of gradient boosting given different sets of information."""
    borrower = build_borrower_frame(df)
    grade, rate = df[['sub_grade_rank']], df[['int_logit']]
    sets = {
        'sub-grade': grade,
        'rate': rate,
        'borrower features': borrower,
        'borrower features + rate': borrower.join(rate),
        'borrower features + sub-grade': borrower.join(grade),
        'borrower features + sub-grade + rate': borrower.join(grade).join(rate),
    }
    model = HistGradientBoostingClassifier(random_state=seed)
    scores = pd.DataFrame({
        label: cross_val_score(model, X, df.bad, cv=cv, scoring='roc_auc')
        for label, X in sets.items()
    }).T
    scores.columns = [f'auc_fold_{i}' for i in range(1, len(scores.columns) + 1)]
    return scores.assign(auc=scores.mean(axis=1))


class Split(NamedTuple):
    """Transformed training and test data, with the names of the features kept and of
    those removed for being constant in training."""
    X: np.ndarray
    y: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    features: list
    removed: list


def prepare_folds(df, preproc, cv) -> dict:
    """Transform the data for each fold, using only its training loans to do so.

    Returns a `Split` for each fold, and one trained and tested on all of `df` under
    `all`. `df` must be in date order.
    """
    everything = np.arange(len(df.index))
    splits = {i: split for i, split in enumerate(cv.split(df), 1)}
    splits['all'] = (everything, everything)
    y = df.bad.to_numpy()

    folds = {}
    for label, (train, test) in splits.items():
        transformer = build_transformer(clone(preproc))
        X = transformer.fit_transform(df.iloc[train])
        X_test = X if label == 'all' else transformer.transform(df.iloc[test])
        names = transformer['preproc'].get_feature_names_out()
        kept = transformer['variance'].get_support()
        folds[label] = Split(
            X, y[train], X_test, y[test], list(names[kept]), list(names[~kept]))
    return folds


def constant_features(folds) -> pd.DataFrame:
    """Number of features kept in each fold, and those removed for being constant."""
    return pd.DataFrame({
        label: {'kept': len(split.features), 'removed': ', '.join(split.removed) or 'none'}
        for label, split in folds.items()
    }).T.rename_axis('fold')


def _fit_split(estimator, split):
    """ROC AUC on the test data, and the coefficients (of the selected features, for RFE)."""
    estimator.fit(split.X, split.y)
    auc = roc_auc_score(split.y_test, estimator.decision_function(split.X_test))
    return auc, None if isinstance(estimator, RFE) else estimator.coef_[0]


def _fit_folds(estimators, folds):
    """Fit every estimator on every split, returning a dict of splits for each."""
    results = Parallel(n_jobs=-1)(
        delayed(_fit_split)(clone(estimator), split)
        for estimator in estimators for split in folds.values())
    n = len(folds)
    return [dict(zip(folds, results[i*n:(i + 1)*n])) for i in range(len(estimators))]


def _fold_scores(result):
    scores = {f'auc_fold_{i}': auc for i, (auc, _) in result.items() if i != 'all'}
    return {**scores, 'auc': np.mean(list(scores.values()))}


def build_logistic(penalty, C=None) -> LogisticRegression:
    """Logistic regression where penalty is none, l1 or l2."""
    if penalty == 'none':
        return LogisticRegression(penalty=None)
    if penalty == 'l1':
        # this solver visits the coefficients in random order
        return LogisticRegression(penalty='l1', C=C, solver='liblinear', random_state=0)
    return LogisticRegression(penalty=penalty, C=C)


def penalty_path(folds, penalties) -> pd.DataFrame:
    """Fit a logistic regression for each (penalty, C), where penalty is none, l1 or l2.

    Returns the ROC AUC on each fold, and for a refit on all loans the number of
    features kept, and the coefficients of the interest rate and sub-grade with their
    shares of the total absolute coefficients.
    """
    names = folds['all'].features
    rate, grade = names.index('num__int_logit'), names.index('num__sub_grade_rank')
    rows = []
    results = _fit_folds([build_logistic(penalty, C) for penalty, C in penalties], folds)
    for (penalty, C), result in zip(penalties, results):
        coef = result['all'][1]
        total = np.abs(coef).sum()
        rows.append({
            'penalty': penalty, 'C': C,
            **_fold_scores(result),
            'features': (coef != 0).sum(),
            'rate_coef': coef[rate],
            'grade_coef': coef[grade],
            'rate_share': abs(coef[rate])/total,
            'grade_share': abs(coef[grade])/total,
        })
    return pd.DataFrame(rows)


def elimination_path(folds, sizes) -> pd.DataFrame:
    """ROC AUC on each fold of an unpenalised logistic regression, after recursively
    eliminating features down to each of `sizes`."""
    folds = {label: split for label, split in folds.items() if label != 'all'}
    results = _fit_folds([
        RFE(build_logistic('none'), n_features_to_select=size, step=2) for size in sizes
    ], folds)
    return pd.DataFrame([
        {'features': size, **_fold_scores(result)} for size, result in zip(sizes, results)])


def model_rate_effect(df, model, delta=-1) -> float:
    """Average change in default predicted by `model` from shifting the interest rate
    log-odds by `delta`, holding everything else (including the sub-grade) fixed."""
    shifted = df.copy(deep=False)
    shifted['int_logit'] = df.int_logit + delta
    return (model.predict_proba(shifted) - model.predict_proba(df))[:, 1].mean()


def average_rate_effect(df, delta=-1, seed=0) -> pd.Series:
    """Average DML effect on default of shifting the interest rate log-odds by `delta`,
    controlling for borrower features, sub-grade and issue month.

    Folds are shuffled rather than in date order, so that the nuisance models see every
    month and issue date can be used as a control. `rate_explained` is the out-of-fold
    share of rate variation explained by the controls: the closer to 1, the less is left
    to estimate the effect from.
    """
    from econml.dml import DML
    from econml.sklearn_extensions.linear_model import StatsModelsLinearRegression

    dml = DML(
        model_y=HistGradientBoostingClassifier(random_state=seed),
        model_t=HistGradientBoostingRegressor(max_iter=300, random_state=seed),
        model_final=StatsModelsLinearRegression(fit_intercept=False),
        discrete_outcome=True,
        cv=KFold(3, shuffle=True, random_state=seed),
        random_state=seed,
        allow_missing=True,
    )
    rate = df.int_logit.to_numpy()
    dml.fit(Y=df.bad.to_numpy(), T=rate, X=None, W=build_dml_controls(df).to_numpy(float), cache_values=True)
    lower, upper = np.ravel(dml.effect_interval(T0=0, T1=delta, alpha=0.05))
    return pd.Series({
        'effect': np.ravel(dml.effect(T0=0, T1=delta))[0],
        'lower': lower,
        'upper': upper,
        'rate_explained': 1 - np.var(dml.residuals_[1])/np.var(rate),
    })

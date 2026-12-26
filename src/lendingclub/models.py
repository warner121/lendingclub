"""Model pipelines, feature selection searches and treatment effects."""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import (
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, KFold, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_model(preproc, estimator, selector=None) -> Pipeline:
    """Preprocess, scale, optionally select features, then fit `estimator`."""
    steps = [('preproc', preproc), ('scale', StandardScaler())]
    if selector is not None:
        steps.append(('selector', selector))
    steps.append(('model', estimator))
    return Pipeline(steps)


def build_search(preproc, estimator, param_grid, cv) -> Pipeline:
    """Preprocess and scale, then grid search `estimator` on ROC AUC."""
    return Pipeline([
        ('preproc', preproc),
        ('scale', StandardScaler()),
        ('search', GridSearchCV(
            estimator, param_grid, cv=cv, scoring='roc_auc', n_jobs=-1)),
    ])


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


def _penalty_fit(X, y, penalty, C, cv, rate):
    solver = 'liblinear' if penalty == 'l1' else 'lbfgs'
    params = {'penalty': None} if penalty == 'none' else {'penalty': penalty, 'C': C}
    estimator = LogisticRegression(solver=solver, **params)
    folds = cross_val_score(estimator, X, y, cv=cv, scoring='roc_auc')
    coef = estimator.fit(X, y).coef_[0]
    return {
        'penalty': penalty, 'C': C,
        **{f'auc_fold_{i}': auc for i, auc in enumerate(folds, 1)},
        'auc': folds.mean(),
        'features': (coef != 0).sum(),
        'rate_coef': coef[rate],
        'rate_share': abs(coef[rate])/np.abs(coef).sum(),
    }


def penalty_path(df, preproc, penalties, cv) -> pd.DataFrame:
    """Fit a logistic regression for each (penalty, C), where penalty is none, l1 or l2.

    Returns the ROC AUC on each fold, and for a refit on all of `df` the number of
    features kept, the coefficient of the interest rate and its share of the total
    absolute coefficients. `df` must be in date order.
    """
    pipeline = Pipeline([('preproc', preproc), ('scale', StandardScaler())])
    X = pipeline.fit_transform(df)
    rate = list(pipeline.get_feature_names_out()).index('num__int_logit')
    return pd.DataFrame(Parallel(n_jobs=-1)(
        delayed(_penalty_fit)(X, df.bad.to_numpy(), penalty, C, cv, rate)
        for penalty, C in penalties))


def build_dml(cv):
    """Double machine learning estimator for a binary outcome."""
    # econml is an optional dependency, and slow to import
    from econml.dml import DML
    from econml.sklearn_extensions.linear_model import StatsModelsLinearRegression

    forest = dict(n_estimators=50, min_samples_leaf=0.01, max_features=0.7, n_jobs=-1)
    return DML(
        model_y=RandomForestClassifier(**forest),
        model_t=RandomForestRegressor(**forest),
        model_final=StatsModelsLinearRegression(fit_intercept=False),
        discrete_outcome=True,
        cv=cv,
    )


def compare_rate_effects(df, model, dml, featurizer, treatment_featurizer, delta=-1):
    """Effect on default probability of shifting the interest rate log-odds by `delta`.

    Returns the per-loan effects from `model` (naive) and `dml` as a pair of arrays.
    """
    shifted = df.copy(deep=False)
    shifted['int_logit'] = df.int_logit + delta
    naive = (model.predict_proba(shifted) - model.predict_proba(df))[:, 1]
    causal = dml.effect(
        X=featurizer.transform(df),
        T0=treatment_featurizer.transform(df),
        T1=treatment_featurizer.transform(shifted))
    return naive, causal.reshape(-1)


def average_rate_effect(df, controls, delta=-1, seed=0) -> pd.Series:
    """Average DML effect on default of shifting the interest rate log-odds by `delta`.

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
    dml.fit(Y=df.bad.to_numpy(), T=rate, X=None, W=controls.to_numpy(float), cache_values=True)
    lower, upper = np.ravel(dml.effect_interval(T0=0, T1=delta, alpha=0.05))
    return pd.Series({
        'effect': np.ravel(dml.effect(T0=0, T1=delta))[0],
        'lower': lower,
        'upper': upper,
        'rate_explained': 1 - np.var(dml.residuals_[1])/np.var(rate),
    })

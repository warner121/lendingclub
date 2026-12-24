"""Model pipelines, feature selection searches and treatment effects."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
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

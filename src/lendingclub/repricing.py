"""Effect of APR on default, estimated from changes in Lending Club's price list.

Every loan in a sub-grade was offered essentially the same APR in a given month, and
that APR was revised from time to time by different amounts for different sub-grades.
Comparing sub-grades that moved more with those that moved less separates the effect
of the APR from the borrower quality which it otherwise reflects.
"""

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold, cross_val_predict

from lendingclub.features import BINNED_FEATURES, CATEGORICAL_FEATURES

RISK_CATEGORICALS = CATEGORICAL_FEATURES + ['emp_length', 'verification_status']

# columns to read from the accepted loans file
COLUMNS = BINNED_FEATURES + RISK_CATEGORICALS + ['issue_d', 'int_rate', 'loan_status', 'sub_grade']

# grades F and G are too sparse for monthly comparison
GRADES = ['A', 'B', 'C', 'D', 'E']

# first month of the main price changes
REPRICING_DATES = ['2013-07-01', '2013-12-01', '2014-05-01', '2014-11-01', '2015-02-01', '2016-02-01']

# fixed effects as groups of interacted columns
PANEL_EFFECTS = [['sub_grade', 'term'], ['term', 'month']]
EVENT_EFFECTS = [['event', 'sub_grade', 'term'], ['event', 'term', 'month']]


def select_loans(df: pd.DataFrame, start='2012-01-01', grades=GRADES) -> pd.DataFrame:
    """Loans issued from `start` onwards in the given grades."""
    return df[(df.issue_d >= start) & df.sub_grade.str[0].isin(grades)].reset_index(drop=True)


def predict_borrower_risk(df: pd.DataFrame) -> np.ndarray:
    """Out-of-fold default probability from borrower and loan attributes.

    Deliberately excludes the APR, grade and issue date.
    """
    X = df[BINNED_FEATURES].copy()
    for col in RISK_CATEGORICALS:
        X[col] = df[col].astype('category').cat.codes
    return cross_val_predict(
        HistGradientBoostingClassifier(max_iter=120, random_state=0), X, df.bad,
        cv=KFold(3, shuffle=True, random_state=0), method='predict_proba')[:, 1]


def monthly_cells(df: pd.DataFrame) -> pd.DataFrame:
    """Average loans by sub-grade, term and month. Rates and outcomes are in % points.

    `adjusted` is the default rate in excess of that predicted by `borrower_risk`.
    """
    loans = pd.DataFrame({
        'sub_grade': df.sub_grade,
        'term': df.term,
        'month': df.issue_d.dt.to_period('M'),
        'apr': df.int_rate,
        'default': 100*df.bad,
        'borrower_risk': 100*df.borrower_risk,
        'adjusted': 100*(df.bad - df.borrower_risk),
        'fico': df.fico_range_high,
        'dti': df.dti,
    })
    groups = loans.groupby(['sub_grade', 'term', 'month'])
    return groups.mean().assign(n=groups.size()).reset_index()


def fit_fixed_effects(cells, outcome, regressors, fixed_effects) -> pd.DataFrame:
    """Loan-weighted regression with fixed effects absorbed.

    Standard errors are clustered by sub-grade, with 95% intervals in `lower` and `upper`.
    """
    weight = np.sqrt(cells.n.to_numpy(float))[:, None]
    dummies = pd.concat([
        pd.get_dummies(cells[cols].astype(str).agg('|'.join, axis=1), dtype=float, prefix=str(i))
        for i, cols in enumerate(fixed_effects)], axis=1).to_numpy()*weight

    def residualise(values):
        values = values*weight
        return values - dummies @ np.linalg.lstsq(dummies, values, rcond=None)[0]

    X = residualise(cells[regressors].to_numpy(float))
    y = residualise(cells[[outcome]].to_numpy(float))[:, 0]
    bread = np.linalg.inv(X.T @ X)
    coef = bread @ X.T @ y
    scores = pd.DataFrame(X*(y - X @ coef)[:, None]).groupby(cells.sub_grade.to_numpy()).sum().to_numpy()
    clusters = len(scores)
    cov = bread @ (scores.T @ scores) @ bread*clusters/(clusters - 1)
    se = np.sqrt(np.diag(cov))
    margin = student_t.ppf(0.975, clusters - 1)*se
    return pd.DataFrame(
        {'estimate': coef, 'se': se, 'lower': coef - margin, 'upper': coef + margin}, index=regressors)


def stack_events(cells, dates=REPRICING_DATES, window=3, shift=0) -> pd.DataFrame:
    """Stack the cells within `window` months either side of each repricing.

    `change` is the sub-grade's average APR change at the event, `event_month` counts
    from the first month at the new price, and `dose` is the change once in force.
    With `shift`, the same changes are assigned that many months early, as a placebo.
    """
    stacked = []
    for date in dates:
        event = pd.Period(date, 'M')
        near = cells[cells.month.between(event - window, event + window - 1)]
        near = near.assign(post=near.month >= event, total=near.apr*near.n)
        sums = near.groupby(['sub_grade', 'term', 'post'])[['total', 'n']].sum()
        apr = (sums.total/sums.n).unstack()
        change = (apr[True] - apr[False]).rename('change').dropna().reset_index()

        start = event - shift
        rows = cells[cells.month.between(start - window, start + window - 1)]
        rows = rows.merge(change, on=['sub_grade', 'term'])
        rows['event'] = str(event)
        rows['event_month'] = rows.month.astype('int64') - start.ordinal
        rows['dose'] = rows.change*(rows.event_month >= 0)
        stacked.append(rows)
    return pd.concat(stacked, ignore_index=True)


def event_study(stacked: pd.DataFrame, outcome='default') -> pd.DataFrame:
    """Effect of a +1 point APR change in each month around the event, relative to
    the month before it. Indexed by event month."""
    months = [m for m in sorted(stacked.event_month.unique()) if m != -1]
    data = stacked.assign(**{f'm{m}': stacked.change*(stacked.event_month == m) for m in months})
    result = fit_fixed_effects(data, outcome, [f'm{m}' for m in months], EVENT_EFFECTS)
    result.index = months
    result.loc[-1] = 0.0
    return result.sort_index().rename_axis('event_month')

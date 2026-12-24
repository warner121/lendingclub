"""Quantification of change in attribute distributions over time."""

import pandas as pd
from scipy.spatial.distance import jensenshannon


def jensenshannon_by_month(df: pd.DataFrame, columns) -> pd.DataFrame:
    """Compare each month's originations with the all-time distribution.

    Returns a frame indexed by (issue_d, variable), with the result of scipy's
    `jensenshannon` in column 0.
    """
    melted = df.melt(id_vars='issue_d', value_vars=columns)
    alltime = melted.groupby(['variable']).value.value_counts(normalize=True)
    monthly = melted.groupby(['issue_d', 'variable'], observed=False).value.value_counts(normalize=True)
    # categories absent in a given month need an explicit zero
    monthly = monthly.unstack('issue_d').stack(future_stack=True).fillna(0)
    merged = monthly.to_frame().merge(alltime, left_index=True, right_index=True)
    return merged.groupby(['issue_d', 'variable']).apply(
        lambda x: jensenshannon(x[0], x.proportion)).to_frame()

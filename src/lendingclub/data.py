"""Loading and preparation of the Lending Club loan data.

Preparation functions return a new frame and leave their input unchanged.
"""

import pandas as pd
from scipy.special import logit

# default paths are relative to the working directory (the repo root for the notebooks)
ACCEPTED_CSV = 'accepted_2007_to_2018Q4.csv.gz'
DATA_DICTIONARY = 'LCDataDictionary.xlsx'

DATE_COLUMNS = ['issue_d', 'last_pymnt_d', 'next_pymnt_d', 'earliest_cr_line']

# loans issued before these dates had reached full term by the April 2019 snapshot
MATURITY_CUTOFFS = {
    ' 36 months': '2016-04-01',
    ' 60 months': '2014-04-01',
}

BAD_STATUSES = [
    'Charged Off',
    'Does not meet the credit policy. Status:Charged Off',
    'Default',
]


def load_accepted(path=ACCEPTED_CSV, **kwargs) -> pd.DataFrame:
    """Read the accepted loans file; kwargs are passed to `pd.read_csv`."""
    return pd.read_csv(path, low_memory=False, **kwargs)


def load_data_dictionary(path=DATA_DICTIONARY) -> pd.DataFrame:
    """Read the attribute descriptions, indexed by attribute name."""
    return pd.read_excel(path).set_index('LoanStatNew')


def parse_dates(df: pd.DataFrame, columns=DATE_COLUMNS) -> pd.DataFrame:
    """Convert 'Dec-2015' style strings to datetimes."""
    df = df.copy(deep=False)
    for col in columns:
        df[col] = pd.to_datetime(df[col], format='%b-%Y')
    return df


def drop_missing_issue_date(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the handful of largely empty records without an issue date."""
    return df[df.issue_d.notna()].reset_index(drop=True)


def fill_last_payment_date(df: pd.DataFrame) -> pd.DataFrame:
    """Populate `last_pymnt_d` for loans with no payments, using the issue date,
    then bump all month-0 payments to the following month."""
    df = df.copy(deep=False)
    last = df.last_pymnt_d.combine_first(df.issue_d)
    df['last_pymnt_d'] = last.mask(
        last == df.issue_d, last + pd.tseries.offsets.DateOffset(months=1))
    return df


def filter_matured(df: pd.DataFrame, cutoffs=MATURITY_CUTOFFS) -> pd.DataFrame:
    """Keep only loans issued before the maturity cutoff for their term."""
    matured = df.issue_d < pd.to_datetime(df.term.map(cutoffs))
    return df[matured].reset_index(drop=True)


def add_model_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add the `bad` outcome flag, the log-odds of the interest rate, and the sub-grade
    as a rank from 1 (A1) to 35 (G5)."""
    df = df.copy(deep=False)
    df['bad'] = df.loan_status.isin(BAD_STATUSES)
    df['int_logit'] = logit(df.int_rate/100)
    df['sub_grade_rank'] = (
        5*df.sub_grade.str[0].map('ABCDEFG'.index) + df.sub_grade.str[1].astype(int))
    return df


def add_quantile_bins(df: pd.DataFrame, columns, q=7) -> pd.DataFrame:
    """Add a `<column>_qcut` quantile-binned version of each column."""
    df = df.copy(deep=False)
    for col in columns:
        df[f'{col}_qcut'] = pd.qcut(df[col], q=q)
    return df


def drop_capped_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the few loans at exactly 6% whose sub-grade was priced over 1 point higher.

    Their rate wasn't set by the price list. It is probably the 6% cap for US military
    personnel, applied after the loan was issued. They rarely default, and being so far
    from the usual price they dominate any estimate which controls for sub-grade.
    """
    price = df.groupby(['sub_grade', 'term', 'issue_d']).int_rate.transform('median')
    capped = (df.int_rate.round(2) == 6) & (price > 7)
    return df[~capped].reset_index(drop=True)

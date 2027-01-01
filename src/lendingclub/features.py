"""Lists of the features known when a loan is issued."""

import pandas as pd

NUMERIC_FEATURES = [
    'num_bc_sats', 'revol_bal', 'mths_since_recent_inq',
    'mths_since_last_delinq', 'mths_since_rcnt_il', 'num_rev_accts',
    'percent_bc_gt_75', 'num_sats', 'num_rev_tl_bal_gt_0', 'num_il_tl',
    'bc_open_to_buy', 'mths_since_recent_bc', 'bc_util',
    'num_op_rev_tl', 'revol_util', 'mo_sin_old_rev_tl_op',
    'mo_sin_rcnt_rev_tl_op', 'num_tl_op_past_12m',
    'mort_acc', 'open_acc', 'mo_sin_rcnt_tl',
    'fico_range_high', 'inq_last_6mths', 'dti', 'tot_hi_cred_lim',
    'loan_amnt', 'annual_inc', 'acc_open_past_24mths',
]
CATEGORICAL_FEATURES = [
    'home_ownership', 'purpose', 'term', 'emp_length', 'verification_status']
# excludes the sub-grade and interest rate, which are set by Lending Club
BORROWER_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_borrower_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Unbinned borrower and loan features for tree based models, which handle missing
    numeric values themselves."""
    borrower = df[NUMERIC_FEATURES].copy()
    for col in CATEGORICAL_FEATURES:
        borrower[col] = df[col].astype('category').cat.codes
    return borrower


def issue_month(df: pd.DataFrame) -> pd.Series:
    """Month of issue as a count, for use as a control."""
    return df.issue_d.dt.year*12 + df.issue_d.dt.month

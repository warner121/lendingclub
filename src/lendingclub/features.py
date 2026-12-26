"""Feature lists and preprocessing pipelines."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, StandardScaler

# Smaller sets tried previously:
# ['fico_range_high', 'annual_inc', 'tot_cur_bal', 'all_util', 'dti', 'int_logit', 'loan_amnt', 'revol_bal', 'pct_tl_nvr_dlq']
# ['fico_range_high', 'annual_inc', 'total_bal_ex_mort', 'il_util', 'dti', 'int_logit', 'loan_amnt', 'revol_bal', 'pct_tl_nvr_dlq', 'acc_open_past_24mths', 'num_sats', 'avg_cur_bal', 'bc_open_to_buy', 'num_rev_tl_bal_gt_0', 'mort_acc']
BINNED_FEATURES = [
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
CATEGORICAL_FEATURES = ['home_ownership', 'purpose', 'term']
LENDER_FEATURES = ['sub_grade_rank', 'int_logit']


def _binned():
    return Pipeline([
        # features with no values become constant, for `build_transformer` to remove
        ('impute', SimpleImputer(strategy='mean', keep_empty_features=True)),
        ('quantile', KBinsDiscretizer(n_bins=3)),
    ])


def _categorical():
    return Pipeline([
        ('impute', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=0.1)),
    ])


def build_preprocessor() -> ColumnTransformer:
    """Preprocessor for the credit risk models, including the sub-grade and interest rate."""
    return ColumnTransformer([
        ('bin', _binned(), BINNED_FEATURES),
        ('num', 'passthrough', LENDER_FEATURES),
        ('cat', _categorical(), CATEGORICAL_FEATURES),
    ])


def build_borrower_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Unbinned borrower and loan features for tree based models.

    Excludes the sub-grade and interest rate, which are set by Lending Club. Missing
    numeric values are left for the trees to handle.
    """
    borrower = df[BINNED_FEATURES].copy()
    for col in CATEGORICAL_FEATURES:
        borrower[col] = df[col].astype('category').cat.codes
    return borrower


def build_dml_controls(df: pd.DataFrame) -> pd.DataFrame:
    """Controls for DML: borrower and loan features, sub-grade and issue month."""
    return build_borrower_frame(df).assign(
        sub_grade_rank=df.sub_grade_rank, issue_month=_issue_month(df))


def _issue_month(df):
    return df.issue_d.dt.year*12 + df.issue_d.dt.month

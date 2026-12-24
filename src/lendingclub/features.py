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
TREATMENT_FEATURES = ['int_logit']


def _binned():
    return Pipeline([
        ('impute', SimpleImputer(strategy='mean')),
        ('quantile', KBinsDiscretizer(n_bins=3)),
    ])


def _categorical():
    return Pipeline([
        ('impute', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=0.1)),
    ])


def build_preprocessor() -> ColumnTransformer:
    """Preprocessor for the credit risk models, including the interest rate."""
    return ColumnTransformer([
        ('bin', _binned(), BINNED_FEATURES),
        ('num', 'passthrough', TREATMENT_FEATURES),
        ('cat', _categorical(), CATEGORICAL_FEATURES),
    ])


def build_dml_featurizer() -> Pipeline:
    """Scaled features for DML, excluding the treatment (interest rate)."""
    return Pipeline([
        ('preproc', ColumnTransformer([
            ('bin', _binned(), BINNED_FEATURES),
            ('cat', _categorical(), CATEGORICAL_FEATURES),
        ])),
        ('scale', StandardScaler()),
    ])


def build_treatment_featurizer() -> Pipeline:
    """Scaled treatment (interest rate) for DML."""
    return Pipeline([
        ('preproc', ColumnTransformer([
            ('num', 'passthrough', TREATMENT_FEATURES),
        ])),
        ('scale', StandardScaler()),
    ])


def build_dml_controls(df: pd.DataFrame, sub_grade=True, issue_month=True) -> pd.DataFrame:
    """Unbinned controls for tree based DML, excluding the treatment (interest rate).

    Sub-grade is kept as an ordinal, as `_categorical` would merge the sub-grades, which
    each hold under 10% of loans. Missing numeric values are left for the trees to handle.
    """
    controls = df[BINNED_FEATURES].copy()
    for col in CATEGORICAL_FEATURES:
        controls[col] = df[col].astype('category').cat.codes
    if sub_grade:
        controls['sub_grade'] = df.sub_grade.astype('category').cat.codes
    if issue_month:
        controls['issue_month'] = df.issue_d.dt.year*12 + df.issue_d.dt.month
    return controls

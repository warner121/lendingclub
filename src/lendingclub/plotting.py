"""Plots used in the notebooks."""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from lendingclub.models import get_coef_frame


def originations_timeline(df: pd.DataFrame, category: str):
    """Stacked histogram of the value of originations over time by `category`."""
    plt.figure(figsize=(11, 6))
    ax = sns.histplot(
        df, x='issue_d', hue=category, weights='loan_amnt',
        multiple='stack', shrink=0.8, bins=21, palette='colorblind')
    ax.set_xlabel('Date of Origination')
    ax.set_ylabel('Total Value of Originations ($)')


def plot_jensenshannon(df_jensenshannon: pd.DataFrame):
    """Line per attribute of the output of `drift.jensenshannon_by_month`."""
    plt.figure(figsize=(11, 6))
    ax = sns.lineplot(df_jensenshannon, x='issue_d', y=0, hue='variable', palette='colorblind')
    ax.set_xlabel('Date of Origination')
    ax.set_ylabel('Jensen-Shannon Divergence')


def plot_model_coef(model, height=6, legend='auto'):
    """Bar chart of model coefficients, coloured by source column."""
    coef = get_coef_frame(model)
    fig, ax = plt.subplots(figsize=(12, height))
    sns.barplot(coef, x='coef', y='feat', hue='grp', legend=legend, ax=ax)
    ax.tick_params(axis='x', labelrotation=90)
    plt.show()

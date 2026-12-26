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


def plot_model_coef(model, height=6, legend='auto', top=None):
    """Bar chart of model coefficients, coloured by source column.

    `top` limits the chart to the largest coefficients, in order of size.
    """
    coef = get_coef_frame(model)
    if top is not None:
        coef = coef.sort_values('coef', key=abs, ascending=False).head(top)
    fig, ax = plt.subplots(figsize=(12, height))
    sns.barplot(coef, x='coef', y='feat', hue='grp', legend=legend, ax=ax)
    ax.tick_params(axis='x', labelrotation=90)
    plt.show()


INK, MUTED, GRID, ACCENT = '#191919', '#666666', '#e7e7e7', '#257de0'


def _clean_axes(ax, grid):
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_price_list(cells: pd.DataFrame, sub_grades, dates, min_loans=50):
    """APR over time by sub-grade for 36 month loans, with repricing dates marked."""
    fig, ax = plt.subplots(figsize=(11, 6))
    data = cells[(cells.term == ' 36 months') & (cells.n >= min_loans)]
    for sub_grade in sub_grades:
        line = data[data.sub_grade == sub_grade].sort_values('month')
        ax.step(line.month.dt.to_timestamp(), line.apr, where='post', color=ACCENT, linewidth=2)
        ax.annotate(sub_grade, (line.month.iloc[-1].to_timestamp(), line.apr.iloc[-1]),
                    xytext=(8, 0), textcoords='offset points', va='center', color=INK)
    for date in dates:
        ax.axvline(pd.Timestamp(date), color=MUTED, linewidth=1, linestyle=':')
    _clean_axes(ax, 'y')
    ax.set_xlabel('Date of Origination (dotted lines mark repricings)', color=MUTED)
    ax.set_ylabel('APR (%)', color=MUTED)
    plt.show()


def plot_event_study(study: pd.DataFrame):
    """Output of `repricing.event_study`, with 95% intervals."""
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.axvline(-0.5, color=MUTED, linewidth=1, linestyle=':')
    ax.vlines(study.index, study.lower, study.upper, color=ACCENT, linewidth=2)
    ax.plot(study.index, study.estimate, 'o', color=ACCENT, markersize=9, markeredgecolor='white')
    ax.annotate('new APR in force', (-0.5, 1), xycoords=('data', 'axes fraction'),
                xytext=(6, -4), textcoords='offset points', va='top', color=MUTED)
    ax.set_xticks(study.index)
    _clean_axes(ax, 'y')
    ax.set_xlabel('Months from repricing (month -1 is the reference)', color=MUTED)
    ax.set_ylabel('Change in default rate\nper +1 point of APR (% points)', color=MUTED)
    plt.show()


def plot_estimates(estimates: pd.DataFrame):
    """Estimates with 95% intervals, one row per index label."""
    fig, ax = plt.subplots(figsize=(9, 0.6*len(estimates) + 1.2))
    y = range(len(estimates))
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.hlines(y, estimates.lower, estimates.upper, color=ACCENT, linewidth=2)
    ax.plot(estimates.estimate, y, 'o', color=ACCENT, markersize=9, markeredgecolor='white')
    for i, value in enumerate(estimates.estimate):
        ax.annotate(f'{value:+.2f}', (value, i), xytext=(0, 9), textcoords='offset points',
                    ha='center', color=INK)
    ax.set_yticks(y, estimates.index)
    ax.set_ylim(len(estimates) - 0.5, -0.7)
    _clean_axes(ax, 'x')
    ax.set_xlabel('Change in default rate per +1 point of APR (% points)', color=MUTED)
    plt.show()


def plot_penalty_path(path: pd.DataFrame):
    """Output of `models.penalty_path` by strength of penalty, one line per penalty type."""
    panels = {
        'rate_coef': 'Coefficient of interest rate',
        'rate_share': 'Share of total coefficients',
        'auc': 'ROC AUC (mean of folds)',
    }
    colors = {'l1': ACCENT, 'l2': '#eb6834'}
    unpenalised = path[path.penalty == 'none']
    fig, axes = plt.subplots(1, len(panels), figsize=(13, 4.2))
    for ax, (column, title) in zip(axes, panels.items()):
        for penalty, color in colors.items():
            line = path[path.penalty == penalty].sort_values('C')
            ax.plot(line.C, line[column], 'o-', color=color, linewidth=2, markersize=8,
                    markeredgecolor='white', label=penalty.upper())
        for value in unpenalised[column]:
            ax.axhline(value, color=MUTED, linewidth=1, linestyle='--', label='no penalty')
        ax.set_xscale('log')
        ax.invert_xaxis()
        _clean_axes(ax, 'y')
        ax.set_title(title, color=INK, loc='left', fontsize=11)
        ax.set_xlabel('C (stronger penalty to the right)', color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncols=3, frameon=False, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    plt.show()

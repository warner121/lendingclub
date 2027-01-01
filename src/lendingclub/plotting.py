"""Plots used in the notebooks."""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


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


INK, MUTED, GRID, ACCENT = '#191919', '#666666', '#e7e7e7', '#257de0'
SECOND = '#eb6834'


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
    """Estimates with 95% intervals, indexed by group and label, under a heading for each
    group."""
    rows, headings, y = [], {}, 0
    for group, members in estimates.groupby(level=0, sort=False):
        headings[y] = group
        rows.extend(y + 1 + i for i in range(len(members)))
        y = rows[-1] + 1.3
    fig, ax = plt.subplots(figsize=(10, 0.5*y + 1))
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.hlines(rows, estimates.lower, estimates.upper, color=ACCENT, linewidth=2)
    ax.plot(estimates.estimate, rows, 'o', color=ACCENT, markersize=9, markeredgecolor='white')
    for value, row in zip(estimates.estimate, rows):
        ax.annotate(f'{value:+.2f}', (value, row), xytext=(0, 8), textcoords='offset points',
                    ha='center', color=INK)
    ax.set_yticks(rows, estimates.index.get_level_values(1))
    ax.set_ylim(rows[-1] + 0.6, -0.5)
    _clean_axes(ax, 'x')
    for row, group in headings.items():
        ax.annotate(group, (0, row), xycoords=('figure fraction', 'data'), va='center',
                    color=INK, weight='bold', annotation_clip=False,
                    bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 2})
    ax.set_xlabel('Change in default rate per +1 point of APR (% points)', color=MUTED)
    fig.tight_layout()
    plt.show()


def plot_penalty_path(path: pd.DataFrame):
    """Output of `models.rate_penalty_path` by strength of penalty, one line per type."""
    panels = {
        'effect': 'Implied effect of +1 point of APR\non default (% points)',
        'rate_share': 'APR share of total coefficients\n',
        'auc': 'ROC AUC (mean of folds)\n',
    }
    unpenalised = path[path.penalty == 'none']
    fig, axes = plt.subplots(1, len(panels), figsize=(13, 4.5))
    for ax, (column, title) in zip(axes, panels.items()):
        for penalty, color in {'l1': ACCENT, 'l2': SECOND}.items():
            line = path[path.penalty == penalty].sort_values('C')
            ax.plot(1/line.C, line[column], 'o-', color=color, linewidth=2, markersize=8,
                    markeredgecolor='white', label=penalty.upper())
        for value in unpenalised[column]:
            ax.axhline(value, color=MUTED, linewidth=1, linestyle='--', label='no penalty')
        ax.set_xscale('log')
        _clean_axes(ax, 'y')
        ax.set_title(title, color=INK, loc='left', fontsize=11)
        ax.set_xlabel('Strength of penalty (1/C)', color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncols=3, frameon=False, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    plt.show()


def plot_weight_of_evidence(scorecard, features):
    """WoE by bin for each of `features`, where higher is safer."""
    fig, axes = plt.subplots(2, -(-len(features)//2), figsize=(13, 7), sharex=True)
    for ax, feature in zip(axes.flat, features):
        table = scorecard.bins_[feature].table
        ax.barh(table.bin.str.strip(), table.woe, color=ACCENT, height=0.7)
        ax.axvline(0, color=MUTED, linewidth=1)
        ax.invert_yaxis()
        _clean_axes(ax, 'x')
        ax.set_title(feature, color=INK, loc='left', fontsize=11)
    for ax in axes[-1]:
        ax.set_xlabel('Weight of evidence', color=MUTED)
    fig.tight_layout()
    plt.show()


def plot_calibration(table: pd.DataFrame):
    """Output of `scorecard.calibration`, against the line of perfect calibration."""
    fig, ax = plt.subplots(figsize=(6, 5.5))
    limit = 105*table.to_numpy().max()
    ax.plot([0, limit], [0, limit], color=MUTED, linewidth=1, linestyle='--')
    ax.plot(100*table.predicted, 100*table.actual, 'o', color=ACCENT, markersize=9,
            markeredgecolor='white')
    _clean_axes(ax, 'both')
    ax.set_xlabel('Predicted default rate (%), by decile of risk', color=MUTED)
    ax.set_ylabel('Actual default rate (%)', color=MUTED)
    plt.show()


def plot_default_by_band(rates: pd.DataFrame):
    """Default rate by sub-grade, one line for each column of `rates`."""
    fig, ax = plt.subplots(figsize=(11, 5))
    for column, color in zip(rates, [ACCENT, SECOND]):
        ax.plot(rates.index, 100*rates[column], 'o-', color=color, linewidth=2, markersize=6,
                markeredgecolor='white', label=column)
    _clean_axes(ax, 'y')
    ax.set_xticks(range(1, 36, 5), [f'{grade}1' for grade in 'ABCDEFG'])
    ax.set_xlabel('Sub-grade', color=MUTED)
    ax.set_ylabel('Default rate (%)', color=MUTED)
    if len(rates.columns) > 1:
        ax.legend(frameon=False, labelcolor=INK)
    plt.show()

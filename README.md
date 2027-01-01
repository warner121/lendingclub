# Lending Club: credit risk and the effect of APR

Borrowers who pay a higher interest rate default more often. Is that because the rate makes the loan harder to repay, or because riskier borrowers are charged more?

This project builds a traditional credit scorecard on Lending Club's loans, then uses it to test how far the apparent effect of APR on default can be trusted.

## Approach

1. **[Data exploration](01_data_exploration.ipynb)**: clean the data, profile the portfolio over time, and select the 702,772 loans which ran their full term.
2. **[Scorecard](02_scorecard.ipynb)**: bin the borrower features, fit a logistic regression on their weight of evidence, and compare it with Lending Club's own grade on later loans.
3. **[Effect of APR](03_apr_effect.ipynb)**: add APR to the scorecard, and estimate its effect with L1 and L2 regularisation, OLS, double machine learning (DML) and changes to Lending Club's price list.

## Findings

**A traditional scorecard nearly matches Lending Club's grade.** Its AUC on later loans is 0.680, against 0.683 for the sub-grade. Split into bands of the same sizes, it gives almost the same default rates from A to E.

![Default rate by sub-grade, for Lending Club and our scorecard](images/scorecard_vs_grade.png)

**Regularisation doesn't settle the effect of APR.** L1 raises it and L2 can halve it, with almost no change in AUC.

![Implied effect of APR, its share of the coefficients, and AUC, by strength of penalty](images/penalty_path.png)

**Most of the relationship is selection.** Each extra point of APR goes with 1.9 points more default across loans, and 1.0 in the scorecard. Once the sub-grade, which sets the rate, is held fixed, the estimates are between −0.1 and 0.4 and can't be told apart from zero.

![Estimates of the effect of one more point of APR on default](images/apr_effect.png)

## Limitations

- A real effect of APR can't be ruled out. Little variation in APR is left once the sub-grade is fixed, so the intervals are wide.
- Only loans issued up to January 2016 (January 2014 for 60 month loans) had finished by the snapshot.
- Only accepted loans are modelled, so the scorecard says nothing directly about applicants who were declined.
- The scorecard ranks later loans well but underestimates their default rate (13.4% against 14.7%), so would need recalibrating before use.

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/):

```
uv sync
uv run jupyter lab
```

The first notebook shows how to download the data, which should be extracted into the repo root. The notebooks can be run in any order, though they are best read in sequence.

The code behind them is in `src/lendingclub/`:

- `data.py`: loading, cleaning and the modelling sample
- `drift.py`: comparison of distributions over time
- `features.py`: borrower and loan features
- `scorecard.py`: binning, the scorecard, and measures of its performance
- `models.py`: gradient boosting benchmarks, and the effect of APR by regularisation, OLS and DML
- `repricing.py`: the effect of APR from changes to the price list
- `plotting.py`: plots

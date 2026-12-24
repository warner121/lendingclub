# lendingclub

Exploratory analysis and credit risk modelling of the Lending Club loan portfolio.

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/):

```
uv sync
uv run jupyter lab
```

See `dataprep.ipynb` for how to download the data, which should be extracted into the repo root.

## Layout

- `dataprep.ipynb`: exploratory data analysis
- `feature_selection.ipynb`: feature selection and the effect of interest rate on default
- `src/lendingclub/`
  - `data.py`: loading, cleaning and derived columns
  - `drift.py`: Jensen-Shannon comparison of distributions over time
  - `features.py`: feature lists and preprocessing pipelines
  - `models.py`: model, search and DML builders
  - `plotting.py`: plots

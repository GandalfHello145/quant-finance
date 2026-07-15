# Reproducible notebooks

The notebooks are presentation layers over tested package functions. They do not contain
independent copies of estimators.

Run from the repository root after installing the notebook extra:

    python -m pip install -e ".[notebooks]"
    jupyter lab

Execution order:

1. data quality and exploratory analysis;
2. volatility and tail risk;
3. chronological forecasting; and
4. portfolio construction and backtesting.

All notebooks use deterministic synthetic data by default. Clear all output before committing
changes so that source review remains meaningful.

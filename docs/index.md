# Quant Finance Lab

Quant Finance Lab is a reproducible research platform for financial time-series analysis,
risk estimation, portfolio optimisation, classical machine learning, optional deep learning,
and leakage-aware backtesting.

The project emphasizes:

- explicit mathematical and temporal conventions;
- deterministic offline experiments;
- chronological model validation;
- transparent transaction-cost accounting;
- tested estimators and constraints; and
- reviewable research artifacts.

## Quick start

    python -m pip install -e .
    qflab demo --config configs/demo.yaml

The resulting artifact directory contains a manifest, configuration, source data, numerical
tables, model predictions, strategy accounting, figures, and a research report.

## Scope

The code is research and educational software. It does not connect to a broker, recommend
investments, or establish that a historical or synthetic strategy will remain profitable.

Continue with the [architecture](architecture.md), [mathematical methods](mathematical_methods.md),
and [model-validation](model_validation.md) documents.

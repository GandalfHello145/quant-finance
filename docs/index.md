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

## Documentation map

- [Architecture](architecture.md) explains the pipeline and component boundaries.
- [Mathematical notation](math_notation.md) fixes the project's symbols, units, and timing
  conventions.
- [Mathematical methods](mathematical_methods.md) derives the implemented estimators.
- [Data contract](data_contract.md) defines valid input data and return-gap handling.
- [Backtesting methodology](backtesting.md) specifies event order, costs, and portfolio
  accounting.
- [Model validation](model_validation.md) describes chronological evaluation and leakage
  tests.
- [Research inference](research_inference.md) specifies common-window evaluation,
  stationary-bootstrap intervals, and White's Reality Check.
- [Reproducibility](reproducibility.md) defines run identity and provenance.
- [Research report guide](research_report.md) explains how to review generated artifacts.
- [Limitations](limitations.md) states what the software and its results cannot establish.

## Interactive artifact review

Install the optional dashboard dependencies, run a deterministic study, and launch the
artifact explorer:

    python -m pip install -e ".[dashboard]"
    qflab demo
    qflab dashboard --artifact-root artifacts

The dashboard reads persisted, checksum-verified artifacts. It does not recompute models or
emit live forecasts.

## Scope

The code is research and educational software. It does not connect to a broker, recommend
investments, or establish that a historical or synthetic strategy will remain profitable.

For a first technical reading, continue with the [architecture](architecture.md),
[notation](math_notation.md), and [mathematical methods](mathematical_methods.md).

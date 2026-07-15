# Quant Finance Lab

[![CI](https://github.com/GandalfHello145/quant-finance-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/GandalfHello145/quant-finance-lab/actions/workflows/ci.yml)
[![CodeQL](https://github.com/GandalfHello145/quant-finance-lab/actions/workflows/codeql.yml/badge.svg)](https://github.com/GandalfHello145/quant-finance-lab/actions/workflows/codeql.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C.svg)](cpp/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A reproducible research platform for financial time-series analysis, risk modelling,
portfolio construction, machine learning, deep learning, and leakage-aware backtesting.

This repository is designed as an auditable quantitative-research project rather than a
collection of disconnected notebooks. Every end-to-end run starts from a versioned YAML
configuration, enforces an explicit temporal convention, records provenance, and produces
tables, figures, metrics, and a research-style report.

> Research and educational software only. It does not provide financial advice, guarantee
> profitability, or connect to a broker.

## What is implemented

- **Market data** — strict price validation, CSV ingestion, optional Yahoo Finance adapter,
  and a deterministic correlated regime-switching simulator for offline experiments.
- **Time-series analytics** — arithmetic/log returns, annualisation, rolling statistics,
  distribution diagnostics, correlations, CAPM and multi-factor least-squares models.
- **Volatility** — rolling and EWMA estimators plus a constrained Gaussian GARCH(1,1)
  maximum-likelihood implementation.
- **Risk** — historical, Gaussian, Cornish–Fisher and Monte Carlo VaR/expected shortfall,
  drawdown analysis, stress scenarios, and Kupiec/Christoffersen VaR diagnostics.
- **Portfolio construction** — equal weight, inverse volatility, minimum variance,
  mean–variance, maximum Sharpe, risk parity, covariance shrinkage, and efficient frontiers.
- **Machine learning** — naive baselines, Ridge/logistic regression, random forests,
  fold-local preprocessing, chronological walk-forward prediction, and model comparisons.
- **Deep learning** — optional PyTorch LSTM and causal Transformer sequence forecasters,
  deterministic training, gradient clipping, and early stopping.
- **Backtesting** — lagged execution, drift-aware turnover, explicit costs and slippage,
  volatility targeting, exposure controls, benchmarks, and gross-versus-net attribution.
- **Research outputs** — manifests, CSV/JSON results, plots, and a review-oriented Markdown
  report with linked deterministic figures.
- **C++20 numerical component** — reproducible Monte Carlo simulation and Black–Scholes
  analytics with a standalone test target.

## One-command offline demonstration

The default run requires no market-data API and makes no network request.

```bash
git clone https://github.com/GandalfHello145/quant-finance-lab.git
cd quant-finance-lab
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\\Scripts\\activate
python -m pip install -e .
qflab demo --config configs/demo.yaml
```

The equivalent source-checkout command is:

```bash
PYTHONPATH=src python -m qf_lab demo --config configs/demo.yaml
```

A run creates a content-addressed directory:

```text
artifacts/<run-id>/
├── run_manifest.json
├── configuration.json
├── prices.csv
├── returns.csv
├── descriptive_statistics.csv
├── risk_metrics.csv
├── portfolio_weights.csv
├── strategic_portfolio_targets.csv
├── model_comparison.csv
├── model_strategy_targets.csv
├── backtest_metrics.json
├── report.md
└── figures/
    ├── prices.png
    ├── correlation.png
    ├── drawdown.png
    ├── return_distribution.png
    └── equity_curve.png
```

## Research workflow

```mermaid
flowchart TD
    A["Validated prices"] --> B["Causal features"]
    A --> C["Returns and risk"]
    B --> D["Walk-forward models"]
    C --> E["Portfolio optimiser"]
    D --> F["Lagged signals"]
    E --> G["Target weights"]
    F --> H["Backtest engine"]
    G --> H
    H --> I["Metrics and report"]
```

The main invariant is that a decision at time \(t\) can use only information available by
\(t\). If \(w_t\) is a target generated after observing time \(t\), the default engine
applies it no earlier than \(t+1\). Net strategy return is therefore

$$
1+r^{\mathrm{net}}_t
=
(1-c_t)\left(1+w_{t-1}^{\mathsf T}r_t\right),
$$

where \(c_t\) includes transaction cost and slippage charged on realised turnover before the
period return is earned.

## Mathematical scope

For adjusted price \(P_{i,t}>0\), the package distinguishes simple and logarithmic returns:

$$
R_{i,t}
=
\frac{P_{i,t}}{P_{i,t-1}}-1,
\qquad
r_{i,t}
=
\log P_{i,t}-\log P_{i,t-1}.
$$

Portfolio loss follows the risk-management convention

$$
L_t=-w^{\mathsf T}R_t.
$$

At confidence \(q\), value at risk and expected shortfall are

$$
\operatorname{VaR}_q(L)
=
\inf\{\ell:F_L(\ell)\geq q\},
\qquad
\operatorname{ES}_q(L)
=
\frac{1}{1-q}\int_q^1\operatorname{VaR}_u(L)\,du.
$$

The historical estimator handles finite-sample tail mass, while the Gaussian method uses

$$
\operatorname{VaR}_q
=
\mu_L+\sigma_L\Phi^{-1}(q),
\qquad
\operatorname{ES}_q
=
\mu_L+\sigma_L\frac{\phi(\Phi^{-1}(q))}{1-q}.
$$

Portfolio variance and component risk contributions are

$$
\sigma_p^2=w^{\mathsf T}\Sigma w,
\qquad
\operatorname{RC}_i
=
w_i\frac{(\Sigma w)_i}{\sigma_p},
\qquad
\sum_i\operatorname{RC}_i=\sigma_p.
$$

The methods and their assumptions are developed in
[Mathematical methods](docs/mathematical_methods.md).

## Leakage-aware model evaluation

Random train/test splitting is intentionally absent from the time-series workflow. The
walk-forward evaluator:

1. orders observations chronologically;
2. leaves an explicit gap between training and testing;
3. removes training labels whose forecast horizon overlaps the test boundary;
4. fits imputers and scalers on the current training fold only;
5. creates predictions only for untouched out-of-sample timestamps; and
6. passes those predictions through an independently lagged execution layer.

Every advanced estimator is compared against a naive baseline. Statistical prediction
metrics are reported separately from economic backtest metrics; training loss is never
treated as evidence of profitability.

The economic model strategy is fixed by `model.backtest_model` before comparison scores are
read; the pipeline never backtests a winner chosen on those same folds. Forecast horizons
longer than one period remain statistical studies and are not mapped directly into daily P&L.

## Configuration

The entire experiment is controlled by YAML:

```yaml
project:
  seed: 20260714
  offline: true
  output_dir: artifacts

data:
  source: synthetic
  symbols: [ALPHA, BETA, GAMMA, DELTA]
  synthetic_observations: 1260

portfolio:
  method: risk_parity
  minimum_history: 252

model:
  models: [naive, ridge, random_forest]
  backtest_model: ridge
  minimum_train_size: 252
  test_size: 21
  step_size: 21
  gap: 1

backtest:
  signal_lag: 1
  transaction_cost_bps: 5.0
  slippage_bps: 1.0
  target_volatility: 0.15
```

See [configs](configs/) for offline, equity, conservative-allocation, and deep-learning
examples.

## Commands

```text
qflab demo          Run the complete deterministic offline study
qflab run           Run an end-to-end study from any YAML configuration
qflab generate      Generate a validated synthetic price CSV
qflab validate      Validate a price CSV against the data contract
qflab version       Print package and interpreter versions
```

Use `qflab <command> --help` for command-specific arguments.

## Online data

Online downloads are optional and isolated from the deterministic test suite:

```bash
python -m pip install -e ".[data]"
qflab run --config configs/equity_analysis.example.yaml
```

Downloaded data are provider-dependent and may contain survivorship, revision, timezone,
corporate-action, or licensing limitations. The project never silently switches from an
adjusted-price series to an unadjusted one.

## Optional deep-learning experiment

```bash
python -m pip install -e ".[deep]"
PYTHONPATH=src python examples/deep_learning_forecast.py
```

The neural models are deliberately small baselines. They use chronological validation,
training-fold-only scaling, deterministic seeds where supported, early stopping, and a
causal mask for the Transformer. They are not presented as superior to linear models.

## C++20 Monte Carlo engine

The C++ component can be built independently:

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build --parallel
ctest --test-dir cpp/build --output-on-failure
./cpp/build/qflab_mc --paths 200000 --seed 42
```

It implements geometric-Brownian-motion terminal sampling, discounted European option
payoffs, online variance, confidence intervals, and Black–Scholes benchmarks. Python keeps
a fully tested NumPy fallback so the C++ tool is an enhancement rather than a runtime
requirement.

## Testing and quality

```bash
python -m pip install -e ".[dev]"
pytest --cov=qf_lab --cov-report=term-missing
ruff check src tests examples scripts
ruff format --check src tests examples scripts
mypy src/qf_lab
```

The core suite can also run with the standard library test runner:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

High-value tests include hand-computed return/risk examples, covariance PSD checks,
optimisation constraints, future-shock prefix invariance, fold-local scaling, exact
transaction-cost accounting, Monte Carlo reproducibility, and the complete offline pipeline.

GitHub Actions run the Python matrix, offline CLI smoke test, package and documentation builds,
and C++ tests.
Online-provider tests are not a pull-request merge gate.

## Repository structure

```text
src/qf_lab/
├── analytics/       Descriptive, factor, covariance, volatility, performance
├── backtesting/     Splits, costs, accounting, engine, evaluation
├── data/            Sources, validation, cleaning, simulation
├── features/        Causal rolling features and forward labels
├── models/          Baselines, scikit-learn and optional PyTorch models
├── optimization/    Mean–variance, Sharpe, risk parity and frontiers
├── pipelines/       End-to-end orchestration and artifact provenance
├── reporting/       Tables, figures and research reports
├── risk/            VaR, expected shortfall, stress and diagnostics
└── strategies/      Benchmark, momentum, mean reversion and ML signals
```

## Reproducibility contract

Each run manifest records:

- the canonical configuration hash;
- the generated or loaded data hash;
- the executing package-source hash;
- the random seed and run identifier;
- Python and package versions;
- the current Git commit when available;
- temporal leakage safeguards; and
- the artifact root, with the exact file inventory in `artifact_index.json`.

The simulator accepts an explicit `numpy.random.Generator`. Tests do not depend on the
network, current market prices, wall-clock ordering, or mutable global state.

## Limitations

- Synthetic results demonstrate implementation behavior, not market predictability.
- Historical estimates are sensitive to sample choice and regime change.
- Gaussian and Cornish–Fisher risk approximations can be unreliable in extreme tails.
- A backtest does not remove selection bias, multiple testing, survivorship bias, market
  impact, or the gap between adjusted closing prices and executable quotes.
- Yahoo-style data are convenient for research but are not a point-in-time institutional
  feed.
- The system intentionally does not submit live orders.

See [Model card](MODEL_CARD.md) and [Limitations](docs/limitations.md) before interpreting
any output.

## Documentation

- [Architecture](docs/architecture.md)
- [Data contract](docs/data_contract.md)
- [Mathematical methods](docs/mathematical_methods.md)
- [Backtesting methodology](docs/backtesting.md)
- [Model validation](docs/model_validation.md)
- [Reproducibility](docs/reproducibility.md)
- [Research report guide](docs/research_report.md)

## Roadmap

- Probabilistic forecasts with calibrated prediction intervals.
- Student-\(t\) and filtered historical simulation.
- Point-in-time fundamentals with explicit release timestamps.
- Multi-period portfolio optimisation and turnover constraints.
- Bootstrap uncertainty intervals and multiple-testing corrections.
- A paper-trading adapter behind explicit risk and credential boundaries.

## Contributing and citation

Contributions should include tests, temporal assumptions, and documentation. See
[CONTRIBUTING.md](CONTRIBUTING.md).

If this project supports academic work, cite the metadata in [CITATION.cff](CITATION.cff).

## License

MIT. See [LICENSE](LICENSE).

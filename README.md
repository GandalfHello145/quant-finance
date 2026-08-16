# Quant Finance Lab

[![CI](https://github.com/GandalfHello145/quant-finance/actions/workflows/ci.yml/badge.svg)](https://github.com/GandalfHello145/quant-finance/actions/workflows/ci.yml)
[![CodeQL](https://github.com/GandalfHello145/quant-finance/actions/workflows/codeql.yml/badge.svg)](https://github.com/GandalfHello145/quant-finance/actions/workflows/codeql.yml)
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
- **Research inference** — common-window evaluation, stationary-bootstrap uncertainty
  intervals, and White's Reality Check for a declared strategy family.
- **Research outputs** — manifests, CSV/JSON results, plots, and a review-oriented Markdown
  report with linked deterministic figures, SHA-256 file integrity, and immutable staged
  publication.
- **Interactive review** — an optional Streamlit/Plotly artifact explorer for provenance,
  performance, inference, risk, models, and data diagnostics.
- **C++20 numerical component** — reproducible Monte Carlo simulation and Black–Scholes
  analytics with a standalone test target.

## One-command offline demonstration

The default run requires no market-data API and makes no network request.

```bash
git clone https://github.com/GandalfHello145/quant-finance.git
cd quant-finance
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
├── backtest_common_metrics.json
├── comparison_window.json
├── strategy_returns_common.csv
├── performance_inference.csv
├── strategy_return_differentials.csv
├── reality_check.json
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

The central invariant is that a decision at time $t$ may use only information available by
$t$. If $w_t$ is a target generated after observing time $t$, the default engine applies it
no earlier than $t+1$.

The engine uses an explicit row-$t$ accounting convention. Let $R_t$ be the vector of simple
asset returns, $w_t^-$ the drifted weights immediately before trading, $w_t^+$ the executed
weights that earn $R_t$, and $C_t$ the proportional cost charged on the trade
$w_t^+-w_t^-$. With the default one-period lag, a target decided at $t-1$ can first enter
$w_t^+$. The gross portfolio return is $G_t=(w_t^+)^\top R_t$, and the exact net-return
convention is

```math
1+R_t^{\mathrm{net}}
=
(1-C_t)(1+G_t).
```

Thus transaction costs, slippage, and their interaction with the period return are accounted
for explicitly rather than subtracted as an after-the-fact approximation. After the return,
the holdings drift into the next row's pre-trade weights:

```math
w_{t+1,i}^-
=
\frac{w_{t,i}^+(1+R_{t,i})}{1+G_t}.
```

## Mathematical foundations

### Returns and volatility

For adjusted price $P_{t,i}>0$, the package distinguishes simple return $R_{t,i}$ from log
return $r_{t,i}$:

```math
R_{t,i}
=
\frac{P_{t,i}}{P_{t-1,i}}-1,
\qquad
r_{t,i}
=
\log P_{t,i}-\log P_{t-1,i}.
```

The distinction is maintained throughout the code: simple returns drive portfolio wealth,
whereas log returns are additive across time and are useful for statistical modelling. The
Gaussian GARCH(1,1) recursion is

```math
\sigma_t^2
=
\omega+\alpha\varepsilon_{t-1}^2+\beta\sigma_{t-1}^2,
\qquad
\omega>0,
\quad
\alpha,\beta\geq0,
\quad
\alpha+\beta<1.
```

With IID standardized innovations $z_t=\varepsilon_t/\sigma_t\sim\mathcal{N}(0,1)$, the final
inequality gives a finite unconditional second moment in the fitted model.

### Tail risk

Portfolio loss follows the positive-loss convention

```math
L_t=-w^\top R_t.
```

For loss distribution function $F_L(\ell)=\Pr(L\leq\ell)$ and confidence level
$q\in(0,1)$, value at risk and expected shortfall are defined by

```math
\operatorname{VaR}_q(L)
=
\inf\{\ell:F_L(\ell)\geq q\},
\qquad
\operatorname{ES}_q(L)
=
\frac{1}{1-q}\int_q^1\operatorname{VaR}_u(L)\,du.
```

The historical estimator handles finite-sample tail mass explicitly. Under a Gaussian loss
model with mean $\mu_L$ and standard deviation $\sigma_L$, the closed forms are

```math
\operatorname{VaR}_q(L)
=
\mu_L+\sigma_L\Phi^{-1}(q),
\qquad
\operatorname{ES}_q(L)
=
\mu_L+\sigma_L\frac{\phi(\Phi^{-1}(q))}{1-q}.
```

Here $\Phi$ and $\phi$ are the standard-normal distribution and density functions. Gaussian
and historical estimates are reported alongside alternative tail and stress diagnostics;
none is treated as a complete description of risk.

### Portfolio risk and optimisation

For covariance matrix $\Sigma$, portfolio variance, volatility, and Euler component risk
contributions are

```math
\sigma_p^2=w^\top\Sigma w,
\qquad
\sigma_p=\sqrt{w^\top\Sigma w},
\qquad
\operatorname{RC}_i
=
w_i\frac{(\Sigma w)_i}{\sigma_p},
\qquad
\sum_i\operatorname{RC}_i=\sigma_p.
```

The mean–variance portfolio solves the constrained, fully invested problem

```math
\min_w
\left\{
\frac{\gamma}{2}w^\top\Sigma w-\mu^\top w
\right\},
\qquad
\mathbf{1}^\top w=1,
\qquad
\gamma>0,
```

with long-only or user-specified bounds. For a nondegenerate portfolio with $\sigma_p>0$,
risk parity seeks prescribed risk-budget shares $b_i>0$ satisfying
$\operatorname{RC}_i/\sigma_p=b_i$ and $\sum_i b_i=1$. Singular covariance inputs can make
those ratios undefined and require explicit diagnostic review.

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

The default model configurations include a naive baseline alongside the advanced estimators.
Statistical prediction metrics are reported separately from economic backtest metrics;
training loss is never treated as evidence of profitability. Custom configurations may select
a different model set, so comparative claims must state the configured baselines explicitly.

The economic model strategy is fixed by `model.backtest_model` before comparison scores are
read; the pipeline never backtests a winner chosen on those same folds. Forecast horizons
longer than one period remain statistical studies and are not mapped directly into daily P&L.
For the implemented one-period economic mapping, `backtest.signal_lag` must equal one; a
different lag is rejected rather than earning a forecast on the wrong return.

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
  target_symbol: ALPHA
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

inference:
  enabled: true
  bootstrap_samples: 1000
  confidence_level: 0.95
  expected_block_length: 10
  benchmark: buy_and_hold
```

See [configs](configs/) for offline, equity, conservative-allocation, and deep-learning
examples.

## Commands

```text
qflab demo          Run the complete deterministic offline study
qflab run           Run an end-to-end study from any YAML configuration
qflab generate      Generate a validated synthetic price CSV
qflab validate      Validate a price CSV against the data contract
qflab dashboard     Launch the interactive artifact explorer
qflab version       Print package and interpreter versions
```

Use `qflab <command> --help` for command-specific arguments.

To explore completed runs interactively:

```bash
python -m pip install -e ".[dashboard]"
qflab dashboard --artifact-root artifacts
```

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
training-only scaling, deterministic seeds where supported, early stopping, an untouched
chronological test partition, and a causal mask for the Transformer. They are not presented as
superior to linear models.

## C++20 Monte Carlo engine

The C++ component can be built independently:

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build --parallel
ctest --test-dir cpp/build --output-on-failure
./cpp/build/qflab_mc --paths 200000 --seed 42
```

It implements geometric-Brownian-motion terminal sampling, discounted European option
payoffs, online variance, confidence intervals, and Black–Scholes benchmarks. It is an
independent executable and test target; the Python portfolio-loss Monte Carlo module solves a
different problem and is not described as an option-pricing fallback.

## Testing and quality

```bash
python -m pip install -e ".[dev]"
pytest --cov=qf_lab --cov-report=term-missing
ruff check src tests examples scripts
ruff format --check src tests examples scripts
mypy src/qf_lab
python scripts/check_markdown_math.py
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
├── inference/       Stationary bootstrap and data-snooping diagnostics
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
- the artifact root, exact file inventory, and SHA-256 payload digests in
  `artifact_index.json`.

Artifact bundles are written to a staging directory and published by one atomic rename only
after all tables, figures, reports, and checksums are complete. A verified directory with the
same content-derived run ID is retained immutably only when its substantive payload hashes
also match; a collision or nondeterministic rerun fails closed.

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
- [Mathematical notation](docs/math_notation.md)
- [Mathematical methods](docs/mathematical_methods.md)
- [Backtesting methodology](docs/backtesting.md)
- [Model validation](docs/model_validation.md)
- [Research inference](docs/research_inference.md)
- [Reproducibility](docs/reproducibility.md)
- [Research report guide](docs/research_report.md)

## Roadmap

- Probabilistic forecasts with calibrated prediction intervals.
- Configurable Student-$t$ Monte Carlo in the research pipeline and filtered historical
  simulation.
- Point-in-time fundamentals with explicit release timestamps.
- Multi-period portfolio optimisation and turnover constraints.
- Hansen SPA and probability-of-backtest-overfitting sensitivity studies.
- A paper-trading adapter behind explicit risk and credential boundaries.

## Contributing and citation

Contributions should include tests, temporal assumptions, and documentation. See
[CONTRIBUTING.md](CONTRIBUTING.md).

If this project supports academic work, cite the metadata in [CITATION.cff](CITATION.cff).

## License

MIT. See [LICENSE](LICENSE).

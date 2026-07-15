# Model card

## System

**Name:** Quant Finance Lab  
**Version:** 0.1.0  
**Type:** research platform combining deterministic analytics, optimisation, statistical
learning, optional neural sequence models, and historical simulation.

## Intended uses

- Reproducible quantitative-finance experiments.
- Educational demonstrations of return, risk, and portfolio mathematics.
- Comparison of time-series estimators and leakage-safe predictive baselines.
- Software-engineering portfolio work and extension by researchers.

## Out-of-scope uses

- Unattended live trading or automatic order submission.
- Individual investment advice.
- Regulatory, accounting, or production risk calculations.
- Claims of future profitability from synthetic or historical results.
- High-stakes allocation without independent data and model validation.

## Inputs

The core system receives a wide table of positive adjusted prices indexed by increasing unique
timestamps. Source, symbol universe, date range, missing-value policy, and annualisation are
explicit configuration fields.

The offline demonstration uses simulated correlated regime-switching prices. These data do not
represent actual securities.

## Outputs

- return and distribution statistics;
- covariance and volatility estimates;
- VaR, expected shortfall, drawdown, and scenario results;
- target portfolio weights;
- out-of-sample model predictions and error metrics;
- gross/net backtest returns, turnover, costs, and performance metrics; and
- a run manifest and research report.

## Models

Core predictive models are naive mean, regularized linear/logistic, and random-forest
baselines. Optional PyTorch models include an LSTM and causal Transformer.

All predictive evaluation uses chronological folds with a configurable gap. Preprocessing is
fitted within each training fold. Strategy execution applies at least one bar after a target
is formed.

## Evaluation

Numerical algorithms are tested against hand-computed examples, analytic identities, or
well-defined library references. Predictive models are evaluated only on stitched
walk-forward test predictions.

Statistical metrics and cost-adjusted portfolio metrics are reported separately. No threshold
for deployment readiness is defined because deployment is out of scope.

## Known limitations and risks

- Markets are nonstationary; historical relationships can disappear.
- Public adjusted-price histories may not be point-in-time.
- Universe selection may introduce survivorship and selection bias.
- Gaussian and expansion-based tail models can fail under extreme events.
- The default transaction-cost model omits liquidity and market impact.
- Repeated experimentation can overfit the nominal test period.
- Neural-network behavior may vary across accelerator environments.
- Synthetic results have no evidential value about real investment performance.

## Human oversight

A qualified reviewer should inspect the configuration, temporal assumptions, source data,
model-selection process, constraint feasibility, cost sensitivity, and generated manifest
before drawing conclusions. Any extension toward brokerage connectivity requires a separate
security and risk-control design.

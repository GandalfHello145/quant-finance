# Changelog

All notable changes are documented here. The project follows Semantic Versioning.

## [Unreleased]

### Planned

- Live paper-trading adapter with explicit safety limits.
- Probabilistic forecasts and calibrated prediction intervals.
- Multi-period portfolio optimisation with turnover constraints.

## [0.2.0] - 2026-08-16

### Added

- Common-window strategy evaluation with rebased performance and cost accounting.
- Stationary-bootstrap performance intervals and White's Reality Check for a declared
  strategy family.
- An optional Streamlit/Plotly artifact explorer for provenance, performance, inference,
  portfolio, risk, model, and data diagnostics.
- SHA-256 artifact inventories and immutable staged publication of completed research bundles.
- Exact forward-label end times, an explicit model target symbol, and persisted factor-source
  metadata.

### Fixed

- One-period model positions now move to cash whenever no out-of-sample forecast exists.
- Strategy comparisons no longer reward later-inception models for warm-up cash periods.
- Factor regressions no longer include the response asset in their universe proxy.
- Market-neutral prediction weights remain neutral after thresholds and binding caps.
- Capped risk-parity allocations are disclosed as heuristics with achieved risk-budget
  residuals instead of being reported as exact risk parity.
- Documentation no longer claims a Python option-pricing fallback or a generic rebalance mask.

## [0.1.0] - 2026-07-14

### Added

- Reproducible synthetic and CSV/Yahoo-style data ingestion.
- Statistical analytics, volatility models, risk measures, and scenario analysis.
- Portfolio optimisation and leakage-safe backtesting.
- Classical machine-learning baselines and optional PyTorch sequence models.
- End-to-end CLI research pipeline, reports, examples, tests, CI, and C++ Monte Carlo engine.

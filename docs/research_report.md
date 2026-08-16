# Research report guide

The generated report is intended to make an experiment reviewable. It is not only a list of
performance numbers.

## Required sections

1. **Research question** — what hypothesis or comparison was specified?
2. **Data** — source, universe, dates, price field, missing-value policy, and hash.
3. **Methods** — return convention, annualisation, estimators, model hyperparameters.
4. **Temporal design** — decision time, forecast horizon, split, gap, and execution lag.
5. **Risk** — VaR/ES method, confidence, drawdown, and covariance estimator.
6. **Portfolio construction** — objective, constraints, and rebalance rule.
7. **Results** — common-window economic metrics with transparent baselines, with lifecycle
   diagnostics labeled separately.
8. **Inference** — dependence-aware uncertainty, the declared strategy family, benchmark, and
   multiple-testing scope.
9. **Sensitivity** — costs, dates, seeds, block lengths, or relevant hyperparameters.
10. **Limitations** — known biases and what the experiment cannot establish.
11. **Reproducibility** — run ID, commit, environment, configuration, checksums, and artifact
    paths.

## Reading the output

The descriptive table is calculated on returns and does not alone imply a trading signal. The
risk table follows a positive-loss convention. The displayed portfolio weights are a
full-sample diagnostic allocation. Backtested strategic targets are re-estimated from expanding
history, saved separately, lagged, and may differ because of execution timing, constraints,
and rebalancing.

The model comparison table contains out-of-sample statistical errors. The primary backtest
table contains performance after the specified proportional costs on one synchronized
comparison window. Lifecycle metrics retain warm-up history and are diagnostic only. None of
these tables should be read without the fold count, effective sample, and inference scope.

The model used for an economic backtest is declared in `model.backtest_model` before the fold
scores are inspected. A multi-period forecast horizon is not mapped directly to daily P&L.

## Re-running

Copy the configuration saved inside the artifact directory and run:

```bash
qflab run --config path/to/configuration.yaml
```

If external data changed, the data hash and run ID will differ. A changed Git commit or package
version can also change results.

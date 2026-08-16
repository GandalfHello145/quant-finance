# Limitations and responsible interpretation

## Not financial advice

This software is for research, education, and portfolio demonstration. It does not recommend a
security, determine suitability, or account for an individual's objectives, liabilities,
taxes, liquidity needs, or legal constraints.

## Data limitations

- Convenience market-data providers are not institutional point-in-time databases.
- Adjustments, timestamps, and historical values can be revised.
- A current constituent list creates survivorship bias when projected backward.
- Delisted assets and bankruptcies may be absent.
- Daily data do not reveal executable intraday paths, spreads, queues, or market impact.
- Synthetic data verify behavior but cannot validate market predictability.

## Statistical limitations

- Financial return distributions are nonstationary and regime-dependent.
- Estimated means are particularly noisy.
- Covariance shrinkage improves stability but does not eliminate model error.
- Gaussian VaR understates some heavy-tail and dependence risks.
- Cornish–Fisher expansions can become unstable in extreme tails.
- Historical risk cannot represent events absent from the sample.
- Repeated model search inflates apparent out-of-sample success.
- Stationary-bootstrap inference assumes an approximately stationary, weakly dependent process;
  it cannot repair structural breaks or an undisclosed research history.

## Backtest limitations

- Proportional costs are a simplified approximation.
- There is no order book, fill probability, capacity, funding, margin-call, or borrow model.
- Adjusted closes are not guaranteed executable prices.
- The selected universe and date range are research choices.
- A one-bar execution lag removes one common bias but does not make a simulation fully
  point-in-time.
- Results do not include operational failures, latency, rejected orders, or broker risk.
- The common-window Reality Check covers only strategies persisted in the current run.

## Machine-learning limitations

Financial signal-to-noise ratios are low. Flexible models can fit transient patterns or data
artifacts. Feature scaling and chronological validation reduce specific biases but do not prove
that a relationship will persist.

Neural models are included as controlled baselines and engineering examples. No claim of
superiority or profitability is made.

## Appropriate use

Appropriate uses include:

- learning quantitative-finance methods;
- verifying formulas on controlled examples;
- comparing estimators under a common convention;
- prototyping reproducible research workflows; and
- studying leakage and cost sensitivity.

Inappropriate uses include unattended live trading, regulatory capital calculation, valuation
of a real portfolio without independent validation, or presenting synthetic/demo results as
investment performance.

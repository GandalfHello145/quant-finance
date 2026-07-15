# Backtesting methodology

## Objective

A backtest is an accounting simulation under declared information, decision, execution, and
cost assumptions. It is not a claim that the same orders could have been executed historically
at the recorded adjusted close.

## Event order

For the default daily close-to-close experiment:

1. returns for period \(t\) are realized by holdings selected earlier;
2. data stamped \(t\) become available;
3. the strategy computes a target after observing that data;
4. the target is delayed by `signal_lag >= 1`;
5. the portfolio trades toward the executable target;
6. turnover costs are deducted; and
7. the post-trade target is carried into the next period.

The central return equation is

$$
1+R_t^{\mathrm{strategy}}
=
(1-C_t)\left(1+w_{t-1}^{\mathsf T}R_t\right).
$$

Any strategy that internally shifts its signal must declare that behavior; double shifting
would introduce an unintended extra delay.

## Target and realized weights

Targets are cleaned before execution:

- an all-missing row means hold the drifted portfolio without rebalancing;
- a partially missing row is rejected rather than guessed;
- gross exposure is limited;
- optionally, ex ante volatility is scaled to a target; and
- an all-zero target remains cash rather than being normalized.

The engine records drifted pre-trade weights, executable positions, end-of-period weights,
turnover, costs, gross return, net return, and equity separately. The unlagged research targets
are saved by the end-to-end pipeline as separate CSV artifacts.

## Drift-aware turnover

If post-trade weights at \(t-1\) are \(w_{t-1}^+\), returns change their relative values. The
pre-trade weights at \(t\) are

$$
w_{i,t}^-
=
\frac{w_{i,t-1}^+(1+R_{i,t})}
{1+\sum_jw_{j,t-1}^+R_{j,t}}.
$$

Turnover compares new targets with \(w_t^-\), not stale \(w_{t-1}^+\). This distinction is
material for volatile assets and infrequent rebalancing.

## Costs

The default proportional model uses commission and slippage:

$$
C_t
=
\operatorname{TO}_t
\frac{b_{\mathrm{commission}}+b_{\mathrm{slippage}}}{10^4}.
$$

The rates are inputs in basis points. The same model should not be interpreted as a calibrated
market-impact estimate. It does not model bid/ask asymmetry, order type, intraday volatility,
queue position, partial fills, taxes, borrow fees, funding, or capacity.

Costs are charged on pre-return equity. If gross return is \(G_t\), the exact convention is
\(1+R_t^{net}=(1-C_t)(1+G_t)\). The fee is treated as funded proportionally across holdings,
so it does not change their relative end-of-period weights.

Sensitivity runs at several cost assumptions are more informative than reporting a single
optimistic number.

## Rebalancing

Strategies may emit daily targets while a rebalancing mask permits execution only every
\(k\) periods. Between rebalances, weights drift with returns. The research report states the
frequency and whether forecasts were refreshed more often than execution.

The strategic allocation backtest waits for `portfolio.minimum_history`, estimates weights
from the expanding return prefix available at that decision timestamp, and repeats the
estimation only at configured rebalance dates. The full-sample allocation shown in the report
is a descriptive diagnostic and is never applied retroactively from the first row.

## Volatility targeting

For unscaled target \(w_t\) and covariance estimate \(\widehat\Sigma_t\), forecast volatility
is

$$
\widehat\sigma_{p,t}
=
\sqrt{A\,w_t^{\mathsf T}\widehat\Sigma_tw_t}.
$$

With annual target \(\sigma^\star\), scale factor

$$
\lambda_t
=
\min
\left(
\lambda_{\max},
\frac{\sigma^\star}
{\widehat\sigma_{p,t}+\varepsilon}
\right)
$$

is applied using only trailing information. The leverage cap remains binding in low-volatility
periods.

## Benchmarks

At least one transparent benchmark should accompany every learned model:

- cash or zero return;
- buy and hold;
- equal weight;
- inverse volatility;
- moving-average trend; or
- a naive historical-mean forecast.

Comparisons use the same date range and cost convention.

## Failure modes

The following invalidate or materially weaken an experiment:

- using time-\(t\) close information and filling at the same close;
- randomly shuffling time-series observations;
- fitting a scaler on the complete dataset;
- tuning hyperparameters on the final reported period;
- using revised fundamentals at their observation date instead of publication date;
- filling missing observations backward;
- removing delisted assets without a terminal-value policy;
- applying transaction costs only after strategy selection;
- reporting the best of many trials without disclosing the selection process; and
- transforming an \(h\)-period label directly into daily P&L.

Accordingly, the core pipeline creates an economic model strategy only when
`features.forecast_horizon: 1`. Multi-period forecasts retain their chronological statistical
evaluation but are not converted into one-period returns.

## Interpretation

Backtest metrics are conditional on the exact universe, sample, data source, transforms,
model-search process, and execution assumptions. Confidence in a strategy requires evidence
outside this repository: independent data, pre-specified hypotheses, stability analysis,
capacity analysis, and prospective evaluation.

# Backtesting methodology

## Objective

A backtest is an accounting simulation under declared information, decision, execution, and
cost assumptions. It is not a claim that the same orders could have been executed historically
at the recorded adjusted close.

## Event order

For the default daily close-to-close experiment:

1. the portfolio enters period $t$ with weights $w_t^-$ carried from the preceding period;
2. a sufficiently lagged target becomes executable as post-trade weights $w_t^+$;
3. turnover costs $C_t$ are charged to pre-return equity;
4. asset return vector $R_t$ is realized and the portfolio earns
   $G_t=(w_t^+)^\top R_t$ before costs;
5. the weights drift with those returns into $w_{t+1}^-$; and
6. data stamped $t$ may be used to form a new research target, which can first execute after
   `signal_lag >= 1` periods.

The central return equation is

```math
1+R_t^{\mathrm{net}}
=
(1-C_t)\left(1+(w_t^+)^\top R_t\right).
```

Any strategy that internally shifts its signal must declare that behavior; double shifting
would introduce an unintended extra delay.

## Target and realized weights

Targets are cleaned before execution:

- an all-missing row means hold the drifted portfolio without rebalancing;
- a partially missing row is rejected rather than guessed;
- each complete target is constrained to the configured gross-exposure limit before execution;
- optionally, ex ante volatility is scaled to a target; and
- an all-zero target remains cash rather than being normalized.

The engine records drifted pre-trade weights, executable positions, end-of-period weights,
turnover, costs, gross return, net return, and equity separately. The end-to-end pipeline saves
the unlagged strategic targets and, when available, model-strategy targets as separate CSV
artifacts. Other benchmark target paths are not persisted as standalone target files.

The gross-exposure constraint is an execution-time target constraint, not a pathwise guarantee.
An all-missing hold row bypasses target cleaning, and subsequent relative asset returns can drift
the portfolio's gross exposure above the configured limit until a complete target executes.

## Drift-aware turnover

If post-trade weights at $t-1$ are $w_{t-1}^+$, the preceding period's asset returns change
their relative values. The pre-trade weights entering period $t$ are

```math
w_{t,i}^-
=
\frac{w_{t-1,i}^+(1+R_{t-1,i})}
{1+\sum_jw_{t-1,j}^+R_{t-1,j}}.
```

Turnover compares new targets with $w_t^-$, not stale $w_{t-1}^+$. This distinction is
material for volatile assets and infrequent rebalancing.

## Costs

Let $\Delta w_{t,i}=w_{t,i}^+-w_{t,i}^-$ denote the trade in asset $i$. The implementation
uses one-way absolute turnover

```math
\operatorname{TO}_t=\sum_i\left|\Delta w_{t,i}\right|.
```

This is not the half-turnover convention used in some literature. With commission and
slippage rates $b_{\mathrm{commission}}$ and $b_{\mathrm{slippage}}$ in basis points, and
optional convex-impact coefficient $\eta\geq0$, the cost fraction is

```math
C_t
=
\operatorname{TO}_t
\frac{b_{\mathrm{commission}}+b_{\mathrm{slippage}}}{10^4}
+
\eta\sum_i\left|\Delta w_{t,i}\right|^{3/2}.
```

The configured research pipeline uses the proportional terms; the impact parameter is an
engine-level sensitivity input. This model should not be interpreted as a calibrated
market-impact estimate. It does not model bid/ask asymmetry, order type, intraday volatility,
queue position, partial fills, taxes, borrow fees, funding, or capacity.

Costs are charged on pre-return equity. If gross return is $G_t$, the exact convention is
$1+R_t^{\mathrm{net}}=(1-C_t)(1+G_t)$. The fee is treated as funded proportionally
across holdings, so it does not change their relative end-of-period weights.

Here $C_t$ is a dimensionless cost fraction. If $E_t^-$ is equity immediately before the
trade, the `BacktestResult.costs` table records the currency amount $K_t=E_t^-C_t$ by
component, and `summary()["total_cost"]` is $\sum_t K_t$ in the same currency units as
`initial_capital`. It is therefore not a return statistic.

Sensitivity runs at several cost assumptions are more informative than reporting a single
optimistic number.

## Rebalancing

Strategies may emit complete daily targets or all-missing hold instructions. Between complete
targets, weights drift with returns. The configured `backtest.rebalance_frequency` currently
controls only the expanding-window strategic allocator. Trend, mean-reversion, and one-period
model targets execute whenever those strategy constructors emit a complete row; they do not
share a general rebalancing mask.

The strategic allocation backtest waits for `portfolio.minimum_history`, estimates weights
from the expanding return prefix available at that decision timestamp, and repeats the
estimation only at configured rebalance dates. The full-sample allocation shown in the report
is a descriptive diagnostic and is never applied retroactively from the first row.

A one-period model target is defined only where an out-of-sample prediction exists. Every other
row is an explicit zero/cash target. This prevents the final forecast in a fold or run from
persisting into periods for which the model produced no prediction. Because that label measures
the return from decision time $t$ to $t+1$, an enabled economic model backtest requires
`backtest.signal_lag: 1`; other lags are rejected instead of silently moving the forecast to
the wrong realized return.

## Volatility targeting

For unscaled target $w_t$ and covariance estimate $\widehat\Sigma_t$, forecast volatility
is

```math
\widehat\sigma_{p,t}
=
\sqrt{A\,w_t^\top\widehat\Sigma_t w_t}.
```

For finite positive $\widehat\sigma_{p,t}$, annual target $\sigma^\star$, gross exposure
$g_t=\lVert w_t\rVert_1$, and maximum gross exposure $L_{\max}$, the implementation uses

```math
\lambda_t
=
\min
\left(
\frac{\sigma^\star}{\widehat\sigma_{p,t}},
\frac{L_{\max}}{\max(g_t,10^{-15})}
\right)
```

and executes $\lambda_t w_t$. A non-finite or non-positive forecast leaves the already
gross-exposure-constrained target unchanged. The covariance window excludes $R_t$, so only
trailing information enters the scale. On complete target rows, the scale prevents the newly
executed target from exceeding $L_{\max}$ in low-volatility periods. Subsequent drift and
all-missing hold rows remain subject to the pathwise limitation described above.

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

- using time-$t$ close information and filling at the same close;
- randomly shuffling time-series observations;
- fitting a scaler on the complete dataset;
- tuning hyperparameters on the final reported period;
- using revised fundamentals at their observation date instead of publication date;
- filling missing observations backward;
- removing delisted assets without a terminal-value policy;
- applying transaction costs only after strategy selection;
- reporting the best of many trials without disclosing the selection process; and
- transforming an $h$-period label directly into daily P&L.

Accordingly, the core pipeline creates an economic model strategy only when
`features.forecast_horizon: 1`. Multi-period forecasts retain their chronological statistical
evaluation but are not converted into one-period returns.

See [Mathematical notation](math_notation.md) for symbol definitions and unit conventions, and
[Mathematical methods](mathematical_methods.md#10-backtest-accounting) for the full accounting
derivation.

## Interpretation

Backtest metrics are conditional on the exact universe, sample, data source, transforms,
model-search process, and execution assumptions. Confidence in a strategy requires evidence
outside this repository: independent data, pre-specified hypotheses, stability analysis,
capacity analysis, and prospective evaluation.

# Mathematical notation

This page collects the symbols and units shared by the data, risk, portfolio, model-validation,
and backtesting modules. A local section can introduce additional notation, but it should not
silently change the conventions below.

## Indices and vectors

| Symbol | Meaning |
|---|---|
| $t$ | observation or decision timestamp |
| $i,j$ | asset indices |
| $P_{t,i}>0$ | adjusted price of asset $i$ at time $t$ |
| $r_{t,i}=\log(P_{t,i}/P_{t-1,i})$ | one-period log return |
| $R_{t,i}=P_{t,i}/P_{t-1,i}-1$ | one-period simple return |
| $w_t$ | target portfolio-weight vector decided at time $t$ |
| $\mathbf{1}$ | vector of ones of the required dimension |
| $I$ | identity matrix of the required dimension |

Vectors are column vectors unless stated otherwise. Thus $(w_t^+)^\top R_t$ is the simple
portfolio return earned by the executable weights before costs, while full investment for a
generic weight vector is written $\mathbf{1}^\top w=1$.

Log returns add across time, whereas simple returns compound:

```math
\sum_{s=1}^{h} r_{t+s}
=
\log\!\left(\frac{P_{t+h}}{P_t}\right),
\qquad
\prod_{s=1}^{h}(1+R_{t+s})-1
=
\frac{P_{t+h}}{P_t}-1.
```

These two return definitions agree only to first order for small changes; they are not
interchanged implicitly.

## Estimates and risk quantities

| Symbol | Meaning |
|---|---|
| $\mu$ | expected periodic return vector |
| $\Sigma$ | periodic return covariance matrix |
| $\widehat\mu,\widehat\Sigma$ | sample or model estimates |
| $A$ | observations per year, supplied explicitly |
| $q\in(0,1)$ | confidence level, such as $q=0.99$ |
| $L_t=-w^\top R_t$ | portfolio loss under the positive-loss convention |
| $\operatorname{VaR}_q(L)$ | $q$-quantile of loss $L$ |
| $\operatorname{ES}_q(L)$ | mean loss in the upper $1-q$ tail, with boundary-mass handling |

Volatility scales by $\sqrt A$ under the project's ordinary annualisation convention. Mean
simple return scales by $A$. These are reporting conventions, not claims that returns are
independent or identically distributed.

## Backtest timing

The superscripts on weights describe their state within one accounting period:

| Symbol | Meaning |
|---|---|
| $w_t^{-}$ | weights entering period $t$, after the preceding period's drift and before a new trade |
| $w_t^{+}$ | executable weights after the start-of-period $t$ rebalance |
| $R_t$ | vector of asset returns realized during period $t$ |
| $C_t$ | proportional transaction cost charged to pre-return equity |
| $E_t^-$ | portfolio equity immediately before the period-$t$ cost is charged |
| $K_t=E_t^-C_t$ | transaction-cost amount in the currency units of portfolio equity |
| $G_t=(w_t^+)^\top R_t$ | gross portfolio return before transaction costs |
| $R_t^{\mathrm{net}}$ | portfolio return after transaction costs |

A target calculated with data stamped $t$ cannot earn a return that has already occurred. The
configured signal lag maps research targets to later executable weights. Asset returns then
drift the post-trade weights according to

```math
w_{t+1,i}^-
=
\frac{w_{t,i}^+(1+R_{t,i})}
{1+\sum_j w_{t,j}^+R_{t,j}}.
```

Under the default accounting convention,

```math
1+R_t^{\mathrm{net}}=(1-C_t)(1+G_t).
```

See [Backtesting methodology](backtesting.md) for the event order and drift-aware turnover.

## Units and signs

- Returns, volatility, weights, and proportional costs are stored as decimals: $1\%=0.01$.
- `BacktestResult.costs` stores currency amounts $K_t$, not proportional costs $C_t$;
  `summary()["total_cost"]` is their currency-denominated sum.
- One basis point is $10^{-4}$; $b$ basis points are converted to $b/10^4$.
- Reported losses, VaR, and expected shortfall use a positive-loss convention.
- Dates are chronological labels; row count is never used to infer an exchange calendar.
- A hat denotes an estimate, not necessarily an unbiased estimator.
- Undefined quantities are reported explicitly as `NaN` unless a method documents a different
  finite boundary convention, such as an empty transition cell in a likelihood calculation.

## Rendering on GitHub

Inline mathematics uses dollar delimiters, for example `$R_t=P_t/P_{t-1}-1$`. Displayed
mathematics uses fenced `math` blocks, which GitHub renders directly and MkDocs passes to
MathJax through SuperFences. The documentation avoids custom LaTeX macros and unsupported
document environments so the same source renders consistently in both places.

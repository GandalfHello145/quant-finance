# Discrete hedging, financing, transaction costs, and tail risk

The [frequency study](../paper/article.pdf) compares stock trading schedules.
The [fee timing study](../paper/timing.pdf) varies the fee rate across trading dates.
Both use the same call writer’s cash account.

## 1. Hypotheses and conventions

Appendix A of the [mathematical supplement](../paper/supplement.pdf) specifies
the dates, stock positions and borrowing convention. The stock pays no
dividends. Positive and negative cash balances accrue at the same rate.

Spot and variance arrays both have shape `(n_paths, n_steps + 1)` and include
time zero. Spot must be positive. Pass the positive part of the raw Euler
variance to the hedge. Use the same initial premium across policies.
`hedge_every` counts grid intervals between trades. If the step count leaves
a remainder, cash accrues over that shorter last interval before liquidation.

## 2. Self-financing accounting

The writer pays a proportional fee on the opening purchase, subsequent
adjustments and liquidation. The terminal profit `pnl` equals
`terminal_wealth` after subtracting the option payoff. The field
`transaction_costs` sums the fees on their payment dates. To express their
cost at expiry, each fee must earn interest from its own payment date.

In Appendix A, the three fees sum to 1.55 currency units. Their combined
cost at expiry is 1.688. The [accounting tests](../tests/test_hedging.py)
reconstruct each trade, the last partial interval and the terminal payoff.

## 3. Implemented hedge strategies

| Value of `strategy` | Stock position |
|---|---|
| `bs` | Black–Scholes delta at a fixed `hedge_vol` |
| `instantaneous_vol` | Black–Scholes delta at the current effective spot volatility |
| `heston` | Central spot difference of the Heston call price at fixed variance |
| Callable | A function of current spot, current variance and time remaining |

The instantaneous rule uses the square root of the current variance.
It does not fit a local volatility surface. The Heston rule uses a relative
spot bump of 0.1% by default and two Fourier valuations per observation.
The engine checks `max_heston_evaluations` before computing those prices.
The result is sensitive to integration and differencing errors near expiry.

## 4. Why finer hedging does not remove every error

Section 1 of [Hedging errors and simulation benchmarks](../paper/methods.pdf)
derives the local variance-minimizing stock position. Even continuous
trading leaves an unhedgeable component when the option has variance
sensitivity, the variance shock is nonzero and the two Brownian drivers
are imperfectly correlated. The local minimizer serves as a benchmark.
The `heston` strategy estimates the partial derivative with respect to spot.

## 5. Empirical VaR and expected shortfall

A loss is the negative of terminal profit. The [risk code](../src/svlab/risk.py)
integrates the empirical loss quantile, counting only the fraction of a
boundary observation needed to fill the tail. Section 2 of the
[methods note](../paper/methods.pdf) works through a four-observation example.
The [tests](../tests/test_risk.py) include ties and negative losses.

For distributions with atoms see [Rockafellar and Uryasev (2002)](https://doi.org/10.1016/S0378-4266(02)00271-6)
and [Acerbi and Tasche (2001)](https://arxiv.org/abs/cond-mat/0104295).

## 6. Reproducible API example and checks

This example uses one bank of simulated paths for nine comparisons. It
holds the hedge volatility at 20% to illustrate the API. The published
frequency study instead holds the initial implied volatility fixed.

```python
import numpy as np
from svlab.models import HestonParams
from svlab.pricing import heston_call
from svlab.simulation import simulate_heston
from svlab.hedging import simulate_hedge

params = HestonParams(2.0, 0.04, 0.5, -0.7, 0.04)
premium = heston_call(100.0, 100.0, 1.0, 0.02, params, quadrature_order=512)
paths = simulate_heston(
    100.0, 1.0, 0.02, params, 2048, 256,
    np.random.default_rng(20260907), return_paths=True,
)
effective_variance = np.maximum(paths.variance_paths, 0.0)
results = []
for hedge_every in (1, 5, 21):
    for cost_rate in (0.0, 0.0005, 0.001):
        result = simulate_hedge(
            paths.spot_paths, effective_variance, strike=100.0,
            maturity=1.0, rate=0.02, initial_premium=premium,
            strategy="bs", hedge_vol=0.20,
            hedge_every=hedge_every, cost_rate=cost_rate,
        )
        results.append(result.summary(confidence=0.95))
        print(hedge_every, cost_rate, results[-1]["rmse"])
```

## 7. Interpretation and limitations

For a paired comparison, subtract the losses on each shared path before
estimating the sampling variance. Changing the hedge frequency on a fixed
grid leaves the simulation step unchanged. Finer trading can increase fees
even when it reduces the error before costs. The simulated loss frequencies
are conditional on a pricing model. Estimating historical loss frequencies
would require a separate physical law.

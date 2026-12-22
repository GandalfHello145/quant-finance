# Discrete hedging, financing, transaction costs, and tail risk

The engine sells one European call, receives a specified premium, and trades stock on supplied simulated paths. Its purpose is to expose the interaction between discrete trading, volatility model mismatch, incomplete markets, and transaction costs. Every cash flow is recorded explicitly. Default experiments reuse the same paths for all strategies and hedge frequencies.

## 1. Hypotheses and conventions

Let the call strike be $`K>0`$, its maturity $`T>0`$, and its payoff $`H=(S_T-K)^+`$. The stock pays no dividends. Cash can be positive or negative and grows at the same constant continuously compounded rate $`r\in\mathbb{R}`$. There are no stock-borrow restrictions, financing spreads, margin calls, or option bid/ask fees. Stock transactions incur a proportional cash fee $`\lambda S|\Delta\delta|`$, where $`\lambda\geq0`$ and $`\delta`$ is the number of shares.

Input arrays have shape `(n_paths, n_steps + 1)` and include time zero. The simulation grid is uniform, $`t_j=jT/N`$. Hedge dates are a subset of this grid,

```math
0=u_0 < u_1<\cdots < u_{M-1} < u_M=T.
```

`hedge_every=h` selects indices $`0,h,2h,\ldots`$ strictly before $`N`$. The final interval may be shorter than $`h`$ grid steps. The position selected at $`u_j`$ is held until $`u_{j+1}`$; at $`T`$ it is liquidated without purchasing a new maturity delta.

Spots must be finite and strictly positive. The hedge engine takes **effective nonnegative variance**. When the full-truncation Euler simulator returns a raw variance variable that is negative at some dates, the experiment passes `np.maximum(raw_variance, 0.0)`. This is the positive part used in the simulator's diffusion coefficients. It is not a claim that the raw discretization preserves positivity or that its clipping is exact simulation.

The initial premium $`P_0`$ is a required input, either one scalar or one value per path. In strategy comparisons, use the same premium across strategies so that differences measure hedging behavior. Changing the premium changes terminal P&L by the premium difference multiplied by $`e^{rT}`$.

## 2. Self-financing accounting

**Definition.** Let $`C_j`$ denote cash immediately after the trade at $`u_j`$ and let $`\delta_j`$ denote shares held after that trade. Positions may depend on the current spot, current variance, and time to maturity. Future path values are never passed to a strategy callback.

At initiation, the writer receives $`P_0`$, purchases $`\delta_0`$ shares, and pays the initial stock fee

```math
\begin{aligned}
F_0 &= \lambda S_0|\delta_0|,\\
C_0 &= P_0-\delta_0S_0-F_0.
\end{aligned}
```

For each intermediate hedge date $`j=1,\ldots,M-1`$, the old cash balance first accrues interest. The share increment is then financed from that balance:

```math
\begin{aligned}
C_j^- &= C_{j-1}e^{r(u_j-u_{j-1})},\\
q_j &= \delta_j-\delta_{j-1},\\
F_j &= \lambda S_{u_j}|q_j|,\\
C_j &= C_j^- -q_jS_{u_j}-F_j.
\end{aligned}
```

This rule handles both purchases and sales. When $`q_j<0`$, $`-q_jS_{u_j}`$ credits stock-sale proceeds to cash, while $`F_j`$ remains a positive expense. A negative cash balance accrues negative interest when $`r>0`$.

At maturity, cash accrues over the last interval and the old stock position is liquidated:

```math
\begin{aligned}
F_M &= \lambda S_T|\delta_{M-1}|,\\
W_T &= C_{M-1}e^{r(T-u_{M-1})}+\delta_{M-1}S_T-F_M,\\
\Pi &= W_T-(S_T-K)^+.
\end{aligned}
```

`terminal_wealth` is $`W_T`$ and `pnl` is $`\Pi`$. These are terminal currency amounts, not discounted values. Positive P&L is a profit for the call writer. Neither the initial premium nor the terminal option payoff is omitted.

**Proposition: financed cost identity.** Suppose two accounts use the same premium and exactly the same share positions on the same stock path. One account pays fees $`F_j`$, and the other has zero transaction costs. Their terminal P&Ls satisfy

```math
\Pi^{\lambda}=\Pi^0-\sum_{j=0}^{M} F_j e^{r(T-u_j)}.
```

**Proof.** The initial cash difference is $`D_0=C_0^\lambda-C_0^0=-F_0`$. At an intermediate trade the stock payment cancels when accounts are subtracted, so

```math
\begin{aligned}
D_j
&= D_{j-1}e^{r(u_j-u_{j-1})}-F_j\\
&= -\sum_{i=0}^{j-1}F_i e^{r(u_{j-1}-u_i)}e^{r(u_j-u_{j-1})}-F_j\\
&= -\sum_{i=0}^{j}F_i e^{r(u_j-u_i)}.
\end{aligned}
```

The second equality follows inductively from the formula at date $`j-1`$. At maturity, liquidation proceeds and option payoffs are the same in both accounts, so accruing $`D_{M-1}`$ and deducting $`F_M`$ gives the stated formula. Since all discount factors are positive, nonnegative fees reduce P&L path by path, including when $`r<0`$.

The reported `transaction_costs` is $`\sum_jF_j`$, the sum of fees actually paid. It can differ from the terminal financed drag above when $`r\ne0`$. The reported dollar `turnover` is

```math
A=|\delta_0|S_0+\sum_{j=1}^{M-1}|\delta_j-\delta_{j-1}|S_{u_j}+|\delta_{M-1}|S_T,
\qquad \sum_j F_j=\lambda A.
```

**Hand calculation used by the tests.** Take $`S=(100,110,90)`$, dates $`(0,1,2)`$, $`P_0=10`$, $`K=100`$, $`r=\log(1.1)`$, $`\lambda=0.01`$, and positions $`(0.5,0.8)`$. Then

```math
\begin{aligned}
C_0 &=10-0.5(100)-0.01(50)=-40.50,\\
C_1 &=-40.50(1.1)-0.3(110)-0.01(33)=-77.88,\\
W_T &=-77.88(1.1)+0.8(90)-0.01(72)=-14.388,\\
H &= (90-100)^+=0,\\
\Pi &=-14.388,\\
\sum_jF_j&=0.50+0.33+0.72=1.55.
\end{aligned}
```

The terminal financed cost is $`0.50(1.1)^2+0.33(1.1)+0.72=1.688`$, which matches the tested difference from the zero-cost account.

## 3. Implemented hedge strategies

Let $`\tau=T-t>0`$, and let $`\Phi`$ be the standard normal distribution function. For constant positive volatility $`\sigma`$, the Black–Scholes call delta with zero dividends is

```math
\delta^{\mathrm{BS}}(t,s;\sigma)=\Phi(d_1),
\qquad
d_1=\frac{\log(s/K)+(r+\sigma^2/2)\tau}{\sigma\sqrt\tau}.
```

The deterministic $`\sigma=0`$ case is treated separately: delta is $`1`$ when $`s>Ke^{-r\tau}`$ and $`0`$ when $`s < Ke^{-r\tau}`$. At equality the call value has a kink; the implementation chooses $`1/2`$ as a numerical convention, not as a claim of classical differentiability.

| Strategy | Implemented position | Interpretation |
|---|---|---|
| `bs` | $`\delta^{\mathrm{BS}}(t,S_t;\bar\sigma)`$ | Fixed user-specified volatility |
| `instantaneous_vol` | $`\delta^{\mathrm{BS}}(t,S_t;\sqrt{v_t^+})`$ | Inserts current effective instantaneous volatility into BS |
| `heston` | $`[C(t,S_t+b,v_t)-C(t,S_t-b,v_t)]/(2b)`$ | Central finite difference of Heston price, holding variance fixed |
| Callable | $`f(S_t,v_t,T-t)`$ | User-supplied adapted current-state strategy |

The instantaneous-volatility strategy is a heuristic. It does **not** implement a calibrated Dupire local-volatility model, infer an implied-volatility surface, or account for the full future variance distribution.

For the Heston strategy, $`b=10^{-3}S_t`$ by default. Remaining maturity and current variance replace the original maturity and initial variance in the pricing problem; the other Heston parameters remain fixed. Finite-difference error and Fourier quadrature error can affect the delta, particularly near expiry. No clipping to $`[0,1]`$ is applied to conceal a pricing issue.

Heston delta is an opt-in small-experiment strategy. It performs two Fourier valuations per path per hedge date and checks the total count against `max_heston_evaluations` before starting. The standard large Monte Carlo study uses the inexpensive vectorized strategies. Raising the explicit budget permits larger Heston runs but does not make them efficient.

## 4. Why finer hedging does not remove every error

This subsection concerns a continuous-time idealization with zero costs. Assume a Heston risk-neutral model,

```math
\begin{aligned}
dS_t &= rS_t\,dt+S_t\sqrt{v_t}\,dW_t^S,\\
dv_t &= \kappa(\theta-v_t)\,dt+\xi\sqrt{v_t}\,dW_t^v,\\
d\langle W^S,W^v\rangle_t&=\rho\,dt.
\end{aligned}
```

Assume the option value $`C(t,s,v)`$ is sufficiently differentiable in the interior for Itô's formula and solves its pricing PDE. Assume enough local square integrability for the displayed stochastic differentials. The PDE cancels the finite-variation terms to give

```math
dC_t=rC_t\,dt+C_sS_t\sqrt{v_t}\,dW_t^S+C_v\xi\sqrt{v_t}\,dW_t^v.
```

A continuously rebalanced self-financing stock/cash account $`V_t`$ satisfies

```math
\begin{aligned}
dV_t
&=\delta_t\,dS_t+r(V_t-\delta_tS_t)\,dt\\
&=rV_t\,dt+\delta_tS_t\sqrt{v_t}\,dW_t^S.
\end{aligned}
```

Subtracting the option differential from the account differential, with $`E_t=V_t-C_t`$, gives

```math
dE_t=rE_t\,dt+(\delta_t-C_s)S_t\sqrt{v_t}\,dW_t^S-C_v\xi\sqrt{v_t}\,dW_t^v.
```

The implemented Heston delta is the partial derivative $`C_s`$. Even if it is evaluated exactly and trading becomes continuous, its discounted error retains

```math
d(e^{-rt}E_t)=-e^{-rt}C_v\xi\sqrt{v_t}\,dW_t^v.
```

Thus an error-versus-frequency plot must not be interpreted as proof that stock-only partial-delta hedging converges to perfect replication under stochastic volatility.

For completeness, the conditional instantaneous variance rate of the error diffusion is

```math
\begin{aligned}
\mathcal{V}&=v\left[S^2(\delta-C_s)^2+\xi^2C_v^2-2\rho\xi S(\delta-C_s)C_v\right]\\
&=v\left[(S(\delta-C_s)-\rho\xi C_v)^2+(1-\rho^2)\xi^2C_v^2\right].
\end{aligned}
```

When $`S>0`$ and $`v>0`$, minimizing this quadratic over the current stock position yields

```math
\delta_{\mathrm{loc}}=C_s+\frac{\rho\xi}{S}C_v.
```

This last strategy is **not implemented**. The calculation identifies a local diffusion-variance minimizer; by itself it is not a proof of a globally optimal discrete strategy with transaction costs. Its remaining instantaneous variance rate is $`v(1-\rho^2)\xi^2C_v^2`$, which is positive when $`v>0`$, $`|\rho|<1`$, $`\xi>0`$, and $`C_v\ne0`$.

## 5. Empirical VaR and expected shortfall

For P&L observations $`\Pi_1,\ldots,\Pi_n`$, define losses $`L_i=-\Pi_i`$. A positive loss is adverse. Negative loss VaR or ES is possible when the sampled outcomes are profitable; the implementation does not floor risk measures at zero.

Let $`F_n(x)=n^{-1}\sum_i\mathbf1_{\{L_i\leq x\}}`$. For $`0<\alpha<1`$, define

```math
\operatorname{VaR}_\alpha=\inf\{x:F_n(x)\geq\alpha\},
\qquad
\operatorname{ES}_\alpha=\frac1{1-\alpha}\int_\alpha^1\operatorname{VaR}_u\,du.
```

If $`L_{(1)}\leq\cdots\leq L_{(n)}`$, then $`\operatorname{VaR}_\alpha=L_{(\lceil n\alpha\rceil)}`$. To compute ES, sort in descending order $`\ell_1\geq\cdots\geq\ell_n`$, set $`a=n(1-\alpha)`$, $`m=\lfloor a\rfloor`$, and $`\beta=a-m`$. The exact empirical tail average is

```math
\operatorname{ES}_\alpha
=\frac{\sum_{i=1}^{m}\ell_i+\beta\ell_{m+1}}{a}.
```

When $`m=0`$, the sum is empty and the result is the largest loss. When $`\beta=0`$, the boundary term is omitted. Each observation occupies an interval of width $`1/n`$ in the quantile function. The integration interval $`(\alpha,1)`$ covers the largest $`m`$ such intervals and a fraction $`\beta`$ of the next; multiplying by $`n`$ gives the displayed formula. No limit or integral interchange is required.

For example, losses $`(0,1,2,10)`$ and confidence $`\alpha=0.625`$ have $`a=1.5`$ and therefore

```math
\operatorname{VaR}_{0.625}=2,
\qquad
\operatorname{ES}_{0.625}=\frac{10+0.5(2)}{1.5}=\frac{22}{3}.
```

Taking `mean(loss[loss >= VaR])` would return $`6`$, a different value. Ties at VaR make this distinction particularly relevant. The treatment of atoms follows the general-distribution ES/CVaR definitions in [Rockafellar and Uryasev (2002)](https://doi.org/10.1016/S0378-4266(02)00271-6) and [Acerbi and Tasche (2001)](https://arxiv.org/abs/cond-mat/0104295).

The summary also reports the sample P&L mean, sample standard deviation, RMSE $`\sqrt{n^{-1}\sum_i\Pi_i^2}`$, linearly interpolated P&L quantiles, and the observed loss frequency. The P&L display quantiles use interpolation; loss VaR and ES use the empirical measure above. Standard deviation and the mean standard error are set to zero for a singleton as a bookkeeping convention; a single observation cannot establish statistical precision.

The reported mean standard error $`s/\sqrt n`$ assumes independent paths and finite variance. Antithetic paths, clustered shocks, or other dependence need a variance estimator respecting that dependence. VaR and ES are sample estimates without supplied confidence intervals. In particular, a very high confidence level with few paths estimates ES from one extreme observation and gives little information about the true tail.

## 6. Reproducible API example and checks

```python
import numpy as np
from svlab.hedging import simulate_hedge

# Draw simulated paths once, outside the hedging engine.
effective_variance = np.maximum(raw_variance_paths, 0.0)
results = []
for hedge_every in (1, 5, 21):
    for cost_rate in (0.0, 0.0005, 0.001):
        result = simulate_hedge(
            spot_paths,
            effective_variance,
            strike=100.0,
            maturity=1.0,
            rate=0.02,
            initial_premium=reference_premium,
            strategy="bs",
            hedge_vol=0.20,
            hedge_every=hedge_every,
            cost_rate=cost_rate,
        )
        results.append(result.summary(confidence=0.95))
```

The example assumes `spot_paths`, `raw_variance_paths`, and `reference_premium` have already been generated or computed. The experiment runner supplies these values and writes the comparison outputs.

Meaningful accounting tests independently verify the hand calculation above, all three fee events, financing of fee differences, payoff subtraction, the last partial interval, no terminal delta purchase, and deterministic zero-volatility replication. A future-suffix test changes only later path values and verifies that earlier hedge positions are unchanged. Tail-risk tests cover partial atoms, ties, negative loss values, scaling, and translation.

## 7. Interpretation and limitations

- Default project paths use the risk-neutral measure. Their P&L distribution diagnoses model and discretization behavior; it is not an empirical forecast of real-world portfolio losses. The accounting engine can consume other path laws, but that choice must be documented.
- Changing the hedge frequency on a fixed fine path grid isolates trading frequency conditional on that simulation. It does not eliminate the underlying Euler discretization bias. Simulating another fine grid is a separate convergence question.
- Shared paths improve comparability. Formal uncertainty for strategy differences should be based on the per-path paired differences, rather than treating the two strategy samples as independent.
- Fixed and instantaneous-volatility BS strategies are model approximations. Partial Heston delta removes spot sensitivity in a specified sense but does not hedge all stochastic variance exposure.
- Transaction costs reduce P&L for identical positions. More frequent hedging changes both positions and total fees, so neither RMSE nor a risk measure is guaranteed to improve monotonically with frequency.
- There is no parameter calibration to live market data, volatility-risk-premium estimation, trading signal, or execution model in this experiment. These are distinct research extensions.

The broader pricing and SDE derivations, source bibliography, and numerical study definitions are given in the accompanying project documentation.

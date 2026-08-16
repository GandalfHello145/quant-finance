# Research inference and data-snooping control

Point estimates from one historical path are not uncertainty statements. This module adds two
dependence-aware diagnostics to every enabled research run:

1. stationary-bootstrap percentile intervals for selected performance statistics; and
2. White's Reality Check for the declared family of candidate strategies relative to one
   benchmark.

The implementation is deliberately narrower than the literature. It does not label an
unstudentized statistic as Hansen's SPA test, does not estimate the probability of backtest
overfitting, and does not infer the number of undisclosed research trials.

## 1. Common evaluation sample

Let strategy $k$ first have a complete, executable target or out-of-sample forecast at
timestamp $a_k$. The comparison window begins at

```math
a^\star
=
\max_{1\leq k\leq K} a_k.
```

Every strategy return is restricted to the same timestamps from $a^\star$ through the last
shared observation. Wealth is rebased to the configured initial capital at $a^\star$.
Transaction costs in currency units are also recomputed on that rebased path. Full-lifecycle
metrics remain available as separate diagnostics, but they include different warm-up periods
and are not the primary comparison table.

For a one-period model strategy, a timestamp without an out-of-sample prediction is an explicit
cash target. It is not interpreted as an instruction to retain the preceding forecast's
position.

## 2. Stationary bootstrap

### Definition 2.1 — Index process

Let $X_1,\ldots,X_T$ be a scalar return series and choose an expected block length
$L\geq1$. Put $p=L^{-1}$. A stationary-bootstrap path is determined by indices
$J_1,\ldots,J_T$ satisfying

```math
J_1
\sim
\operatorname{Uniform}\{1,\ldots,T\},
```

and, for $t\geq2$,

```math
J_t
=
\begin{cases}
J_{t-1}+1 \pmod T,
&\text{with probability }1-p,\\
U_t,
&\text{with probability }p,
\end{cases}
```

where $U_t$ is uniform on $\{1,\ldots,T\}$ and independent of the preceding draws.
Consequently, a block length $B$ has distribution

```math
\Pr(B=b)
=
p(1-p)^{b-1},
\qquad
\mathbb E[B]
=
\frac1p
=
L.
```

Circular continuation prevents the end of the observed array from being a privileged block
boundary. The algorithm is implemented by
`qf_lab.inference.stationary_bootstrap_indices`.

### Definition 2.2 — Percentile interval

Let $\widehat\theta=s(X_1,\ldots,X_T)$ be a statistic and let
$\widehat\theta_1^\star,\ldots,\widehat\theta_B^\star$ be its values on $B$ stationary
bootstrap paths. For confidence level $1-\alpha$, the reported percentile interval is

```math
\left[
Q_{\alpha/2}
\left(\widehat\theta_1^\star,\ldots,\widehat\theta_B^\star\right),
Q_{1-\alpha/2}
\left(\widehat\theta_1^\star,\ldots,\widehat\theta_B^\star\right)
\right].
```

The pipeline applies this construction to annual return, annual volatility, Sharpe ratio, and
maximum drawdown. A degenerate bootstrap sample can have undefined Sharpe ratio; the artifact
therefore records `valid_bootstrap_samples` rather than silently replacing such values by zero.

### Assumption 2.3 — Scope of validity

The stationary bootstrap is justified for suitable stationary, weakly dependent processes and
regular statistics. A regime break, changing universe, revised dataset, or nonstationary trading
rule is not repaired by increasing the block length. The configured $L$ is a declared
sensitivity parameter, not an estimated law of nature.

Politis and Romano introduced the method and its random-length blocks in their original paper:
[The Stationary Bootstrap, JASA 89 (1994), 1303–1313](https://doi.org/10.1080/01621459.1994.10476870).
Künsch's moving-block paper gives related asymptotic conditions:
[The Jackknife and the Bootstrap for General Stationary Observations, Annals of Statistics 17
(1989), 1217–1241](https://doi.org/10.1214/aos/1176347265).

## 3. White's Reality Check

Let $R_{k,t}$ be candidate $k$'s common-window net return and let $R_{0,t}$ be the
benchmark return. Define the paired performance differential

```math
d_{k,t}
=
R_{k,t}-R_{0,t},
\qquad
\bar d_k
=
\frac1T\sum_{t=1}^T d_{k,t}.
```

### Hypothesis 3.1 — Declared strategy family

The Reality Check tests

```math
H_0:
\max_{1\leq k\leq K}\mathbb E[d_{k,t}]
\leq
0
```

against the alternative that at least one supplied candidate has a positive expected
differential. The observed statistic is

```math
V_T
=
\max_{1\leq k\leq K}
\sqrt T\,\bar d_k.
```

For each bootstrap draw, the complete vector
$(d_{1,t},\ldots,d_{K,t})$ is resampled with one shared index path. This preserves the
observed cross-strategy dependence. The bootstrap statistic is recentered under the joint null:

```math
V_{T,b}^\star
=
\max_{1\leq k\leq K}
\sqrt T
\left(
\bar d_{k,b}^\star-
\bar d_k
\right).
```

With $B$ draws, the finite-simulation p-value is

```math
\widehat p
=
\frac{
1+
\displaystyle\sum_{b=1}^{B}
\mathbf 1\left\{V_{T,b}^\star\geq V_T\right\}
}{B+1}.
```

The plus-one convention prevents an estimated p-value of exactly zero. The result is a
family-level test; the single p-value must not be presented as a separate test for every
candidate.

The primary source is [Halbert White, “A Reality Check for Data Snooping,” Econometrica 68
(2000), 1097–1126](https://doi.org/10.1111/1468-0262.00152). White's statistic is implemented in
`qf_lab.inference.white_reality_check`.

### Limitation 3.2 — Undisclosed trials

The candidate family contains only strategies generated in the current run. It cannot correct
for discarded universes, earlier feature searches, manual chart inspection, changed date
ranges, failed experiments, or results produced outside the run ledger. A small p-value is not
evidence that those research degrees of freedom did not exist.

## 4. Methods intentionally not claimed

- **Hansen SPA.** The SPA test studentizes performance differentials and uses a
  sample-dependent null recentering. The project does not currently implement it. The primary
  source is [Hansen (2005)](https://doi.org/10.1198/073500105000000063).
- **Deflated Sharpe ratio.** DSR addresses selection bias and non-normality under a different
  sampling approximation; it does not itself restore serial independence. The primary source
  is [Bailey and López de Prado (2014)](https://doi.org/10.3905/jpm.2014.40.5.094).
- **Probability of backtest overfitting.** PBO requires a matrix of strategy trials and
  combinatorially symmetric cross-validation. It is not a p-value. See
  [Bailey, Borwein, López de Prado, and Zhu (2017)](https://doi.org/10.21314/JCF.2016.322) and
  the [authors' prepublication record](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2326253).
- **Naive square-root Sharpe scaling under dependence.** Andrew Lo derives why serial
  correlation changes time aggregation in [The Statistics of Sharpe Ratios (2002)](https://doi.org/10.2469/faj.v58.n4.2453).

## 5. Configuration and artifacts

```yaml
inference:
  enabled: true
  bootstrap_samples: 5000
  confidence_level: 0.95
  expected_block_length: 20
  benchmark: buy_and_hold
```

The run writes:

- `strategy_returns_common.csv` — synchronized net returns used by inference;
- `comparison_window.json` — inception dates and common-window definition;
- `backtest_common_metrics.json` — rebased common-window point estimates;
- `performance_inference.csv` — bootstrap estimates, standard errors, and percentile bounds;
- `strategy_return_differentials.csv` — candidate-minus-benchmark mean differentials; and
- `reality_check.json` — null, family, statistic, p-value, and scope warning.

All files except `artifact_index.json` receive SHA-256 digests in the artifact index. A new run
is staged first and then published with one rename. A valid existing directory for the same
content-derived run ID is retained immutably only when its substantive payload hashes match;
an invalid collision or divergent rerun is rejected rather than overwritten.

## 6. arXiv and current research context

The canonical algorithms above predate arXiv or were published through journals and working
paper archives. For a primary arXiv study of backtest-overfitting control in model selection,
see Koshiyama and Firoozye,
[“Avoiding Backtesting Overfitting by Covariance-Penalties” (arXiv:1905.05023)](https://arxiv.org/abs/1905.05023).
It is related research context, not the source of this repository's stationary-bootstrap or
Reality Check implementation.

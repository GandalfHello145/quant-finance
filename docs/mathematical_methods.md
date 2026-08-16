# Mathematical methods

This document fixes the mathematical conventions used by the implementation. A numerical
result is not well-defined until its units, sampling frequency, information set, sign
convention, and estimator are specified.

## Notation and standing conventions

- Returns and rates are decimal quantities: `0.01` means one percent.
- Vectors are column vectors, $x^\top$ denotes transpose, and $\mathbf{1}$ is a vector of ones.
- $A>0$ is the number of observations per year; the default for daily data is $A=252$.
- A statistic indexed by $t$ may use only the information explicitly stated to be available by
  time $t$. This timing convention is essential in forecasts and backtests.
- `NaN` denotes an undefined numerical quantity; it is not interpreted as zero or infinity.

## 1. Price and return processes

Let $P_{t,i}>0$ be the adjusted price of asset $i$ at time $t$.

### Definition 1.1 — Simple return

The one-period simple return is

```math
R_{t,i}
=
\frac{P_{t,i}}{P_{t-1,i}}-1.
```

The associated wealth recursion is

```math
W_t
=
W_{t-1}(1+R_t)
=
W_0\prod_{s=1}^t(1+R_s).
```

### Definition 1.2 — Logarithmic return

The one-period log return is

```math
r_{t,i}
=
\log P_{t,i}-\log P_{t-1,i}
=
\log(1+R_{t,i}).
```

Therefore,

```math
R_{t,i}
=
\exp(r_{t,i})-1.
```

For an integer horizon $h\geq 1$, the return from $t$ to $t+h$ is

```math
R_{t\to t+h,i}
=
\prod_{j=1}^{h}(1+R_{t+j,i})-1,
\qquad
r_{t\to t+h,i}
=
\sum_{j=1}^{h}r_{t+j,i}.
```

Thus log returns are additive across time, whereas simple returns compound. The implementation
never obtains a simple multi-period return by summing simple returns.

## 2. Descriptive statistics

For finite observations $x_1,\ldots,x_n$ with $n\geq 2$, define

```math
\bar x
=
\frac{1}{n}\sum_{t=1}^n x_t,
\qquad
s^2
=
\frac{1}{n-1}\sum_{t=1}^n(x_t-\bar x)^2.
```

With $A$ periods per year, the annualised arithmetic mean and volatility estimators are

```math
\widehat\mu_{\mathrm{ann}}
=
A\bar x,
\qquad
\widehat\sigma_{\mathrm{ann}}
=
\sqrt{A}\,s.
```

The square-root-of-time rule presumes a fixed observation frequency and serially uncorrelated,
homoskedastic increments for volatility scaling. It does not regularise irregular timestamps.

The implementation also reports the bias-corrected Fisher–Pearson sample skewness and the
bias-corrected Fisher excess kurtosis. Excess kurtosis is normalised so that a Gaussian
population has value zero. At least three observations are required for skewness and at least
four for excess kurtosis; otherwise the statistic is `NaN`.

## 3. Covariance estimation

Let $x_t\in\mathbb{R}^d$ be a return vector and

```math
\bar x
=
\frac1n\sum_{t=1}^n x_t.
```

### Definition 3.1 — Sample covariance

```math
S
=
\frac{1}{n-1}
\sum_{t=1}^{n}
(x_t-\bar x)(x_t-\bar x)^\top.
```

The estimator is symmetric and positive semidefinite. It may be singular when $n\leq d$
or when assets are linearly dependent.

### Definition 3.2 — Shrinkage covariance

For a structured target $F$ and $0\leq\delta\leq 1$,

```math
\widehat\Sigma_\delta
=
(1-\delta)S+\delta F.
```

The implementation exposes scikit-learn's Ledoit–Wolf and Oracle Approximating Shrinkage
estimators. These methods trade some bias for reduced estimation variance and numerical
stability.

### Definition 3.3 — EWMA covariance

Given $0<\lambda<1$, innovations $u_t=x_t-\mu_t$, and an initial covariance $\Sigma_0$,

```math
\Sigma_t
=
\lambda\Sigma_{t-1}
+
(1-\lambda)u_tu_t^\top.
```

Here $\Sigma_t$ is the filtered covariance after observing $u_t$; it can be used as a
one-step-ahead forecast under the EWMA model. When `demean=true`, the implementation centres
the supplied estimation window by its sample mean, so the estimator must be fitted inside each
training window in predictive work.

When positive-semidefinite repair is requested and an eigenvalue lies below the configured
floor $\varepsilon\geq 0$ beyond numerical tolerance, the implementation replaces

```math
\Sigma
=
Q\operatorname{diag}(\lambda_1,\ldots,\lambda_d)Q^\top
```

by

```math
\Sigma_\varepsilon
=
Q\operatorname{diag}
\left(
\max(\lambda_1,\varepsilon),\ldots,\max(\lambda_d,\varepsilon)
\right)
Q^\top.
```

The matrix is symmetrised before this eigendecomposition. Eigenvalues already within the
floating-point tolerance of the floor are accepted without mutation.

## 4. Factor models

For asset excess returns $Y_t\in\mathbb{R}^m$ and factor returns
$F_t\in\mathbb{R}^k$, the time-series factor model is

```math
Y_t
=
\alpha+B^\top F_t+\varepsilon_t,
```

where $\alpha\in\mathbb{R}^m$, $B\in\mathbb{R}^{k\times m}$, and
$\varepsilon_t\in\mathbb{R}^m$. Let $X\in\mathbb{R}^{n\times(k+1)}$ be the design matrix
whose first column is one and whose remaining columns are factor returns, and let
$Y\in\mathbb{R}^{n\times m}$ stack the responses. The ordinary least-squares coefficient
matrix satisfies

```math
\widehat C
\in
\underset{C\in\mathbb{R}^{(k+1)\times m}}{\arg\min}
\;\lVert Y-XC\rVert_F^2.
```

It is computed by QR/SVD-backed least squares, not by explicitly forming
$(X^\top X)^{-1}$. If $X$ has full column rank,

```math
\widehat C
=
(X^\top X)^{-1}X^\top Y.
```

CAPM is the one-factor case:

```math
R_{t,i}-R_{t,f}
=
\alpha_i
+
\beta_i(R_{t,m}-R_{t,f})
+
\varepsilon_{t,i}.
```

For a scalar response $y$, fitted values and residuals are

```math
\widehat y
=
X\widehat\beta,
\qquad
\widehat\varepsilon
=
y-\widehat y.
```

The coefficient of determination is

```math
R^2
=
1-
\frac{\sum_t(y_t-\widehat y_t)^2}
{\sum_t(y_t-\bar y)^2}.
```

This definition is undefined when the response is constant. Classical and Newey–West HAC
coefficient-covariance estimates are available; the HAC estimator uses a Bartlett kernel and
must be interpreted with its configured lag length.

## 5. Volatility models

### Definition 5.1 — EWMA variance

For mean-adjusted return $\varepsilon_t=R_t-\mu$,

```math
\sigma_t^2
=
\lambda\sigma_{t-1}^2
+
(1-\lambda)\varepsilon_{t-1}^2,
\qquad
0<\lambda<1.
```

For $t\geq 1$, $\sigma_t^2$ is measurable before observing $R_t$. The first value is either
supplied explicitly or initialised with the variance of the supplied sample. In out-of-sample
work, that sample must therefore contain training data only.

### Definition 5.2 — Gaussian GARCH(1,1)

```math
\varepsilon_t
=
\sigma_t z_t,
\qquad
z_t\overset{\mathrm{IID}}{\sim}\mathcal{N}(0,1),
```

```math
\sigma_t^2
=
\omega+\alpha\varepsilon_{t-1}^2+\beta\sigma_{t-1}^2,
```

with

```math
\omega>0,
\qquad
\alpha\geq 0,
\qquad
\beta\geq 0,
\qquad
\alpha+\beta<1.
```

Under the stated innovation assumptions, the last inequality gives a finite unconditional
second moment. It is

```math
\operatorname{Var}(\varepsilon_t)
=
\frac{\omega}{1-\alpha-\beta}.
```

Conditional on the mean and initial variance, the Gaussian negative log-likelihood is

```math
\mathcal{L}(\omega,\alpha,\beta)
=
\frac12
\sum_{t=1}^n
\left(
\log(2\pi)
+
\log\sigma_t^2
+
\frac{\varepsilon_t^2}{\sigma_t^2}
\right).
```

The implementation minimises this expression subject to the positivity and stationarity
constraints. The fitted mean defaults to the training-sample mean, and the initial conditional
variance defaults to the training-sample variance.

## 6. Loss, value at risk, and expected shortfall

The package uses the positive-loss convention. For a portfolio value $V>0$, return vector
$R_t$, and weights $w$,

```math
L_t
=
-Vw^\top R_t.
```

The normalised return-loss convention is the special case $V=1$.

### Definition 6.1 — Value at risk

For confidence $q\in(0,1)$ and cumulative distribution function $F_L$,

```math
\operatorname{VaR}_q(L)
=
\inf\{\ell\in\mathbb{R}:F_L(\ell)\geq q\}.
```

VaR is not floored at zero. A negative VaR means that even the selected upper loss quantile
is a profit under the model.

### Definition 6.2 — Expected shortfall

```math
\operatorname{ES}_q(L)
=
\frac{1}{1-q}
\int_q^1
\operatorname{VaR}_u(L)\,du.
```

This quantile-integral definition handles atoms in empirical distributions. An implementation
that simply averages all observations satisfying $L\geq\operatorname{VaR}_q(L)$ can give too much
weight to observations tied at the boundary.

For ordered empirical losses $L_{(1)}\leq\cdots\leq L_{(n)}$, let

```math
k=\lceil nq\rceil,
\qquad
\tau=n(1-q),
\qquad
m=\lfloor\tau\rfloor,
\qquad
f=\tau-m.
```

The historical estimators implemented by the package are

```math
\widehat{\operatorname{VaR}}_q=L_{(k)}
```

and

```math
\widehat{\operatorname{ES}}_q
=
\frac{
\displaystyle\sum_{j=n-m+1}^{n}L_{(j)}+fL_{(n-m)}
}{\tau},
```

where the sum is zero when $m=0$. The fractional boundary mass $f$ makes the estimator equal
to the integral of the empirical generalized-inverse quantile.

### Proposition 6.3 — Gaussian formulas

Suppose

```math
L\sim\mathcal{N}(\mu_L,\sigma_L^2),
\qquad
\sigma_L\geq 0.
```

Let $z_q=\Phi^{-1}(q)$, where $\Phi$ and $\phi$ are the standard-normal distribution and
density functions. Then

```math
\operatorname{VaR}_q(L)
=
\mu_L+\sigma_Lz_q,
```

and

```math
\operatorname{ES}_q(L)
=
\mu_L
+
\sigma_L\frac{\phi(z_q)}{1-q}.
```

For a linear portfolio with return mean $\mu$ and covariance $\Sigma$,

```math
\mu_L
=
-Vw^\top\mu,
\qquad
\sigma_L
=
V\sqrt{w^\top\Sigma w}.
```

### Cornish–Fisher adjustment

For bias-corrected standardized skewness $\gamma_1$, excess kurtosis $\gamma_2$, and Gaussian
quantile $z_q$,

```math
z_q^{\mathrm{CF}}
=
z_q
+
\frac{\gamma_1}{6}(z_q^2-1)
+
\frac{\gamma_2}{24}(z_q^3-3z_q)
-
\frac{\gamma_1^2}{36}(2z_q^3-5z_q).
```

The adjusted value at risk is

```math
\operatorname{VaR}^{\mathrm{CF}}_q
=
\mu_L+\sigma_Lz_q^{\mathrm{CF}}.
```

The package integrates the same approximate quantile function for expected shortfall. With

```math
M_q
=
1+\frac{\gamma_1}{6}z_q
+\frac{\gamma_2}{24}(z_q^2-1)
-\frac{\gamma_1^2}{36}(2z_q^2-1),
```

it reports

```math
\operatorname{ES}^{\mathrm{CF}}_q
=
\mu_L+\sigma_L\frac{\phi(z_q)}{1-q}M_q.
```

Cornish–Fisher is a truncated asymptotic approximation; it need not be monotone in $q$ and is
not a guarantee of accurate far-tail behaviour.

### Multi-period Monte Carlo convention

For a configured horizon $h$, the pipeline assumes IID linear-return increments and sets

```math
\mu_h=h\mu,
\qquad
\Sigma_h=h\Sigma.
```

The public Monte Carlo API can simulate multivariate Gaussian or covariance-normalised
Student-$t$ innovations. The configured end-to-end research pipeline currently calls that API
with its Gaussian default; Student-$t$ is available only through a direct API call until a
distribution field is added to the research configuration. Both variants apply the empirical
estimators above to $L=-Vw^\top R$. This is square-root-of-time scaling for linear portfolio
profit and loss, not exact compounding of simple returns or a fitted path-dependent market
model. Every pipeline artifact row records its horizon explicitly.

## 7. VaR backtests

Let

```math
I_t
=
\mathbf{1}_{\{L_t>\operatorname{VaR}_{q,t}\}}.
```

The strict inequality matches the implementation: a loss exactly equal to VaR is not an
exception. For $n$ forecasts and $x=\sum_{t=1}^n I_t$ exceptions, the null exception
probability is $p=1-q$ and the maximum-likelihood estimate is $\widehat p=x/n$.

Define the Bernoulli log-likelihood

```math
\ell(x,n;\pi)
=
x\log\pi+(n-x)\log(1-\pi),
```

using the continuous-limit convention $0\log 0=0$. The Kupiec likelihood-ratio statistic is

```math
\operatorname{LR}_{\mathrm{uc}}
=
-2\left[
\ell(x,n;p)-\ell(x,n;\widehat p)
\right].
```

Under the asymptotic null of correct unconditional coverage,
$\operatorname{LR}_{\mathrm{uc}}$ has a $\chi_1^2$ limiting distribution.

For transition counts $n_{ij}$ from state $i$ to state $j$, define

```math
\widehat\pi_0
=
\frac{n_{01}}{n_{00}+n_{01}},
\qquad
\widehat\pi_1
=
\frac{n_{11}}{n_{10}+n_{11}},
\qquad
\widehat\pi
=
\frac{n_{01}+n_{11}}{n_{00}+n_{01}+n_{10}+n_{11}}.
```

If a conditioning state has no outgoing transitions, its corresponding ratio is set to zero;
its likelihood contribution is also zero.

The Christoffersen independence statistic compares the IID Bernoulli likelihood with a
first-order Markov likelihood:

```math
\operatorname{LR}_{\mathrm{ind}}
=
-2\Bigl[
\ell(n_{01}+n_{11},N;\widehat\pi)
-\ell(n_{01},n_{00}+n_{01};\widehat\pi_0)
-\ell(n_{11},n_{10}+n_{11};\widehat\pi_1)
\Bigr],
```

where $N=n_{00}+n_{01}+n_{10}+n_{11}$. A transition row with no observations contributes
zero to the log-likelihood. Conditional coverage combines unconditional coverage and
independence:

```math
\operatorname{LR}_{\mathrm{cc}}
=
\operatorname{LR}_{\mathrm{uc}}
+
\operatorname{LR}_{\mathrm{ind}}.
```

Asymptotically, $\operatorname{LR}_{\mathrm{ind}}\sim\chi_1^2$ and
$\operatorname{LR}_{\mathrm{cc}}\sim\chi_2^2$ under their respective null hypotheses. These
approximations can be poor when the number of tail exceptions is small.

## 8. Portfolio optimisation

Assume expected return vector $\mu\in\mathbb{R}^d$, covariance matrix
$\Sigma\in\mathbb{R}^{d\times d}$, and fully invested
weights

```math
\mathbf{1}^\top w=1.
```

### Definition 8.1 — Global minimum-variance portfolio

```math
\underset{w}{\min}\;w^\top\Sigma w
\qquad\text{subject to}\qquad
\mathbf{1}^\top w=1.
```

If $\Sigma$ is positive definite and no inequality constraints are present, the unique
solution is

```math
w_{\mathrm{GMV}}
=
\frac{\Sigma^{-1}\mathbf{1}}
{\mathbf{1}^\top\Sigma^{-1}\mathbf{1}}.
```

The code solves $\Sigma x=\mathbf{1}$ and normalises $x$; it does not explicitly form
$\Sigma^{-1}$. If the direct solve fails, it attempts a pseudoinverse. Degenerate singular
cases can still be rejected when the normalising denominator is zero or non-finite, and a
pseudoinverse solution need not be unique.

### Definition 8.2 — Mean–variance utility

For risk-aversion coefficient $\gamma>0$,

```math
\underset{w}{\min}
\left[
\frac{\gamma}{2}w^\top\Sigma w-\mu^\top w
\right]
```

subject to the configured budget and bounds.

### Definition 8.3 — Sharpe ratio objective

For a risk-free return $r_f$ expressed at the same horizon as $\mu$,

```math
\operatorname{SR}(w)
=
\frac{w^\top\mu-r_f}
{\sqrt{w^\top\Sigma w}}.
```

Maximum-Sharpe optimisation is non-linear and is performed numerically with explicit
feasibility checks.

### Definition 8.4 — Efficient frontier

For a feasible target return $\mu_\star$, a frontier point solves

```math
\underset{w}{\min}\;w^\top\Sigma w
\qquad\text{subject to}\qquad
\mathbf{1}^\top w=1,
\quad
\mu^\top w=\mu_\star,
```

together with the configured bounds. The reported frontier is a numerical collection of these
solutions, not an interpolation between unconstrained closed-form portfolios.

### Definition 8.5 — Risk parity

Portfolio volatility is

```math
\sigma_p
=
\sqrt{w^\top\Sigma w}.
```

Marginal and component risk contributions are

```math
\operatorname{MRC}_i
=
\frac{(\Sigma w)_i}{\sigma_p},
\qquad
\operatorname{RC}_i
=
w_i\operatorname{MRC}_i.
```

By Euler homogeneity,

```math
\sum_{i=1}^d\operatorname{RC}_i
=
\sigma_p.
```

For strictly positive risk budgets $b_i$ with $\sum_i b_i=1$ and a nondegenerate portfolio
$\sigma_p>0$, risk-budgeting weights seek

```math
\frac{\operatorname{RC}_i}{\sigma_p}
=
b_i
```

for every $i$. Equal-risk contribution is the special case $b_i=1/d$.

The implementation solves the convex auxiliary problem

```math
\underset{x_i>0}{\min}
\left[
\frac{1}{2}x^\top\Sigma x-\sum_{i=1}^d b_i\log x_i
\right]
```

and returns $w=x/(\mathbf{1}^\top x)$. At a nondegenerate interior optimum, its first-order
condition $x_i(\Sigma x)_i=b_i$ yields the requested risk-contribution proportions after
normalisation. For a singular positive-semidefinite covariance matrix, the optimiser may
instead return a zero-volatility portfolio; risk shares are then undefined and the result must
be treated as a degeneracy rather than as verified risk parity.

The research pipeline applies `portfolio.max_weight` after this unconstrained risk-budgeting
solve. If that cap changes any weight, the result is explicitly labeled
`risk_parity_capped_heuristic`, not exact bounded risk parity. Its artifact records the target
and achieved risk shares and the maximum absolute budget residual. A true constrained
risk-budgeting solver is not claimed.

## 9. Performance and drawdown

For periodic portfolio returns $R_t>-1$ and initial wealth $W_0>0$,

```math
W_t
=
W_0\prod_{s=1}^t(1+R_s).
```

The geometrically annualised return over $n$ observations is

```math
\widehat R_{\mathrm{ann}}
=
\left(\frac{W_n}{W_0}\right)^{A/n}-1.
```

This differs from the annualised arithmetic mean in Section 2.

The drawdown process is

```math
D_t
=
\frac{W_t}{\max_{0\leq s\leq t}W_s}-1.
```

Maximum drawdown is

```math
\operatorname{MDD}
=
\min_{1\leq t\leq n}D_t\leq 0.
```

For annualisation factor $A$ and periodic risk-free return $R_{t,f}$, the estimated
Sharpe ratio is

```math
\widehat{\operatorname{SR}}
=
\sqrt{A}
\frac{\overline{R-R_f}}
{s(R-R_f)}.
```

When the backtest API receives a constant annual risk-free return $R_f^{\mathrm{ann}}>-1$, it
uses the geometrically equivalent periodic value
$R_f=(1+R_f^{\mathrm{ann}})^{1/A}-1$.

Let $X_t=R_t-\tau_t$ and $X_t^-=\min(X_t,0)$ for a periodic target $\tau_t$. The Sortino
ratio uses the order-two lower partial moment:

```math
\widehat{\operatorname{Sortino}}
=
\sqrt{A}
\frac{\bar X}
{\sqrt{n^{-1}\sum_{t=1}^n(X_t^-)^2}}.
```

The denominator includes all periods, not only downside periods. Undefined ratios, including
zero-denominator cases, are reported as `NaN`, not infinity.

## 10. Backtest accounting

Let $w_t^-$ be the drifted weights immediately before the start-of-period trade, and let
$w_t^+$ be the weights executed at that trade. A decision recorded at time $t$ first affects
time $t+\ell$, where the mandatory signal lag satisfies $\ell\geq 1$.

Define the trade vector and the one-way absolute turnover by

```math
\Delta w_t=w_t^+-w_t^-,
\qquad
\operatorname{TO}_t=\sum_i\lvert\Delta w_{t,i}\rvert.
```

This is full one-way turnover; some literature reports one half of this quantity. After
converting basis-point inputs to decimal rates, let $c$ be commission, $s$ be slippage, and
$\kappa$ be the convex impact coefficient. The total cost fraction is

```math
C_t
=
(c+s)\operatorname{TO}_t
+\kappa\sum_i\lvert\Delta w_{t,i}\rvert^{3/2}.
```

The trade occurs first, and the executed portfolio then earns the row-$t$ asset return vector
$R_t$. Consequently,

```math
G_t=(w_t^+)^\top R_t,
\qquad
1+R_t^{\mathrm{net}}=(1-C_t)(1+G_t).
```

Provided $1+G_t>0$, the weights carried into the next row are

```math
w_{t+1,i}^-
=
\frac{w_{t,i}^+(1+R_{t,i})}{1+(w_t^+)^\top R_t}.
```

This indexing is deliberate: $R_t$ transforms $w_t^+$ into $w_{t+1}^-$, not into $w_t^-$. A
portfolio-level cost is deducted from equity before the period return and does not change the
relative end-of-period asset weights. Therefore the interaction term $-C_tG_t$ in net return
is intentional. If $E_t^-$ is pre-cost equity, the result object's cost table records the
currency amount $K_t=E_t^-C_t$; its `total_cost` summary is $\sum_tK_t$, not a decimal return.

## 11. Predictive modelling

For forecast horizon $h\geq 1$, the log-return regression target is

```math
y_t^{(h)}
=
\log\left(\frac{P_{t+h}}{P_t}\right).
```

The corresponding direction target is

```math
c_t^{(h)}
=
\mathbf{1}_{\{y_t^{(h)}>0\}}.
```

Every rolling feature stamped at decision timestamp $t$ uses observations only through
$t-1$. Validation folds are chronological and non-overlapping; observations whose forward
labels can cross a test boundary are purged. Learned preprocessing is fitted separately inside
each training fold.

For observations $y_t$ and forecasts $\widehat y_t$, the principal scale metrics are

```math
\operatorname{MAE}
=
\frac{1}{n}\sum_{t=1}^n\lvert y_t-\widehat y_t\rvert
```

and

```math
\operatorname{RMSE}
=
\sqrt{\frac{1}{n}\sum_{t=1}^n(y_t-\widehat y_t)^2}.
```

Directional accuracy follows the implementation's negative-versus-nonnegative convention:

```math
\operatorname{DA}
=
\frac{1}{n}
\sum_{t=1}^n
\mathbf{1}_{\{(y_t<0)\,\Longleftrightarrow\,(\widehat y_t<0)\}}.
```

For binary labels $c_t\in\{0,1\}$ and predicted probabilities $\widehat p_t\in(0,1)$, the
probability scores include

```math
\operatorname{Brier}
=
\frac{1}{n}\sum_{t=1}^n(\widehat p_t-c_t)^2
```

and

```math
\operatorname{LogLoss}
=
-\frac{1}{n}\sum_{t=1}^n
\left[
c_t\log\widehat p_t+(1-c_t)\log(1-\widehat p_t)
\right].
```

Probabilities are clipped away from zero and one for numerical stability, and class labels use
the threshold $\widehat p_t\geq 1/2$.

These statistical metrics are reported separately from strategy return, turnover, cost, and
drawdown.

## 12. Monte Carlo option benchmark

The C++ component uses risk-neutral geometric Brownian motion. With continuously compounded
risk-free rate $r$, continuous dividend yield $q_d$, volatility $\sigma$, and maturity $T$,

```math
S_T
=
S_0
\exp
\left[
\left(r-q_d-\frac{\sigma^2}{2}\right)T
+
\sigma\sqrt{T}\,Z
\right],
\qquad
Z\sim\mathcal{N}(0,1).
```

For a European call with strike $K$, the discounted Monte Carlo estimator is

```math
\widehat C_n
=
e^{-rT}
\frac1n
\sum_{j=1}^n
\max(S_T^{(j)}-K,0).
```

The analytic Black–Scholes benchmark is

```math
C
=
S_0e^{-q_dT}\Phi(d_1)
-
Ke^{-rT}\Phi(d_2),
```

where

```math
d_1
=
\frac{\log(S_0/K)+(r-q_d+\sigma^2/2)T}
{\sigma\sqrt{T}},
\qquad
d_2
=
d_1-\sigma\sqrt{T}.
```

Without variance reduction, let $Y_j=e^{-rT}\max(S_T^{(j)}-K,0)$ and let $s_Y^2$ be its sample
variance. The estimated Monte Carlo standard error is

```math
\widehat{\operatorname{SE}}(\widehat C_n)
=
\frac{s_Y}{\sqrt{n}}.
```

When antithetic sampling is enabled, one pair average formed from $Z_j$ and $-Z_j$ is treated
as one independent observation. The standard error is therefore computed from the sample
variance of the pair averages divided by the number of independent pairs, not by incorrectly
treating both legs as IID observations.

# Mathematical methods

This document fixes the conventions used by the implementation. A numerical result is not
well-defined until its units, time convention, sign convention, and estimator are specified.

## 1. Price and return processes

Let \(P_{t,i}>0\) be the adjusted price of asset \(i\) at time \(t\).

### Definition 1.1 — Simple return

The one-period simple return is

$$
R_{t,i}
=
\frac{P_{t,i}}{P_{t-1,i}}-1.
$$

The associated wealth recursion is

$$
W_t
=
W_{t-1}(1+R_t)
=
W_0\prod_{s=1}^t(1+R_s).
$$

### Definition 1.2 — Logarithmic return

The one-period log return is

$$
r_{t,i}
=
\log P_{t,i}-\log P_{t-1,i}
=
\log(1+R_{t,i}).
$$

Therefore,

$$
R_{t,i}
=
\exp(r_{t,i})-1.
$$

For \(h\) periods,

$$
R_{t:t+h,i}
=
\prod_{j=1}^{h}(1+R_{t+j,i})-1,
\qquad
r_{t:t+h,i}
=
\sum_{j=1}^{h}r_{t+j,i}.
$$

The implementation never obtains a simple multi-period return by summing simple returns.

## 2. Descriptive statistics

For observations \(x_1,\ldots,x_n\), \(n\geq2\), define

$$
\bar x
=
\frac{1}{n}\sum_{t=1}^n x_t,
\qquad
s^2
=
\frac{1}{n-1}\sum_{t=1}^n(x_t-\bar x)^2.
$$

With \(A\) periods per year, annualised arithmetic mean and volatility are

$$
\widehat\mu_{\mathrm{ann}}
=
A\bar x,
\qquad
\widehat\sigma_{\mathrm{ann}}
=
\sqrt{A}\,s.
$$

These formulas assume a fixed observation frequency. They do not convert an irregular
timestamp series into a regular one.

The standardized sample skewness and excess kurtosis are reported alongside a Jarque–Bera
normality diagnostic. For sample skewness \(S\) and excess kurtosis \(K\),

$$
\operatorname{JB}
=
\frac{n}{6}
\left(
S^2+\frac{K^2}{4}
\right).
$$

Under the asymptotic normal null, \(\operatorname{JB}\) is compared with a chi-square
distribution with two degrees of freedom.

## 3. Covariance estimation

Let \(x_t\in\mathbb R^d\) be a return vector and

$$
\bar x
=
\frac1n\sum_{t=1}^n x_t.
$$

### Definition 3.1 — Sample covariance

$$
S
=
\frac{1}{n-1}
\sum_{t=1}^{n}
(x_t-\bar x)(x_t-\bar x)^{\mathsf T}.
$$

The estimator is symmetric and positive semidefinite. It may be singular when \(n\leq d\)
or when assets are linearly dependent.

### Definition 3.2 — Shrinkage covariance

For a structured target \(F\) and \(0\leq\delta\leq1\),

$$
\widehat\Sigma_\delta
=
(1-\delta)S+\delta F.
$$

The implementation exposes scikit-learn's Ledoit–Wolf and Oracle Approximating Shrinkage
estimators. These methods trade some bias for reduced estimation variance and numerical
stability.

### Definition 3.3 — EWMA covariance

Given \(0<\lambda<1\), innovations \(u_t=x_t-\mu_t\), and an initial covariance
\(\Sigma_0\),

$$
\Sigma_t
=
\lambda\Sigma_{t-1}
+
(1-\lambda)u_{t-1}u_{t-1}^{\mathsf T}.
$$

The one-step forecast labelled \(t\) uses information only through \(t-1\).

When a numerical covariance has a small negative eigenvalue from roundoff, a documented
positive-semidefinite repair replaces

$$
\Sigma
=
Q\operatorname{diag}(\lambda_1,\ldots,\lambda_d)Q^{\mathsf T}
$$

by

$$
\Sigma_\varepsilon
=
Q\operatorname{diag}
\left(
\max(\lambda_1,\varepsilon),\ldots,\max(\lambda_d,\varepsilon)
\right)
Q^{\mathsf T}.
$$

## 4. Factor models

For asset excess returns \(Y_t\in\mathbb R^m\) and factor returns
\(F_t\in\mathbb R^k\), the time-series factor model is

$$
Y_t
=
\alpha+B^{\mathsf T}F_t+\varepsilon_t.
$$

Let \(X\) be the design matrix whose first column is one and whose remaining columns are
factor returns. The ordinary least-squares coefficient matrix minimizes

$$
\widehat C
\in
\operatorname*{arg\,min}_{C}
\lVert Y-XC\rVert_F^2.
$$

It is computed by QR/SVD-backed least squares, not by explicitly forming
\((X^{\mathsf T}X)^{-1}\). In full rank,

$$
\widehat C
=
(X^{\mathsf T}X)^{-1}X^{\mathsf T}Y.
$$

CAPM is the one-factor case:

$$
R_{i,t}-R_{f,t}
=
\alpha_i
+
\beta_i(R_{m,t}-R_{f,t})
+
\varepsilon_{i,t}.
$$

For a response \(y\), fitted values and residuals are

$$
\widehat y
=
X\widehat\beta,
\qquad
\widehat\varepsilon
=
y-\widehat y.
$$

The coefficient of determination is

$$
R^2
=
1-
\frac{\sum_t(y_t-\widehat y_t)^2}
{\sum_t(y_t-\bar y)^2}.
$$

## 5. Volatility models

### Definition 5.1 — EWMA variance

For mean-adjusted return \(\varepsilon_t\),

$$
\sigma_t^2
=
\lambda\sigma_{t-1}^2
+
(1-\lambda)\varepsilon_{t-1}^2,
\qquad
0<\lambda<1.
$$

### Definition 5.2 — Gaussian GARCH(1,1)

$$
\varepsilon_t
=
\sigma_t z_t,
\qquad
z_t\sim N(0,1),
$$

$$
\sigma_t^2
=
\omega+\alpha\varepsilon_{t-1}^2+\beta\sigma_{t-1}^2,
$$

with

$$
\omega>0,
\qquad
\alpha\geq0,
\qquad
\beta\geq0,
\qquad
\alpha+\beta<1.
$$

The last inequality gives covariance stationarity. The unconditional variance is

$$
\operatorname{Var}(\varepsilon_t)
=
\frac{\omega}{1-\alpha-\beta}.
$$

Ignoring the additive constant in the Gaussian log-likelihood, the negative log-likelihood
is

$$
\mathcal L(\omega,\alpha,\beta)
=
\frac12
\sum_{t=1}^n
\left(
\log\sigma_t^2
+
\frac{\varepsilon_t^2}{\sigma_t^2}
\right).
$$

The implementation minimizes this expression subject to the stationarity constraints.

## 6. Loss, value at risk, and expected shortfall

The package uses the positive-loss convention. Given return vector \(R_t\) and weights \(w\),

$$
L_t
=
-w^{\mathsf T}R_t.
$$

### Definition 6.1 — Value at risk

For confidence \(q\in(0,1)\),

$$
\operatorname{VaR}_q(L)
=
\inf\{\ell\in\mathbb R:F_L(\ell)\geq q\}.
$$

VaR is not floored at zero. A negative VaR means that even the selected upper loss quantile
is a profit under the model.

### Definition 6.2 — Expected shortfall

$$
\operatorname{ES}_q(L)
=
\frac{1}{1-q}
\int_q^1
\operatorname{VaR}_u(L)\,du.
$$

This integral definition handles atoms in empirical distributions. An implementation that
simply averages all observations satisfying \(L\geq\operatorname{VaR}_q\) can give too much
weight to observations tied at the boundary.

### Proposition 6.3 — Gaussian formulas

Suppose

$$
L\sim N(\mu_L,\sigma_L^2),
\qquad
\sigma_L>0.
$$

Let \(z_q=\Phi^{-1}(q)\). Then

$$
\operatorname{VaR}_q(L)
=
\mu_L+\sigma_Lz_q,
$$

and

$$
\operatorname{ES}_q(L)
=
\mu_L
+
\sigma_L\frac{\phi(z_q)}{1-q}.
$$

For a linear portfolio with return mean \(\mu\) and covariance \(\Sigma\),

$$
\mu_L
=
-w^{\mathsf T}\mu,
\qquad
\sigma_L
=
\sqrt{w^{\mathsf T}\Sigma w}.
$$

### Cornish–Fisher adjustment

For standardized skewness \(S\), excess kurtosis \(K\), and Gaussian quantile \(z_q\),

$$
z_q^{\mathrm{CF}}
=
z_q
+
\frac{S}{6}(z_q^2-1)
+
\frac{K}{24}(z_q^3-3z_q)
-
\frac{S^2}{36}(2z_q^3-5z_q).
$$

The adjusted value at risk is

$$
\operatorname{VaR}^{\mathrm{CF}}_q
=
\mu_L+\sigma_Lz_q^{\mathrm{CF}}.
$$

This is a local asymptotic approximation, not a guarantee of accurate far-tail behavior.

For the configured Monte Carlo horizon (h), the pipeline uses the explicit IID linear-return
approximation (mu_h=hmu) and (Sigma_h=hSigma), then simulates multivariate innovations.
This is square-root-of-time risk scaling for linear portfolio P&L, not exact compounding of
simple returns or a fitted path-dependent market model. The artifact table records the horizon
of every row.

## 7. VaR backtests

Let

$$
I_t
=
\mathbf 1_{\{L_t>\operatorname{VaR}_{q,t}\}}.
$$

For \(n\) forecasts and \(x=\sum_tI_t\) exceptions, the expected exception probability is
\(p=1-q\) and the empirical probability is \(\widehat p=x/n\).

The Kupiec likelihood-ratio statistic is

$$
\operatorname{LR}_{\mathrm{uc}}
=
-2
\log
\left[
\frac{(1-p)^{n-x}p^x}
{(1-\widehat p)^{n-x}\widehat p^x}
\right].
$$

Under the asymptotic null of correct unconditional coverage,
\(\operatorname{LR}_{\mathrm{uc}}\) is chi-square with one degree of freedom.

For transitions \(n_{ij}\) from state \(i\) to state \(j\), define

$$
\widehat\pi_0
=
\frac{n_{01}}{n_{00}+n_{01}},
\qquad
\widehat\pi_1
=
\frac{n_{11}}{n_{10}+n_{11}}.
$$

The Christoffersen independence statistic compares this two-state Markov likelihood with an
IID Bernoulli likelihood. Conditional coverage combines unconditional coverage and
independence:

$$
\operatorname{LR}_{\mathrm{cc}}
=
\operatorname{LR}_{\mathrm{uc}}
+
\operatorname{LR}_{\mathrm{ind}}.
$$

## 8. Portfolio optimisation

Assume expected return vector \(\mu\), covariance matrix \(\Sigma\), and fully invested
weights

$$
\mathbf 1^{\mathsf T}w=1.
$$

### Definition 8.1 — Global minimum-variance portfolio

$$
\min_w
w^{\mathsf T}\Sigma w
\quad\text{subject to}\quad
\mathbf1^{\mathsf T}w=1.
$$

If \(\Sigma\) is positive definite and no inequality constraints are present, the solution is

$$
w_{\mathrm{GMV}}
=
\frac{\Sigma^{-1}\mathbf1}
{\mathbf1^{\mathsf T}\Sigma^{-1}\mathbf1}.
$$

The code solves linear systems and does not explicitly compute \(\Sigma^{-1}\).

### Definition 8.2 — Mean–variance utility

For risk-aversion coefficient \(\gamma>0\),

$$
\min_w
\left[
\frac{\gamma}{2}w^{\mathsf T}\Sigma w-\mu^{\mathsf T}w
\right]
$$

subject to the configured budget and bounds.

### Definition 8.3 — Sharpe ratio objective

For risk-free return \(r_f\),

$$
\operatorname{SR}(w)
=
\frac{w^{\mathsf T}\mu-r_f}
{\sqrt{w^{\mathsf T}\Sigma w}}.
$$

Maximum-Sharpe optimisation is non-linear and is performed numerically with explicit
feasibility checks.

### Definition 8.4 — Risk parity

Portfolio volatility is

$$
\sigma_p
=
\sqrt{w^{\mathsf T}\Sigma w}.
$$

Marginal and component risk contributions are

$$
\operatorname{MRC}_i
=
\frac{(\Sigma w)_i}{\sigma_p},
\qquad
\operatorname{RC}_i
=
w_i\operatorname{MRC}_i.
$$

By Euler homogeneity,

$$
\sum_{i=1}^d\operatorname{RC}_i
=
\sigma_p.
$$

Equal-risk-contribution weights seek

$$
\operatorname{RC}_i
=
\frac{\sigma_p}{d}
$$

for every \(i\), subject to positivity and full investment.

## 9. Performance and drawdown

For periodic portfolio returns \(R_t>-1\),

$$
W_t
=
W_0\prod_{s=1}^t(1+R_s).
$$

The drawdown process is

$$
D_t
=
\frac{W_t}{\max_{s\leq t}W_s}-1.
$$

Maximum drawdown is

$$
\operatorname{MDD}
=
\min_tD_t.
$$

For annualisation factor \(A\) and periodic risk-free return \(R_{f,t}\), the estimated
Sharpe ratio is

$$
\widehat{\operatorname{SR}}
=
\sqrt{A}
\frac{\overline{R-R_f}}
{s(R-R_f)}.
$$

Let \(R_t^-=\min(R_t-\tau,0)\) for target \(\tau\). The Sortino ratio uses downside
deviation:

$$
\widehat{\operatorname{Sortino}}
=
\sqrt{A}
\frac{\bar R-\tau}
{\sqrt{n^{-1}\sum_t(R_t^-)^2}}.
$$

Undefined ratios, including zero-denominator cases, are reported as \(\operatorname{NaN}\),
not infinity.

## 10. Backtest accounting

Let \(w_t^+\) be post-trade target weights and \(w_t^-\) be drifted pre-trade weights. After
asset returns \(R_t\),

$$
w_{i,t}^-
=
\frac{w_{i,t-1}^+(1+R_{i,t})}
{1+\sum_jw_{j,t-1}^+R_{j,t}}.
$$

One-way absolute turnover is

$$
\operatorname{TO}_t
=
\sum_i
\left|
w_{i,t}^+-w_{i,t}^-
\right|.
$$

For proportional commission \(c\) and slippage \(s\), measured in decimal not basis points,

$$
C_t
=
(c+s)\operatorname{TO}_t.
$$

For gross portfolio return \(G_t=(w_{t-1}^+)^{\mathsf T}R_t\), the cost is paid before the
period return. The net return therefore satisfies

$$
1+R_t^{\mathrm{net}}
=
(1-C_t)(1+G_t).
$$

The implementation reports its turnover convention because some literature defines
half-turnover instead. Costs are funded proportionally across holdings, leaving relative
end-of-period weights unchanged; the interaction term \(-C_tG_t\) is therefore intentional.

## 11. Predictive modelling

For forecast horizon \(h\), the log-return regression target is

$$
y_t^{(h)}
=
\log\left(\frac{P_{t+h}}{P_t}\right).
$$

The corresponding direction target is

$$
c_t^{(h)}
=
\mathbf1_{\{y_t^{(h)}>0\}}.
$$

All rolling features end at the decision timestamp. Learned preprocessing is fitted inside
each chronological training fold.

For observations \(y_t\) and forecasts \(\widehat y_t\), mean squared error and mean absolute
error are

$$
\operatorname{MSE}
=
\frac1n\sum_{t=1}^n(y_t-\widehat y_t)^2,
$$

$$
\operatorname{MAE}
=
\frac1n\sum_{t=1}^n|y_t-\widehat y_t|.
$$

Directional accuracy is

$$
\operatorname{DA}
=
\frac1n
\sum_{t=1}^n
\mathbf1_{\{\operatorname{sign}(y_t)=\operatorname{sign}(\widehat y_t)\}}.
$$

These statistical metrics are reported separately from strategy return, turnover, cost, and
drawdown.

## 12. Monte Carlo option benchmark

The C++ component uses the risk-neutral geometric Brownian motion model

$$
S_T
=
S_0
\exp
\left[
\left(r-q-\frac{\sigma^2}{2}\right)T
+
\sigma\sqrt{T}\,Z
\right],
\qquad
Z\sim N(0,1).
$$

For a European call with strike \(K\), the discounted Monte Carlo estimator is

$$
\widehat C_n
=
e^{-rT}
\frac1n
\sum_{j=1}^n
\max(S_T^{(j)}-K,0).
$$

The analytic Black–Scholes benchmark is

$$
C
=
S_0e^{-qT}\Phi(d_1)
-
Ke^{-rT}\Phi(d_2),
$$

where

$$
d_1
=
\frac{\log(S_0/K)+(r-q+\sigma^2/2)T}
{\sigma\sqrt T},
\qquad
d_2
=
d_1-\sigma\sqrt T.
$$

The Monte Carlo standard error is estimated from the sample variance of discounted payoffs.

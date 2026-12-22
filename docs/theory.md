# Mathematical foundations

This chapter derives the model and the estimators used in Stochastic Volatility Research Lab. It is a worked mathematical companion to the implementation, not a claim of a new pricing model or a convergence theorem for every parameter setting. The numbered results below distinguish algebraic identities, conditional probabilistic statements, and numerical approximations. Research provenance is collected in [references.md](references.md); the experimental interpretation is in [research_design.md](research_design.md).

## 1. State space, units, and probability measures

**Definition 1.1 — Heston dynamics.** Fix a finite horizon $`T>0`$ and a filtered probability space satisfying the usual conditions. Under the chosen pricing measure $`\mathbb{Q}`$, let $`W^v`$ and $`W^\perp`$ be independent Brownian motions and define

```math
\begin{aligned}
W^S_t&=\rho W^v_t+\sqrt{1-\rho^2}\,W^\perp_t,\\
dS_t&=(r-q)S_t\,dt+S_t\sqrt{v_t}\,dW^S_t,\\
dv_t&=\kappa(\theta-v_t)\,dt+\xi\sqrt{v_t}\,dW^v_t.
\end{aligned}
```

Here $`S_0>0`$, $`v_0\geq0`$, $`\kappa>0`$, $`\theta>0`$, $`\xi\geq0`$, $`|\rho|\leq1`$, and $`r,q`$ are constant. The nondegenerate stochastic volatility case has $`\xi>0`$ and $`|\rho|<1`$. The risk-neutral specification and affine transform originate in [Heston (1993)](https://academic.oup.com/rfs/article-abstract/6/2/327/1574747).

Time is measured in years. Prices and option payoffs use the same currency per share. Brownian increments have units $`\mathrm{year}^{1/2}`$, $`r,q,\kappa,v,\theta,\xi`$ have units $`\mathrm{year}^{-1}`$, and $`\sqrt v`$ has units $`\mathrm{year}^{-1/2}`$. Thus both $`v\,dt`$ and $`\sqrt v\,dW`$ are dimensionless. The parameter $`\xi`$ multiplies $`\sqrt v`$, so its units differ from those of the stock volatility $`\sqrt v`$. Correlation $`\rho`$ is dimensionless. All rates are continuously compounded. A maturity of $`0.25`$ means a quarter year, not 25 days.

**Assumption 1.2 — Pricing and integrability.** The dividend-reinvested discounted stock $`e^{-(r-q)t}S_t`$ is a true $`\mathbb{Q}`$-martingale on the finite horizon under consideration. Payoffs satisfy the integrability conditions stated for each estimator. European call pricing requires $`\mathbb{E}^{\mathbb{Q}}S_T<\infty`$. A classical Monte Carlo central limit theorem additionally requires a finite second moment of the sampled payoff; existence of the first moment alone does not establish that condition.

**Distinction 1.3 — Historical and pricing parameters.** A physical-measure specification can be written

```math
\begin{aligned}
dS_t&=(\mu-q)S_t\,dt+S_t\sqrt{v_t}\,dW^{S,\mathbb{P}}_t,\\
dv_t&=\kappa_{\mathbb{P}}(\theta_{\mathbb{P}}-v_t)\,dt+
\xi\sqrt{v_t}\,dW^{v,\mathbb{P}}_t.
\end{aligned}
```

An equivalent measure change changes drifts while preserving quadratic variations. Under an admissible Girsanov density, suppose

```math
dW^{v,\mathbb{Q}}_t=dW^{v,\mathbb{P}}_t+\lambda_v(v_t)\,dt.
```

Substitution, rather than replacement of labels, gives

```math
dv_t=
\left[\kappa_{\mathbb{P}}\theta_{\mathbb{P}}
-\kappa_{\mathbb{P}}v_t-\xi\sqrt{v_t}\lambda_v(v_t)\right]dt
+\xi\sqrt{v_t}\,dW^{v,\mathbb{Q}}_t.
```

For the illustrative affine premium $`\xi\sqrt v\lambda_v(v)=\lambda v`$, this becomes

```math
\kappa_{\mathbb{Q}}=\kappa_{\mathbb{P}}+\lambda,
\qquad
\kappa_{\mathbb{Q}}\theta_{\mathbb{Q}}
=\kappa_{\mathbb{P}}\theta_{\mathbb{P}},
```

provided the resulting parameters are admissible. This example does not assert that the density exists for arbitrary $`\lambda`$. It demonstrates why changing $`\mu`$ to $`r`$ while retaining every variance drift parameter is an additional modelling assumption. Option calibration estimates $`\mathbb{Q}`$ parameters. Synthetic $`\mathbb{Q}`$ hedging paths in this repository are model experiments, not historical return forecasts.

## 2. The variance boundary and analytic checks

**Theorem 2.1 — CIR boundary classification, quoted.** For $`\kappa,\theta,\xi>0`$, the square-root SDE has a nonnegative strong solution. If $`v_0>0`$ and $`2\kappa\theta\geq\xi^2`$, zero is unattainable. If $`0<2\kappa\theta<\xi^2`$, zero can be reached; the standard CIR solution remains nonnegative and leaves zero instantaneously. The square-root process is the one used in [Cox, Ingersoll, and Ross (1985)](https://www.jstor.org/stable/1911242). Boundary classification is a theorem about the continuous process, not a promise that an Euler update is positive.

**Construction 2.2 — Squared-Bessel interpretation.** Let $`X`$ satisfy

```math
dX_s=\delta\,ds+2\sqrt{X_s}\,dB_s,
\quad X_0=v_0,
\quad \delta=\frac{4\kappa\theta}{\xi^2},
```

and put $`a(t)=\xi^2(e^{\kappa t}-1)/(4\kappa)`$. Define $`v_t=e^{-\kappa t}X_{a(t)}`$. Brownian time change gives

```math
\begin{aligned}
dv_t
&=-\kappa e^{-\kappa t}X_{a(t)}\,dt
+e^{-\kappa t}\delta a'(t)\,dt
+2e^{-\kappa t}\sqrt{X_{a(t)}}\sqrt{a'(t)}\,d\widetilde B_t\\
&=-\kappa v_t\,dt+\frac{\delta\xi^2}{4}\,dt
+\xi\sqrt{v_t}\,d\widetilde B_t\\
&=\kappa(\theta-v_t)\,dt+\xi\sqrt{v_t}\,d\widetilde B_t.
\end{aligned}
```

The condition $`\delta\geq2`$ is precisely $`2\kappa\theta\geq\xi^2`$. The construction explains the boundary criterion; it does not reprove the squared-Bessel existence and boundary theorems.

**Proposition 2.3 — First moments.** If the CIR stochastic integral is integrable with zero mean, taking expectations and using linearity yields

```math
\begin{aligned}
m'(t)&=\kappa(\theta-m(t)),\qquad m(0)=v_0,\\
\frac{d}{dt}\left[e^{\kappa t}(m(t)-\theta)\right]&=0,\\
\mathbb{E}[v_t]&=\theta+(v_0-\theta)e^{-\kappa t}.
\end{aligned}
```

Nonnegativity permits Tonelli's theorem for the integrated variance:

```math
\begin{aligned}
\mathbb{E}\left[\int_0^T v_t\,dt\right]
&=\int_0^T\mathbb{E}[v_t]\,dt\\
&=\theta T+(v_0-\theta)\frac{1-e^{-\kappa T}}{\kappa}.
\end{aligned}
```

By Assumption 1.2,

```math
\mathbb{E}[S_T]=S_0e^{(r-q)T}.
```

These are separate checks: matching the stock mean does not prove accurate option prices, and matching the variance mean does not determine the distribution of integrated variance.

## 3. Generator and pricing equation

**Proposition 3.1 — Two-dimensional generator.** Let $`f(t,s,v)`$ have one continuous time derivative and two continuous state derivatives on $`s>0,v>0`$. From the SDE,

```math
\begin{aligned}
d\langle S\rangle_t&=S_t^2v_t\,dt,\\
d\langle v\rangle_t&=\xi^2v_t\,dt,\\
d\langle S,v\rangle_t&=\rho\xi S_tv_t\,dt.
\end{aligned}
```

The multivariate Itô formula therefore gives

```math
\begin{aligned}
df(t,S_t,v_t)
&=f_t\,dt+f_s\,dS_t+f_v\,dv_t
+\tfrac12 f_{ss}\,d\langle S\rangle_t
+f_{sv}\,d\langle S,v\rangle_t
+\tfrac12 f_{vv}\,d\langle v\rangle_t\\
&=(f_t+\mathcal{L}f)\,dt
+S_t\sqrt{v_t}f_s\,dW^S_t
+\xi\sqrt{v_t}f_v\,dW^v_t,
\end{aligned}
```

where

```math
\mathcal{L}f=(r-q)sf_s+\kappa(\theta-v)f_v
+\tfrac12vs^2f_{ss}+\rho\xi svf_{sv}
+\tfrac12\xi^2vf_{vv}.
```

There is no factor $`1/2`$ in front of the mixed derivative: the two symmetric covariance terms in the Hessian contraction cancel that factor.

**Proposition 3.2 — Feynman–Kac representation under regularity.** Let $`g`$ be an integrable terminal payoff. Suppose $`C`$ is a classical interior solution with continuous terminal trace along the paths. Assume Itô's formula applies up to every time strictly before maturity, including visits to $`v=0`$. A sufficient boundary hypothesis is a local $`C^{1,2}`$ extension in time and space across zero, with the PDE there by continuity. Assume the stopped discounted values below are uniformly integrable. If

```math
C_t+\mathcal{L}C-rC=0,
\qquad C(T,s,v)=g(s),
```

then $`C(t,s,v)=\mathbb{E}^{\mathbb{Q}}_{t,s,v}[e^{-r(T-t)}g(S_T)]`$.

**Derivation.** The deterministic discount factor has finite variation, so its quadratic covariation with $`C`$ vanishes. The product rule yields

```math
\begin{aligned}
d[e^{-r(u-t)}C(u,S_u,v_u)]
&=e^{-r(u-t)}(C_u+\mathcal{L}C-rC)\,du\\
&\quad+e^{-r(u-t)}S_u\sqrt{v_u}C_s\,dW^S_u
+e^{-r(u-t)}\xi\sqrt{v_u}C_v\,dW^v_u.
\end{aligned}
```

The PDE removes the drift. For sufficiently large $`n`$, stop at $`\tau_n`$, the earlier of $`T-1/n`$ and the first exit of $`(S,v)`$ from $`(1/n,n)\times[0,n)`$. Zero variance stays in this region. Integrate from $`t`$ to $`\tau_n`$. The stopped integrands are bounded, so the stochastic integrals have zero conditional mean. Thus

```math
C(t,s,v)=\mathbb{E}^{\mathbb{Q}}_{t,s,v}
\left[e^{-r(\tau_n-t)} C(\tau_n,S_{\tau_n},v_{\tau_n})\right].
```

Continuity, strict stock positivity and non-explosion give $`\tau_n\uparrow T`$ almost surely. The terminal trace gives almost sure convergence of the discounted value. Uniform integrability upgrades this to convergence in $`L^1`$, which justifies taking the limit inside the conditional expectation.

For a call, $`g(s)=(s-K)^+`$. The terminal payoff has a kink, so smoothness is an interior pre-expiry statement. The diffusion degenerates at $`v=0`$; an interior calculation alone does not establish a global classical solution theorem. At zero variance the generator retains the term $`\kappa\theta C_v`$. An arbitrary absorbing condition at $`v=0`$ would change the model. At $`s=0`$ a call has value zero, and the large-spot asymptotic is $`se^{-q(T-t)}-Ke^{-r(T-t)}`$. This repository derives the PDE as a consistency relation; its reference pricer uses Fourier inversion, not a finite-difference PDE solver.

## 4. Affine characteristic function

Set $`X_t=\log S_t`$. Itô's formula gives

```math
\begin{aligned}
dX_t
&=\frac{1}{S_t}\,dS_t
-\frac{1}{2S_t^2}\,d\langle S\rangle_t\\
&=\left(r-q-\tfrac12v_t\right)dt+\sqrt{v_t}\,dW^S_t.
\end{aligned}
```

The generator in $`(x,v)`$ coordinates is

```math
\mathcal{A}=(r-q-v/2)\partial_x+\kappa(\theta-v)\partial_v
+\tfrac12v\partial_{xx}+\rho\xi v\partial_{xv}
+\tfrac12\xi^2v\partial_{vv}.
```

**Construction 4.1 — Affine transform.** For $`u\in\mathbb{R}`$, define

```math
F(\tau,x,v;u)=\mathbb{E}[e^{iuX_{t+\tau}}\mid X_t=x,v_t=v].
```

We seek $`F=\exp(iux+A(\tau,u)+B(\tau,u)v)`$ with $`A(0,u)=B(0,u)=0`$. Its derivatives are

```math
\begin{aligned}
F_x&=iuF,& F_{xx}&=-u^2F,& F_v&=BF,\\
F_{vv}&=B^2F,& F_{xv}&=iuBF,& F_\tau&=(A'+B'v)F.
\end{aligned}
```

Substituting into $`F_\tau=\mathcal{A}F`$ and dividing by the nonzero exponential gives

```math
\begin{aligned}
A'+B'v
&=iu(r-q)-\tfrac12iuv+\kappa\theta B-\kappa vB
-\tfrac12u^2v+iu\rho\xi vB+\tfrac12\xi^2vB^2.
\end{aligned}
```

Equating the constant and linear coefficients of $`v`$ yields the Riccati system

```math
\begin{aligned}
A'&=iu(r-q)+\kappa\theta B,\\
B'&=\tfrac12\xi^2B^2+(iu\rho\xi-\kappa)B
-\tfrac12(u^2+iu).
\end{aligned}
```

For real $`u`$, this is the characteristic-function equation. Complex $`u`$ requires a finite exponential moment and consistent analytic continuation; analytic substitution alone does not establish moment existence.

**Derivation 4.2 — Stable Riccati solution.** For $`\xi>0`$, write

```math
b=\kappa-iu\rho\xi,
\qquad d=\sqrt{b^2+\xi^2(u^2+iu)},
\qquad g=\frac{b-d}{b+d}.
```

Choose the square-root determination with $`\operatorname{Re}d\geq0`$ and continue consistently from $`u=0`$. The Riccati polynomial factors as

```math
\begin{aligned}
B'&=\tfrac12\xi^2(B-r_-)(B-r_+),\\
r_-&=\frac{b-d}{\xi^2},\qquad r_+=\frac{b+d}{\xi^2},\\
r_--r_+&=-\frac{2d}{\xi^2}.
\end{aligned}
```

Separation of variables, on intervals avoiding the roots, gives

```math
\begin{aligned}
\frac{d}{d\tau}\log\frac{B-r_-}{B-r_+}
&=B'\left(\frac{1}{B-r_-}-\frac{1}{B-r_+}\right)\\
&=\frac{\xi^2}{2}(r_--r_+)=-d,\\
\frac{B-r_-}{B-r_+}&=g e^{-d\tau},
\end{aligned}
```

where the final constant follows from $`B(0)=0`$. Solving the last equation gives

```math
B(\tau,u)=\frac{b-d}{\xi^2}
\frac{1-e^{-d\tau}}{1-ge^{-d\tau}}.
```

To integrate $`B`$, define

```math
J(\tau)=\frac{1}{\xi^2}
\left[(b-d)\tau-2\log\frac{1-ge^{-d\tau}}{1-g}\right].
```

Using $`2dg=(b-d)(1-g)`$, differentiation yields

```math
\begin{aligned}
J'(\tau)
&=\frac{1}{\xi^2}
\left[b-d-\frac{2dg e^{-d\tau}}{1-ge^{-d\tau}}\right]\\
&=\frac{b-d}{\xi^2}
\frac{1-e^{-d\tau}}{1-ge^{-d\tau}}=B(\tau,u).
\end{aligned}
```

Since $`J(0)=0`$,

```math
\begin{aligned}
A(\tau,u)&=iu(r-q)\tau+\kappa\theta J(\tau),\\
\phi_{\log S_T}(u)&=\exp\big(iu\log S_0+A(T,u)+B(T,u)v_0\big).
\end{aligned}
```

The log return $`Y=\log(S_T/S_0)`$ instead has transform

```math
\phi_Y(u)=\exp\big(A(T,u)+B(T,u)v_0\big).
```

The decaying exponential $`e^{-dT}`$ avoids an unnecessary exponentially growing intermediate. Complex logarithms still need a consistent determination. Algebraically equivalent expressions evaluated with unrelated principal logarithms can differ by multiples of $`2\pi i`$ and produce discontinuous prices. The branch issue is discussed in [Albrecher et al., The Little Heston Trap](https://lirias.kuleuven.be/1744129). At removable singularities use continuous limits. When $`\xi=0`$, use the deterministic-variance expression in Section 6 instead of dividing by $`\xi^2`$.

The product $`(b-d)(b+d)=-\xi^2u(u+i)`$ lets us avoid subtracting nearly equal numbers. For $`\operatorname{Re} b\geq0`$ we compute

```math
b-d=\frac{b^2-d^2}{b+d}
=-\frac{\xi^2(u^2+iu)}{b+d},
```

whereas for $`\operatorname{Re} b < 0`$ near $`u=-i`$ the small factor can be the sum. In that case compute $`b-d`$ directly and use

```math
b+d=-\frac{\xi^2u(u+i)}{b-d}.
```

The code computes the logarithmic ratio as $`\log(1-ge^{-dT})-\log(1-g)`$ using stable `log1p` evaluation. This avoids subtracting nearly equal values when $`\xi`$ is small. The small-argument complex `log1p` helper uses a Taylor expansion to preserve small real terms; it changes evaluation, not the analytic model. The identities at $`u=0`$ and $`u=-i`$ are inserted as exact special values in code, so testing those two values alone does not test the general Riccati evaluator. Independent Riccati ODE and nearby-frequency checks provide different evidence.

Necessary transform checks include

```math
\phi_Y(0)=1,
\qquad \phi_Y(-i)=e^{(r-q)T},
\qquad \phi_Y(-u)=\overline{\phi_Y(u)}\quad(u\in\mathbb{R}).
```

The second identity invokes the stock martingale assumption. Passing these checks does not certify every integration contour or every calibration parameter vector.

The numerical implementation is defined on the closed strip $`-1\leq\operatorname{Im}u\leq0`$, with exact special handling at the normalization points. It rejects unsupported contours and positive vol-of-vol values whose square is subnormal, for which the chosen double-precision expressions are not reliable. An exactly deterministic model should use $`\xi=0`$; a genuinely tiny stochastic parameter outside the supported numerical range would require a higher-precision implementation.

## 5. A single half-strip Fourier pricing integral

The reference call pricer uses a Lewis-type half-strip inversion. The general Fourier-pricing approach is described in [Lewis (2001)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=282110). The following derivation establishes the precise normalization used here without relying on the independent-increments assumption of a Lévy process.

**Proposition 5.1 — Half-strip formula.** Let $`S_T=S_0e^Y>0`$, with $`\mathbb{E}[e^Y]=e^{(r-q)T}<\infty`$, and let $`K>0`$. Put $`k=\log(S_0/K)`$. Then

```math
C_0=S_0e^{-qT}
-\frac{e^{-rT}\sqrt{S_0K}}{\pi}
\int_0^\infty
\frac{\operatorname{Re}\left[e^{iuk}\phi_Y(u-i/2)\right]}{u^2+1/4}\,du.
```

**Proof.** The payoff identity $`(a-b)^+=a-\min(a,b)`$ gives

```math
\begin{aligned}
C_0&=e^{-rT}\mathbb{E}[S_T]-e^{-rT}\mathbb{E}[\min(S_T,K)]\\
&=S_0e^{-qT}-e^{-rT}\mathbb{E}[\min(S_T,K)].
\end{aligned}
```

For any positive $`a,b`$,

```math
\min(a,b)=\sqrt{ab}\,e^{-\frac12|\log(a/b)|}.
```

For example, if $`a\geq b`$, the right-hand side is $`\sqrt{ab}\sqrt{b/a}=b`$; the case $`a < b`$ gives $`a`$. Thus

```math
\min(S_T,K)=\sqrt{S_0K}\,e^{Y/2}h(k+Y),
\qquad h(x)=e^{-|x|/2}.
```

With Fourier transform convention $`\widehat h(u)=\int_{\mathbb{R}}h(x)e^{-iux}\,dx`$,

```math
\begin{aligned}
\widehat h(u)
&=\int_0^\infty e^{-(1/2+iu)x}\,dx
+\int_0^\infty e^{-(1/2-iu)x}\,dx\\
&=\frac{1}{1/2+iu}+\frac{1}{1/2-iu}
=\frac{1}{u^2+1/4}.
\end{aligned}
```

Both $`h`$ and $`\widehat h`$ are integrable, so Fourier inversion gives

```math
h(x)=\frac{1}{2\pi}\int_{\mathbb{R}}
\frac{e^{iux}}{u^2+1/4}\,du.
```

The Cauchy–Schwarz inequality gives $`\mathbb{E}[e^{Y/2}]\leq\sqrt{\mathbb{E}[e^Y]}<\infty`$. Hence

```math
\int_{\mathbb{R}}\mathbb{E}\left[
\left|\frac{e^{Y/2}e^{iu(k+Y)}}{u^2+1/4}\right|\right]du
=\mathbb{E}[e^{Y/2}]\int_{\mathbb{R}}\frac{du}{u^2+1/4}<\infty.
```

Fubini's theorem therefore justifies interchanging expectation and integration:

```math
\begin{aligned}
\mathbb{E}[\min(S_T,K)]
&=\frac{\sqrt{S_0K}}{2\pi}
\int_{\mathbb{R}}
\frac{e^{iuk}\mathbb{E}[e^{(iu+1/2)Y}]}{u^2+1/4}\,du\\
&=\frac{\sqrt{S_0K}}{\pi}
\int_0^\infty
\frac{\operatorname{Re}[e^{iuk}\phi_Y(u-i/2)]}{u^2+1/4}\,du.
\end{aligned}
```

The final equality uses conjugate symmetry of the integrand about zero. Substitution proves the formula. In contrast with a transform requiring $`\mathbb{E}[S_T^{1+\alpha}]`$, this contour requires only the half moment, which follows from the first moment.

**Construction 5.2 — Gaussian subtraction in the implemented pricer.** Put

```math
I=\mathbb{E}\left[\int_0^T v_t\,dt\right],
\qquad
\phi_G(z)=\exp\left(iz(r-q)T-\tfrac12(z^2+iz)I\right).
```

The Gaussian reference law has the same mean integrated variance, and its call price $`C_G`$ is Black–Scholes with volatility $`\sqrt{I/T}`$. Apply Proposition 5.1 to both distributions. Their stock-mean terms are equal, so subtraction gives

```math
\begin{aligned}
C_H-C_G
&=-\frac{e^{-rT}\sqrt{S_0K}}{\pi}
\int_0^\infty\frac{\operatorname{Re}[e^{iuk}(\phi_H(u-i/2)-\phi_G(u-i/2))]}{u^2+1/4}\,du,\\
C_H
&=C_G+\frac{e^{-rT}\sqrt{S_0K}}{\pi}
\int_0^\infty\frac{\operatorname{Re}[e^{iuk}(\phi_G(u-i/2)-\phi_H(u-i/2))]}{u^2+1/4}\,du.
\end{aligned}
```

This is the implemented formula. Its Gaussian subtraction is a deterministic quadrature control, distinct from the random stock control in Section 8. Matching expected integrated variance does not assert that the stochastic-volatility option price equals the Gaussian price.

For default Gauss–Legendre quadrature on $`x\in(0,1)`$, set

```math
u=\frac{a x}{1-x},
\qquad
\frac{du}{dx}=\frac{a}{(1-x)^2},
\qquad a=\frac1{\sqrt{\max(I,10^{-12})}}.
```

If $`f`$ denotes the controlled integral's integrand, then

```math
\int_0^\infty f(u)\,du
=\int_0^1 f\left(\frac{ax}{1-x}\right)\frac{a}{(1-x)^2}\,dx
\approx\sum_{j=1}^nw_j f\left(\frac{ax_j}{1-x_j}\right)\frac{a}{(1-x_j)^2}.
```

The equality is the one-dimensional change-of-variables theorem; the last step is quadrature. The scale floor only selects integration nodes. Exact zero vol-of-vol uses the analytic limit before quadrature. An explicit finite integration limit instead maps Gauss–Legendre nodes to that finite interval. A separate adaptive quadrature routine supports cross-checks and returns an estimated integration error, not a rigorous total pricing-error bound.

**Numerical qualification.** A computed integral is not an exact price: truncation at $`U<\infty`$, quadrature error on $`[0,U]`$, characteristic-function evaluation error, and cancellation can all matter. For the unsubtracted integral of Proposition 5.1 the absolute price contribution beyond the cutoff is bounded by

```math
\frac{e^{-rT}\sqrt{S_0K}}{\pi}
\mathbb{E}[e^{Y/2}]\int_U^\infty\frac{du}{u^2+1/4},
```

because $`|\phi_Y(u-i/2)|\leq\mathbb{E}[e^{Y/2}]`$. For the implemented difference in Construction 5.2, use the triangle inequality and include the Gaussian half moment $`\phi_G(-i/2)=e^{(r-q)T/2-I/8}`$. For $`U>0`$ the absolute truncation error then satisfies

```math
|R_U|\leq\frac{e^{-rT}\sqrt{S_0K}}{\pi U}
\left(\mathbb{E}[e^{Y/2}]+e^{(r-q)T/2-I/8}\right),
```

since $`\int_U^\infty(u^2+1/4)^{-1}\,du\leq\int_U^\infty u^{-2}\,du=1/U`$. This conservative bound ignores cancellation. Compare integration limits and quadrature resolutions before treating the Fourier value as a numerical reference. A call must also satisfy

```math
\max(S_0e^{-qT}-Ke^{-rT},0)\leq C_0\leq S_0e^{-qT},
```

and put–call parity follows by taking expectations of $`(S_T-K)^+-(K-S_T)^+=S_T-K`$.

The code raises `PricingNumericalError` for material call-bound violations or nonfinite pricing results, and the adaptive checker rejects integration warnings, nonfinite error estimates and estimated price errors above ten times the requested absolute tolerance. The returned estimate lets the caller check a tighter threshold. Tiny rounding-scale call-bound excursions may be clipped. These checks detect some failures but cannot detect every inaccurate positive price inside the admissible interval. Short-expiry far-wing options and extreme correlations still require quadrature refinement and an independent comparison before their values are used as references.

## 6. Deterministic variance and the Black–Scholes limit

**Proposition 6.1 — Exact $`\xi=0`$ reduction.** If $`\xi=0`$, the variance equation is an ordinary differential equation. Its solution and integrated variance are

```math
v_t=\theta+(v_0-\theta)e^{-\kappa t},
\qquad
I_T=\theta T+(v_0-\theta)\frac{1-e^{-\kappa T}}{\kappa}.
```

Integrating the log-stock SDE gives

```math
Y=(r-q)T-\tfrac12 I_T+\int_0^T\sqrt{v_t}\,dW^S_t.
```

The integrand is deterministic and square integrable. The stochastic integral is consequently normal with mean zero and variance $`I_T`$, so

```math
Y\sim N\big((r-q)T-I_T/2,I_T\big),
\qquad
\phi_Y(u)=\exp\left(iu(r-q)T-\tfrac12(u^2+iu)I_T\right).
```

For $`I_T>0`$, put $`a=[\log(S_0/K)+(r-q)T-I_T/2]/\sqrt{I_T}`$ and let $`Z\sim N(0,1)`$. The event $`S_T>K`$ is $`Z>-a`$. Completing the square in the Gaussian density gives

```math
\begin{aligned}
\mathbb{E}[e^{\sqrt{I_T}Z}\mathbf1_{Z>-a}]
&=\int_{-a}^{\infty}\frac{1}{\sqrt{2\pi}}
\exp\left(\sqrt{I_T}z-\frac{z^2}{2}\right)dz\\
&=e^{I_T/2}\int_{-a}^{\infty}\frac{1}{\sqrt{2\pi}}
\exp\left(-\frac{(z-\sqrt{I_T})^2}{2}\right)dz\\
&=e^{I_T/2}\Phi(a+\sqrt{I_T}).
\end{aligned}
```

Consequently

```math
\begin{aligned}
C_0&=S_0e^{-qT}\Phi(d_1)-Ke^{-rT}\Phi(d_2),\\
d_1&=\frac{\log(S_0/K)+(r-q)T+I_T/2}{\sqrt{I_T}},
\qquad d_2=d_1-\sqrt{I_T}.
\end{aligned}
```

This is Black–Scholes with effective variance rate $`I_T/T`$, even when $`v_0\ne\theta`$. If $`v_0=\theta=\sigma^2`$, then $`I_T=\sigma^2T`$. If $`I_T=0`$, the price is $`e^{-rT}(S_0e^{(r-q)T}-K)^+`$. These are exact degenerate-model statements. Treating a small positive $`\xi`$ as zero is a numerical approximation whose threshold must be documented in code.

## 7. Log full-truncation Euler simulation

The scheme follows the full-truncation principle in [Lord, Koekkoek, and van Dijk (2010)](https://papers.tinbergen.nl/06046.pdf). It is neither exact CIR sampling nor the quadratic-exponential scheme.

**Definition 7.1 — Discrete state.** Let $`t_n=nh`$, $`h=T/M`$, and initialize $`\widetilde v_0=v_0`$, $`x_0=\log S_0`$. For independent standard normals $`Z_n^v,Z_n^\perp`$, set

```math
\begin{aligned}
v_n^+&=\max(\widetilde v_n,0),\\
\Delta W_n^v&=\sqrt hZ_n^v,\\
\Delta W_n^S&=\sqrt h\left(\rho Z_n^v+\sqrt{1-\rho^2}Z_n^\perp\right),\\
x_{n+1}&=x_n+(r-q-v_n^+/2)h+\sqrt{v_n^+}\Delta W_n^S,\\
\widetilde v_{n+1}&=\widetilde v_n+\kappa(\theta-v_n^+)h
+\xi\sqrt{v_n^+}\Delta W_n^v,\\
S_{n+1}^{(h)}&=e^{x_{n+1}}.
\end{aligned}
```

The raw state $`\widetilde v_n`$ is retained even when it is negative. Its positive part is used in the drift and diffusion coefficients and in the stock update. Replacing the stored raw state by its positive part after every update defines a different discretization. `SimulationResult` returns the raw variance state and, when requested, its raw path. The experiment explicitly takes the positive part for variance plots and instantaneous-volatility hedging. Subsequent simulation updates continue to use the raw state internally.

Conditional on the current state, a raw Euler variance update can be negative with positive probability for any $`h>0`$ and $`\xi\sqrt{v_n^+}>0`$. Imposing the Feller condition does not eliminate that Gaussian tail. Full truncation is defined both when the continuous model satisfies Feller and when it violates Feller. Its use does not prove uniform accuracy close to the boundary.

**Proposition 7.2 — Discrete stock first moment.** Conditional on $`\mathcal{F}_n`$, $`\Delta W_n^S`$ is centered normal with variance $`h`$. Its conditional moment-generating function gives

```math
\begin{aligned}
\mathbb{E}[S_{n+1}^{(h)}\mid\mathcal{F}_n]
&=S_n^{(h)}e^{(r-q-v_n^+/2)h}
\mathbb{E}[e^{\sqrt{v_n^+}\Delta W_n^S}\mid\mathcal{F}_n]\\
&=S_n^{(h)}e^{(r-q-v_n^+/2)h}e^{v_n^+h/2}\\
&=S_n^{(h)}e^{(r-q)h}.
\end{aligned}
```

Repeated conditional expectation therefore yields $`\mathbb{E}[S_M^{(h)}]=S_0e^{(r-q)T}`$ for this mathematical discrete scheme. The same-step correlation with the variance shock does not invalidate the calculation: the coefficient $`v_n^+`$ is measurable before either shock is drawn. Floating-point overflow and finite random-number precision remain implementation concerns.

## 8. Sampling uncertainty and discretization error

Let $`P=e^{-rT}(S_T-K)^+`$ and $`P_h=e^{-rT}(S_M^{(h)}-K)^+`$. Define $`C=\mathbb{E}[P]`$ and $`C_h=\mathbb{E}[P_h]`$.

**Proposition 8.1 — Error decomposition.** If $`P_h`$ has finite variance and $`P_h^{(1)},\ldots,P_h^{(N)}`$ are independent copies, then

```math
\begin{aligned}
\widehat C_h&=\frac1N\sum_{j=1}^NP_h^{(j)},\\
\mathbb{E}[(\widehat C_h-C)^2]
&=\mathbb{E}[(\widehat C_h-C_h+C_h-C)^2]\\
&=\mathbb{E}[(\widehat C_h-C_h)^2]
+2(C_h-C)\mathbb{E}[\widehat C_h-C_h]+(C_h-C)^2\\
&=\frac{\operatorname{Var}(P_h)}{N}+(C_h-C)^2.
\end{aligned}
```

The middle term vanishes because $`\mathbb{E}[\widehat C_h]=C_h`$. A sampling interval estimates uncertainty around $`C_h`$; it does not include the unknown discretization bias $`C_h-C`$. Taking more paths at fixed $`h`$ makes this distinction more consequential.

The unbiased sample variance and estimated standard error are

```math
s_h^2=\frac{1}{N-1}\sum_{j=1}^N(P_h^{(j)}-\widehat C_h)^2,
\qquad
\widehat{\mathrm{SE}}=\frac{s_h}{\sqrt N}.
```

Under the iid finite-variance central limit theorem, an asymptotic 95% interval is $`\widehat C_h\pm1.96\widehat{\mathrm{SE}}`$. A Student quantile is exact only for Gaussian observations; for nonnormal payoff samples it is an approximation. A single realization lying outside such an interval is not by itself evidence of defective code.

### 8.1 Antithetic observations are pairs

**Construction 8.2.** Let $`Z_j`$ collect all independent normal drivers of one path and construct a second path from $`-Z_j`$. Since $`Z_j`$ and $`-Z_j`$ have the same law,

```math
A_j=\tfrac12[P_h(Z_j)+P_h(-Z_j)],
\qquad \mathbb{E}[A_j]=C_h.
```

If the $`Z_j`$ are independent across $`j`$, the independent statistical units are the $`M`$ pair means, even though $`2M`$ payoff evaluations are performed. Therefore

```math
\widehat C_{\mathrm{anti}}=\frac1M\sum_{j=1}^MA_j,
\qquad
\widehat{\mathrm{SE}}_{\mathrm{anti}}
=\sqrt{\frac{\sum_{j=1}^M(A_j-\overline A)^2}{M(M-1)}}.
```

The variance of one pair mean is

```math
\operatorname{Var}(A_j)
=\tfrac12\operatorname{Var}(P_h)
+\tfrac12\operatorname{Cov}(P_h(Z_j),P_h(-Z_j)).
```

Antithetic efficiency relative to two independent payoff evaluations improves only if the covariance is negative. Stochastic variance and correlation do not justify assuming that condition for every payoff and parameter set.

### 8.2 An independent pilot for the stock control

**Construction 8.3 — Control variate.** Use $`X_h=e^{-rT}S_M^{(h)}`$ with known mean $`m_X=S_0e^{-qT}`$ from Proposition 7.2. For a fixed real coefficient $`\beta`$,

```math
Y_\beta=P_h-\beta(X_h-m_X),
\qquad \mathbb{E}[Y_\beta]=C_h.
```

Assuming finite second moments and $`\operatorname{Var}(X_h)>0`$,

```math
\begin{aligned}
\operatorname{Var}(Y_\beta)
&=\operatorname{Var}(P_h)-2\beta\operatorname{Cov}(P_h,X_h)
+\beta^2\operatorname{Var}(X_h),\\
\frac{d}{d\beta}\operatorname{Var}(Y_\beta)
&=-2\operatorname{Cov}(P_h,X_h)+2\beta\operatorname{Var}(X_h),\\
\beta_*&=\frac{\operatorname{Cov}(P_h,X_h)}{\operatorname{Var}(X_h)}.
\end{aligned}
```

Estimate $`\widehat\beta`$ from a pilot sample and then generate independent production samples. Let $`\mathcal{G}`$ be the sigma-field generated by the pilot. Conditional on $`\mathcal{G}`$, $`\widehat\beta`$ is fixed and production samples retain their original law. Hence

```math
\begin{aligned}
\mathbb{E}[\widehat C_{\mathrm{cv}}\mid\mathcal{G}]
&=\mathbb{E}\left[\frac1N\sum_{j=1}^N
\{P_h^{(j)}-\widehat\beta(X_h^{(j)}-m_X)\}\mid\mathcal{G}\right]\\
&=C_h-\widehat\beta(m_X-m_X)=C_h,\\
\mathbb{E}[\widehat C_{\mathrm{cv}}]&=C_h.
\end{aligned}
```

The final step is the tower property, with integrability assumed. The production standard error is computed from the adjusted production observations. If antithetic sampling is also used, first pair-average both payoff and control, estimate the pilot coefficient on pairs, and compute the production variance on adjusted pairs. The pilot and its cost are not included as independent production observations. Fitting $`\widehat\beta`$ on the same sample used for the final mean does not share this conditional-unbiasedness argument.

### 8.3 Randomized quasi-Monte Carlo

**Construction 8.4 — Replicated scrambled Sobol sampling.** For $`M`$ time steps, represent the payoff as a function $`f_h`$ of $`2M`$ independent uniforms through inverse-normal transforms and the simulation recurrence. Generate $`n=2^m`$ points in each of $`R`$ independently scrambled Sobol replicates. For replicate $`r`$, define

```math
Q_r=\frac1n\sum_{j=1}^nf_h(U_{rj}),
\qquad
\overline Q=\frac1R\sum_{r=1}^RQ_r.
```

Uniform marginal distributions imply $`\mathbb{E}[Q_r]=C_h`$ in ideal arithmetic. The within-replicate points are dependent. Independent randomizations make the $`Q_r`$ independent, giving

```math
\widehat{\mathrm{SE}}_{\mathrm{RQMC}}
=\sqrt{\frac{1}{R(R-1)}\sum_{r=1}^R(Q_r-\overline Q)^2}.
```

A replicate-based Student interval uses $`R-1`$ degrees of freedom and is generally an approximation. Applying an iid standard-error formula to the $`Rn`$ pointwise payoffs is invalid. Scrambled-net variance theory is developed in [Owen (1997)](https://epubs.siam.org/doi/10.1137/S0036142994277468); practical replicated error assessment and its limitations are discussed in [Owen, Error estimation for quasi-Monte Carlo](https://arxiv.org/abs/2501.00150). Neither citation establishes an improved rate for this particular nonsmooth, high-dimensional, truncated-Heston integrand. Endpoint clipping before inverse-normal evaluation introduces a machine-precision approximation and should not be confused with an exact uniform-to-normal map.

## 9. Multilevel Monte Carlo at a fixed finest level

The telescoping construction and allocation principle follow [Giles (2008)](https://people.maths.ox.ac.uk/gilesm/files/OPRE_2008.pdf). The implementation selects a fixed finest level; it does not implement a fully adaptive bias-controlled algorithm.

**Definition 9.1 — Coupled levels.** Let $`M_\ell=M_0 2^\ell`$, $`h_\ell=T/M_\ell`$, and $`P_\ell`$ be the discounted payoff at level $`\ell`$. Define

```math
Y_0=P_0,
\qquad Y_\ell=P_\ell-P_{\ell-1}\quad(\ell\geq1).
```

For each fine/coarse pair, construct coarse Brownian increments by summing consecutive fine increments separately for both independent drivers:

```math
\Delta W^{v,c}_k=\Delta W^{v,f}_{2k}+\Delta W^{v,f}_{2k+1},
\qquad
\Delta W^{\perp,c}_k=\Delta W^{\perp,f}_{2k}+\Delta W^{\perp,f}_{2k+1}.
```

Each coarse increment has variance $`2h_\ell=h_{\ell-1}`$, and different coarse increments remain independent. Forming stock increments from the same linear correlation map preserves the intended covariance on both grids. Fine and coarse *states* are evolved separately; coarse variance is not obtained by subsampling the fine variance state.

**Proposition 9.2 — Telescoping expectation and variance.** At each level draw $`N_\ell`$ independent copies of $`Y_\ell`$ with a finite second moment. Suppose the level means are pairwise uncorrelated, as they are for independent level samples. Then

```math
\begin{aligned}
\widehat C_L^{\mathrm{ML}}
&=\sum_{\ell=0}^L\frac1{N_\ell}\sum_{j=1}^{N_\ell}Y_\ell^{(j)},\\
\mathbb{E}[\widehat C_L^{\mathrm{ML}}]
&=\mathbb{E}[P_0]+\sum_{\ell=1}^L
\{\mathbb{E}[P_\ell]-\mathbb{E}[P_{\ell-1}]\}
=\mathbb{E}[P_L],\\
\operatorname{Var}(\widehat C_L^{\mathrm{ML}})
&=\sum_{\ell=0}^L\frac{V_\ell}{N_\ell},
\qquad V_\ell=\operatorname{Var}(Y_\ell).
\end{aligned}
```

Coupling does not change marginal expectations; its purpose is to reduce $`V_\ell`$. The expectation telescopes even with dependent levels. For the variance, each mean contributes $`V_\ell/N_\ell`$. If level means are correlated, add twice the sum of their covariances over unordered pairs. Dependence inside each fine/coarse pair is intentional.

**Proposition 9.3 — Continuous optimal allocation.** Suppose $`V_\ell>0`$ and a sample at level $`\ell`$ costs $`c_\ell>0`$. For a sampling variance target $`\varepsilon_s^2`$, minimize

```math
\sum_{\ell=0}^Lc_\ell N_\ell
\quad\text{subject to}\quad
\sum_{\ell=0}^L\frac{V_\ell}{N_\ell}\leq\varepsilon_s^2,
\qquad N_\ell>0.
```

Ignoring integer constraints, the constraint is active at the optimum because reducing all counts reduces cost until equality. The Lagrangian is

```math
\mathcal{L}(N,\lambda)=\sum_{\ell=0}^Lc_\ell N_\ell
+\lambda\left(\sum_{\ell=0}^L\frac{V_\ell}{N_\ell}-\varepsilon_s^2\right).
```

Stationarity gives

```math
\begin{aligned}
0&=c_\ell-\lambda\frac{V_\ell}{N_\ell^2},\\
N_\ell&=\sqrt\lambda\sqrt{\frac{V_\ell}{c_\ell}},\\
\varepsilon_s^2
&=\frac1{\sqrt\lambda}\sum_{j=0}^L\sqrt{V_jc_j},\\
N_\ell^*
&=\varepsilon_s^{-2}\sqrt{\frac{V_\ell}{c_\ell}}
\sum_{j=0}^L\sqrt{V_jc_j},\\
\mathrm{Cost}^*
&=\varepsilon_s^{-2}\left(\sum_{j=0}^L\sqrt{V_jc_j}\right)^2.
\end{aligned}
```

The same lower bound follows from Cauchy–Schwarz:

```math
\left(\sum_{\ell=0}^L\sqrt{V_\ell c_\ell}\right)^2
\leq\left(\sum_{\ell=0}^L\frac{V_\ell}{N_\ell}\right)
\left(\sum_{\ell=0}^Lc_\ell N_\ell\right).
```

The stationary allocation attains equality, establishing global optimality for the continuous problem. This derivation explains how one could choose counts from independently estimated pilot variances, positive costs, upward rounding, and minimum sample counts. The shipped `price_european_call_mlmc` routine instead takes counts supplied by the caller; the default study reads those counts directly from configuration. It does not automatically estimate a pilot allocation or enforce a sampling-error target. Its reported work counts fine plus coarse path time steps, rather than wall time or floating-point operations.

For a future pilot-based allocation, independent pilot and production samples would preserve the conditional expectation $`\mathbb{E}[\widehat C_L^{\mathrm{ML}}\mid\text{pilot}]=\mathbb{E}[P_L]`$ even when production counts depend on pilot estimates. Reusing a data-dependent stopped pilot as production would require a separate argument. Neither an automatic pilot allocator nor a fully adaptive finest-level selector is part of the current implementation.

**Limitation 9.4 — A variance target is not an RMSE target.** The total mean-square error is

```math
\mathbb{E}[(\widehat C_L^{\mathrm{ML}}-C)^2]
=\sum_{\ell=0}^L\frac{V_\ell}{N_\ell}
+(\mathbb{E}[P_L]-C)^2.
```

A small final correction mean can be a useful bias diagnostic, but does not bound the remaining bias without an established asymptotic model. If one separately knows $`|\mathbb{E}[P_\ell]-C|=O(h_\ell^\alpha)`$, $`V_\ell=O(h_\ell^\beta)`$, and $`c_\ell=O(h_\ell^{-\gamma})`$, one can derive complexity rates by choosing $`L`$ to control bias and summing the allocation cost. This repository does not claim those exponents have been proved for all its Heston boundary regimes. A fitted slope from a few levels is a diagnostic, not a convergence theorem.

## 10. Calibration is an inverse problem

**Definition 10.1 — Weighted residuals.** For observed or synthetic prices $`y_i`$ at contracts $`(K_i,T_i)`$, use the implementation's parameter order $`p=(\kappa,\theta,\xi,\rho,v_0)`$, and define

```math
R_i(p)=\frac{C(K_i,T_i;p)-y_i}{s_i},
\qquad
F(p)=\tfrac12\sum_{i=1}^nR_i(p)^2,
\qquad s_i>0.
```

The scales $`s_i`$ describe the loss function. If they represent quote standard deviations, $`F`$ resembles Gaussian negative log likelihood. If they are bid–ask scales or vega-based normalizers, it is a chosen discrepancy measure; a statistical likelihood interpretation does not follow automatically. Equal scales produce unweighted least squares. The nonlinear least-squares approach and characteristic-function sensitivity issues are discussed in [Cui, del Baño Rollin, and Germano (2017)](https://arxiv.org/abs/1511.08718). This implementation does not claim to reproduce that paper's analytic-gradient algorithm.

The API stores positive objective weights $`w_i=1/s_i^2`$ and computes $`R_i=\sqrt{w_i}(C_i-y_i)`$. Default synthetic quotes have $`w_i=1`$. The optimizer is bounded trust-region reflective least squares with a three-point finite-difference Jacobian; the reported SVD uses this residual Jacobian in the raw parameter coordinates above.

**Derivation 10.2 — Local geometry.** Let $`J_{ij}=\partial R_i/\partial p_j`$. First-order Taylor expansion gives

```math
R(p+\delta p)=R(p)+J(p)\delta p+o(\|\delta p\|).
```

The exact gradient and Hessian are

```math
\begin{aligned}
\nabla F(p)&=J(p)^{\mathsf{T}}R(p),\\
\nabla^2F(p)&=J(p)^{\mathsf{T}}J(p)
+\sum_{i=1}^nR_i(p)\nabla^2R_i(p).
\end{aligned}
```

Gauss–Newton approximates the Hessian by $`J^{\mathsf{T}}J`$, justified near a small-residual solution when the omitted term is controlled. If $`J=U\Sigma V^{\mathsf{T}}`$, then

```math
J^{\mathsf{T}}J=V\Sigma^{\mathsf{T}}\Sigma V^{\mathsf{T}}.
```

A small singular value means that a parameter displacement along its right singular vector changes prices little to first order. At an interior stationary point, let $`\delta y_i`$ be the raw quote change divided by $`s_i`$, with scales held fixed. Linearization gives the residual $`R+J\delta p-\delta y`$. Its squared norm is minimized when $`J^{\mathsf{T}}(R+J\delta p-\delta y)=0`$. Stationarity cancels the first term. With full column rank the Gauss–Newton displacement is

```math
\delta p\approx(J^{\mathsf{T}}J)^{-1}J^{\mathsf{T}}\delta y
=V\Sigma^+U^{\mathsf{T}}\delta y.
```

For a nonzero residual the exact differential of the stationarity condition uses $`\nabla^2 F`$ in place of $`J^{\mathsf{T}}J`$, assuming a nonsingular Hessian and a smooth local solution. At active bounds one must also account for feasible directions. Thus weak singular directions can amplify quote errors. A tiny calibration price error can coexist with unstable parameters. The numerical condition number also depends on parameter units and scaling; report the coordinates in which it is computed. A matrix condition number is not a confidence interval.

The reported Jacobian comes from finite differences of numerical prices. Near a degenerate limit, differentiation and quadrature errors can lift theoretically zero singular values above a numerical rank threshold. In particular, a reported full rank near $`\xi=0`$ is not evidence that the exact model has become identifiable. Compare parameter scales, finite-difference resolution, and the analytic degeneracies below before interpreting rank. Calibration penalizes invalid trial prices. If all starts end with numerically unresolved prices, the fit raises an exception. Otherwise the lowest-cost candidate with resolvable prices can still have `success=False`. Check the optimizer status separately.

**Example 10.3 — Weak identification in the deterministic limit.** If $`\xi=0`$ and all quotes have one maturity $`T`$, prices depend on $`(v_0,\kappa,\theta)`$ only through $`I_T`$. Any admissible parameter triples producing the same $`I_T`$ produce identical prices at every strike for that maturity. If additionally $`v_0=\theta`$, prices are independent of $`\kappa`$. The correlation $`\rho`$ disappears entirely when $`\xi=0`$. These are exact non-identifiability examples.

Bounds enforce positive variance parameters and valid correlation. The Feller inequality is a separate optional modelling constraint; violating it does not invalidate the nonnegative continuous CIR process. A bounded optimum can be driven by its bounds. Multi-start optimization compares accessible basins and sensitivities; it does not certify a global minimum. Noiseless synthetic recovery mainly tests numerical consistency. Perturbed quotes, multiple starts, and held-out strikes or maturities probe different questions.

## 11. Discrete self-financing hedging and residual risk

The production experiment uses no dividends, $`q=0`$, a constant funding rate, and stock/cash trading. [hedging.md](hedging.md) specifies the precise policies and implementation accounting. Here $`C_0`$ is the premium received for one short call and $`\Delta_i`$ is the stock position selected at $`t_i`$ using only the information available then. Let $`\eta\geq0`$ be a proportional transaction-cost rate.

**Construction 11.1 — Cash recursion.** Initial stock purchase and cost give

```math
B_0=C_0-\Delta_0S_0-\eta S_0|\Delta_0|.
```

For $`i=1,\ldots,M-1`$, accrue cash, purchase the change in stock, and charge the turnover cost:

```math
\begin{aligned}
B_i^-&=e^{r(t_i-t_{i-1})}B_{i-1},\\
d_i&=\Delta_i-\Delta_{i-1},\\
B_i&=B_i^--S_id_i-\eta S_i|d_i|.
\end{aligned}
```

The pre-trade marked wealth is $`B_i^-+\Delta_{i-1}S_i`$ and the post-trade wealth is

```math
\begin{aligned}
B_i+\Delta_iS_i
&=B_i^--S_i(\Delta_i-\Delta_{i-1})
-\eta S_i|d_i|+\Delta_iS_i\\
&=B_i^-+\Delta_{i-1}S_i-\eta S_i|d_i|.
\end{aligned}
```

Therefore trades require no external cash injections: wealth changes at a rebalance only by the paid cost. At maturity, liquidate the last stock position and settle the short call:

```math
\Pi_T=e^{r(T-t_{M-1})}B_{M-1}
+\Delta_{M-1}S_T
-\eta S_T|\Delta_{M-1}|
-(S_T-K)^+.
```

Positive $`\Pi_T`$ is a gain for the short-option hedger; loss is $`L=-\Pi_T`$. Initial costs and terminal liquidation costs are part of the experiment. If dividends were introduced, the holder would receive dividend cash between rebalances, and the stock drift alone would not supply that missing cash-account entry. The implemented experiment sets $`q=0`$ to use exactly the recursion above.

**Proposition 11.2 — Why a stock delta does not complete Heston.** Suppose $`C`$ is once continuously differentiable in time and twice continuously differentiable in the state variables in the interior. For $`|\rho|<1`$, put $`W^{\mathrm{ind}}=(W^v-\rho W^S)/\sqrt{1-\rho^2}`$. Its cross-variation with $`W^S`$ vanishes and its quadratic variation is time. The joint Brownian characterization gives independence. At perfect correlation the orthogonal term vanishes. The diffusion part of $`C`$ can therefore be written as

```math
dC\big|_{\mathrm{noise}}
=\sqrt v\big(SC_s+\rho\xi C_v\big)dW^S
+\xi\sqrt v\sqrt{1-\rho^2}\,C_v\,dW^{\mathrm{ind}}.
```

A stock holding $`\Delta`$ changes the first coefficient by subtracting $`\Delta S\sqrt v`$. Under a local conditional-variance criterion, the instantaneous residual variance rate is

```math
v\big[S(C_s-\Delta)+\rho\xi C_v\big]^2
+\xi^2v(1-\rho^2)C_v^2.
```

For $`S>0,v>0`$, differentiating with respect to $`\Delta`$ sets the first square to zero and yields

```math
\Delta_{\mathrm{local}}=C_s+\frac{\rho\xi}{S}C_v,
\qquad
\mathrm{ResidualVarianceRate}=\xi^2v(1-\rho^2)C_v^2.
```

This calculation describes an instantaneous variance minimizer. It is not a proof of a global minimum-variance strategy with transaction costs. The implemented Black–Scholes delta, instantaneous-volatility delta, and optional Heston spot delta $`C_s`$ are distinct policies; none is silently identified with $`\Delta_{\mathrm{local}}`$. The residual term explains why reducing the rebalancing interval cannot by itself remove all stochastic-volatility risk.

### 11.1 Empirical VaR and expected shortfall with atoms

**Definition 11.3 — Tail quantities.** For an integrable loss $`L`$, let $`F_L`$ be its distribution function and define the left quantile

```math
q_u(L)=\inf\{x:F_L(x)\geq u\},
\qquad 0 < u<1.
```

At confidence level $`\alpha\in(0,1)`$,

```math
\mathrm{VaR}_\alpha(L)=q_\alpha(L),
\qquad
\mathrm{ES}_\alpha(L)=\frac1{1-\alpha}\int_\alpha^1q_u(L)\,du.
```

For discrete distributions, ES generally differs from the unweighted mean of all losses greater than or equal to VaR. Atoms at the boundary require partial weight. This issue is treated in [Rockafellar and Uryasev (2002)](https://www.sciencedirect.com/science/article/pii/S0378426602002716).

**Proposition 11.4 — Exact empirical quantile integral.** For ordered losses $`\ell_{(1)}\leq\cdots\leq\ell_{(N)}`$, the empirical quantile equals $`\ell_{(j)}`$ on $`((j-1)/N,j/N]`$. Hence

```math
\widehat{\mathrm{ES}}_\alpha
=\frac1{1-\alpha}\sum_{j=1}^N\ell_{(j)}
\left[\frac jN-\max\left(\alpha,\frac{j-1}{N}\right)\right]^+.
```

The formula follows by integrating the constant quantile value over the overlap of its interval with $`[\alpha,1]`$. An equivalent implementation starts from the worst observations. Put $`m=N(1-\alpha)`$, $`k=\lfloor m\rfloor`$, and $`f=m-k`$. Then

```math
\widehat{\mathrm{ES}}_\alpha
=\frac{\displaystyle\sum_{j=N-k+1}^N\ell_{(j)}
+f\ell_{(N-k)}}{m},
```

with an empty sum interpreted as zero. Since $`0<\alpha<1`$, $`k\leq N-1`$, so the fractional observation is defined. For $`N=10`$ and $`\alpha=0.85`$, the tail mass is $`m=1.5`$: ES is $`(\ell_{(10)}+0.5\ell_{(9)})/1.5`$. Taking the arithmetic mean of the two largest observations would correspond to a different tail mass. Empirical ES is a sample functional, not a confidence bound on the population ES.

## 12. What the mathematics does and does not establish

The affine transform and the Fourier identity give a continuous-model pricing target under their stated assumptions. Full truncation defines a different, time-discrete target. Independent Monte Carlo, antithetic pairs, stock controls, scrambled replicates, and MLMC change sampling variance; they do not automatically remove time-discretization error. Calibration measures agreement with selected prices, and hedging measures outcomes under selected dynamics, policies, time grids, and costs. These are connected calculations with different sources of uncertainty. Keep those sources separate when interpreting the generated figures and tables.

## 13. Theory-to-code map

| Mathematical component | Implementation | Focused checks |
|---|---|---|
| Parameters, Feller ratio, integrated variance | [models.py](../src/svlab/models.py) | [test_simulation.py](../tests/test_simulation.py), [test_pricing.py](../tests/test_pricing.py) |
| Affine transform, Gaussian-controlled Lewis pricing, Black–Scholes limits | [pricing.py](../src/svlab/pricing.py) | [test_pricing.py](../tests/test_pricing.py) |
| Raw-state log full-truncation Euler | [simulation.py](../src/svlab/simulation.py) | [test_simulation.py](../tests/test_simulation.py) |
| Pair-aware Monte Carlo, independent-pilot control, replicated Sobol | [estimators.py](../src/svlab/estimators.py) | [test_estimators.py](../tests/test_estimators.py) |
| Coupled fine/coarse levels and fixed-allocation MLMC | [mlmc.py](../src/svlab/mlmc.py) | [test_mlmc.py](../tests/test_mlmc.py) |
| Bounded calibration and numerical sensitivity geometry | [calibration.py](../src/svlab/calibration.py) | [test_calibration.py](../tests/test_calibration.py) |
| Self-financing stock/cash recursion | [hedging.py](../src/svlab/hedging.py) | [test_hedging.py](../tests/test_hedging.py) |
| Empirical quantile-integral ES | [risk.py](../src/svlab/risk.py) | [test_risk.py](../tests/test_risk.py) |
| Independent C++ recurrence implementation | [C++ guide](cpp.md) | [test_cpp_parity.py](../tests/test_cpp_parity.py) |

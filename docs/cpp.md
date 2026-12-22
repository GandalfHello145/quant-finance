# C++20 Heston Monte Carlo engine

The optional C++ engine prices a European call using full truncation for variance,
an Euler update for log spot, and antithetic Gaussian increments. It has no third
party C++ dependencies. It complements the Python research code with a separately
implemented simulation kernel and explicit statistical checks.

## Build and run

From the repository root, using GNU Make and a C++20 compiler:

```bash
make -C cpp
make -C cpp test
cpp/build/heston_mc --paths 100000 --steps 256 --seed 20260907
```

A direct compilation works without Make or CMake:

```bash
g++ -O3 -std=c++20 -Wall -Wextra -Wpedantic -Icpp/include cpp/src/main.cpp -o /tmp/heston_mc
/tmp/heston_mc --xi 0 --v0 0.04 --theta 0.04 --rate 0.05 --steps 8
```

An optional CMake build is also provided:

```bash
cmake -S cpp -B cpp/build-cmake -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build-cmake
ctest --test-dir cpp/build-cmake --output-on-failure
```

## Inputs and output

Rates are continuously compounded. Maturity is measured in years, variance is an
annualized squared return rate, and prices use the same currency unit as spot.
There are no dividends. All floating point inputs must be finite.

| Flag | Default | Meaning and accepted range |
| --- | ---: | --- |
| `--paths` | 100000 | Total paths, even and at least four |
| `--steps` | 256 | Positive number of uniform time intervals |
| `--seed` | 20260907 | Unsigned 64 bit integer random seed |
| `--kappa` | 2 | Nonnegative mean reversion coefficient |
| `--theta` | 0.04 | Nonnegative long-run variance |
| `--xi` | 0.3 | Nonnegative variance diffusion coefficient |
| `--rho` | -0.7 | Spot/variance Brownian correlation in [-1, 1] |
| `--v0` | 0.04 | Nonnegative initial variance |
| `--spot` | 100 | Positive initial spot |
| `--strike` | 100 | Positive European call strike |
| `--rate` | 0.03 | Continuously compounded risk-free rate |
| `--maturity` | 1 | Positive time to maturity |

`--help` describes usage. Successful output is a JSON object containing the full
parameter set, price, standard error, nominal 95% confidence interval, independent
pair count, and discounted terminal stock mean with its standard error. The last
two fields are a martingale diagnostic. For `xi=0`, the JSON also contains
`deterministic_variance_exact_call`; otherwise that field is `null`. Invalid
arguments or numerical overflow return status 2 with an error on stderr.

## Discretization and error accounting

Under the risk-neutral measure, the model conventions are

```math
\begin{aligned}
dS_t &= rS_t\,dt + S_t\sqrt{v_t}\,dW_t^S,\\
dv_t &= \kappa(\theta-v_t)\,dt + \xi\sqrt{v_t}\,dW_t^v,\\
d\langle W^S,W^v\rangle_t &= \rho\,dt.
\end{aligned}
```

With $`h=T/m`$, $`x_n=\log S_n`$, and $`v_n^+=\max(v_n,0)`$, one step is

```math
\begin{aligned}
Z_n^S &= \rho Z_n^v + \sqrt{1-\rho^2}Z_n^\perp,\\
x_{n+1} &= x_n + (r-v_n^+/2)h + \sqrt{v_n^+h}Z_n^S,\\
v_{n+1} &= v_n + \kappa(\theta-v_n^+)h + \xi\sqrt{v_n^+h}Z_n^v.
\end{aligned}
```

The independent drivers $`Z_n^v,Z_n^\perp`$ are standard normal. Both state updates
use the variance at the start of the interval. The raw variance state can become
negative; only the coefficients use its positive part. This is the full
truncation convention, not a floor applied to the stored variance after each
step. The implementation supports parameter sets that violate the Feller
condition $`2\kappa\theta\geq\xi^2`$. The scheme and alternative treatments of
negative Euler variance states are studied in
[Lord, Koekkoek and van Dijk, *A Comparison of Biased Simulation Schemes for
Stochastic Volatility Models*](https://papers.tinbergen.nl/06046.pdf), published
in *Quantitative Finance* 10(2), 177–194 (2010),
[DOI: 10.1080/14697680802392496](https://doi.org/10.1080/14697680802392496).

For each independently generated Gaussian trajectory, the second path uses the
negative of both drivers at every interval. If the two discounted call payoffs
are $`P_i^+`$ and $`P_i^-`$, the observation is

```math
Y_i=\frac{P_i^++P_i^-}{2},\qquad i=1,\ldots,N,\qquad N=\frac{\text{paths}}{2}.
```

[Welford's online update](https://www.tandfonline.com/doi/abs/10.1080/00401706.1962.10490022)
maintains a mean $`\bar Y_n`$ and centered sum $`M_{2,n}`$:

```math
\begin{aligned}
\delta_n &= Y_n-\bar Y_{n-1},\\
\bar Y_n &= \bar Y_{n-1}+\delta_n/n,\\
M_{2,n} &= M_{2,n-1}+\delta_n(Y_n-\bar Y_n).
\end{aligned}
```

These yield the sample variance and standard error

```math
s_Y^2=\frac{M_{2,N}}{N-1},\qquad
\widehat{\operatorname{SE}}=\sqrt{\frac{s_Y^2}{N}}.
```

Treating the two correlated paths as independent observations gives an incorrect
uncertainty estimate. The interval reported here is
$`\bar Y_N\pm1.959963984540054\,\widehat{\operatorname{SE}}`$.
It is a large-sample normal approximation assuming a finite pair-payoff variance,
and measures sampling error for the discretized model. It does not include
time-discretization bias. Compare multiple step counts or an independent pricing
method before interpreting small Monte Carlo error bars as model accuracy.

Conditional on the state at a step, the Gaussian exponential identity gives
$`\mathbb{E}[S_{n+1}\mid\mathcal{F}_n]=S_ne^{rh}`$, so the discounted-stock mean
is a useful check of the implemented spot dynamics. Its own uncertainty also uses
independent antithetic pairs.

## Deterministic variance benchmark

If $`\xi=0`$, the continuous-time variance solves a linear ODE. For $`\kappa>0`$,

```math
\begin{aligned}
v(t)&=\theta+(v_0-\theta)e^{-\kappa t},\\
I_T=\int_0^T v(t)\,dt
&=\theta T+(v_0-\theta)\frac{1-e^{-\kappa T}}{\kappa}.
\end{aligned}
```

At $`\kappa=0`$, $`I_T=v_0T`$. The numerical analytic helper uses `expm1` for the
small-$`\kappa T`$ expression and combines nonnegative variance weights. For
$`I_T>0`$, the European call price is

```math
\begin{aligned}
d_1&=\frac{\log(S_0/K)+rT+I_T/2}{\sqrt{I_T}},\qquad
d_2=d_1-\sqrt{I_T},\\
C&=S_0\Phi(d_1)-Ke^{-rT}\Phi(d_2).
\end{aligned}
```

When $`I_T=0`$, $`C=\max(S_0-Ke^{-rT},0)`$. For $`v_0=\theta`$ and $`\xi=0`$, the
simulation's log-spot increments have the exact constant-variance terminal law
at every step count, so a comparison to the analytic price isolates sampling
error. When $`v_0\ne\theta`$ and $`\kappa>0`$, the simulated variance is an Euler
approximation and this comparison also includes time-discretization bias.

## Reproducibility and tests

The engine uses `std::mt19937_64` and `std::normal_distribution<double>`. Identical
parameters and seeds reproduce results with the same executable and standard
library. Different C++ standard libraries may implement the normal transform
differently, and NumPy uses a different random stream. Cross-language tests
therefore compare statistical estimates and analytic values, not individual
paths or bit patterns.

The standalone C++ test executable checks argument validation, the
Black–Scholes reference value $`10.450583572185565`$ for $`(S_0,K,r,T,\sigma) =(100,100,0.05,1,0.2)`$, online moment algebra, the deterministic variance integral,
same-seed reproducibility, pair counts, a zero-variance path, and a Monte Carlo
comparison within five estimated standard errors. Run the Python integration
checks with

```bash
PYTHONPATH=src python -m unittest discover -s tests -p test_cpp_parity.py -v
```

They compile the CLI into a temporary directory and check JSON output,
reproducibility, errors, analytic agreement, pair-aware uncertainty, and a direct
comparison to the Python Monte Carlo engine. The latter uses the combined
standard error $`\sqrt{\operatorname{SE}_{\mathrm{C++}}^2+ \operatorname{SE}_{\mathrm{Python}}^2}`$ for independent runs. Five
standard errors is a regression tolerance for seeded simulations, not a stronger
financial confidence statement. No speedup claim is made: runtime depends on
compiler options, machine, sample size, and the Python implementation being
compared.

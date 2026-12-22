# Research design and interpretation

The [fee timing paper](../paper/timing.pdf) uses two new pilot and evaluation samples.
Its [replication notes](../research/timing/) document the settlement convention, the random offset experiment and the aggregation bounds.

## Constant fees and pricing

The [earlier article](../paper/article.pdf) compares two ways of hedging a
one-year call. The premium is computed by Fourier inversion. The stock
paths used for hedging come from a discrete approximation to the same
model. This distinction matters when comparing sampling errors with
errors due to the choice of time step.

The experiments below use synthetic prices and risk-neutral paths.
The [mathematical supplement](../paper/supplement.pdf) gives the assumptions
behind each estimator. The [bibliography](references.md) lists the sources.

## Declared baseline

Both profiles price a one-year call with spot and strike 100, a 2%
continuously compounded rate and zero dividends. Initial and long-run
variance are both 0.04. Mean reversion is 2, the volatility-of-volatility coefficient is
0.5 and the correlation of the Brownian drivers is −0.7. Time is in years.

The Feller ratio of 0.64 makes zero accessible for the variance process.
The Euler simulator retains the raw variance and uses its positive part in
the drift and diffusion coefficients. The figures show the effective
variance. The path file and negative-state diagnostic retain the raw state.

The two configurations are [quick.json](../configs/quick.json) and
[research.json](../configs/research.json). Each run stores its configuration
alongside its output.

| Setting | Quick profile | Research profile |
|---|---:|---:|
| Seed | 20260907 | 20260907 |
| Production paths in each plain/antithetic/control estimate | 8,192 | 65,536 |
| Time steps for estimator comparison | 64 | 256 |
| Control pilot paths in the study | 2,048 | 16,384 |
| Sobol points per independent scramble | 1,024 | 4,096 |
| Independent Sobol scrambles | 8 | 16 |
| Time-convergence grids | 8, 16, 32, 64, 128 | 8, 16, 32, 64, 128, 256, 512 |
| MLMC base steps | 4 | 4 |
| MLMC counts, coarse to fine | 8,192; 4,096; 2,048; 1,024; 512 | 65,536; 32,768; 16,384; 8,192; 4,096; 2,048; 1,024 |
| MLMC finest steps | 64 | 256 |
| Calibration starts | 2 | 4 |
| Calibration evaluation budget per start | 100 | 200 |
| Hedging paths | 2,048 | 8,192 |
| Hedging simulation steps | 128 | 256 |
| Simulation steps between stock trades | 1, 4, 16 | 1, 4, 16, 64 |
| Proportional cost rates | 0; 0.001 | 0; 0.0005; 0.001; 0.002 |

A cost rate of 0.001 is 10 basis points of the traded stock notional. A larger `hedge_every` value means fewer trades. It does not change the underlying simulated path grid in this experiment.

## Experiment 1 — Numerical pricing reference and volatility surface

The pricing code evaluates the call at Gauss–Legendre orders 512 and
1,024. The change measures sensitivity to quadrature order for this call.
An adaptive integral and an independently solved Riccati equation provide
additional checks. The [surface](../research/baseline/volatility_surface.csv)
contains 28 calls at four maturities from three months to two years and
seven strikes from 70 to 130. Each implied volatility reproduces the model
call price in the Black–Scholes formula.

The transform follows [Heston (1993)](https://academic.oup.com/rfs/article-abstract/6/2/327/1574747).
Section 5 of the supplement derives the shifted-contour integral and
Gaussian subtraction using the Fourier approach of [Lewis (2001)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=282110).

## Experiment 2 — Sampling methods at a common time grid

[Estimator results](../research/baseline/estimators.csv) compare plain
Monte Carlo, antithetic sampling, a discounted-stock control variate and
independently scrambled Sobol nets. The contract, parameters and time
grid are common to all four. Each method uses a separate random stream.

Sampling uncertainty concerns the discrete price. For antithetic paths
each observation is a pair mean. For Sobol sampling each observation is
a scramble mean. Section 8 of the supplement states the moment assumptions.
The control uses an extra pilot and Sobol nets require additional setup.
A runtime comparison would require repeated measurements at matched cost.

## Experiment 3 — Time-grid error and coupled multilevel estimators

The [grid experiment](../research/baseline/time_convergence.csv) uses
independent antithetic samples across resolutions. A nonmonotone sequence
of observed errors can result from cancellation of sampling error and
bias. Section 4 of the [methods note](../paper/methods.pdf) isolates the
grid bias analytically in the deterministic-variance case.

The [multilevel experiment](../research/baseline/mlmc_levels.csv) instead
couples fine and coarse paths by summing adjacent Brownian increments.
Each coarse path evolves on its own grid. We measure work by the total
number of fine and coarse steps. Both allocations and the finest level
are fixed in advance. The calculation provides no adaptive error guarantee.
The variance scheme follows [Lord, Koekkoek and van Dijk (2010)](https://papers.tinbergen.nl/06046.pdf).
The telescoping construction follows [Giles (2008)](https://people.maths.ox.ac.uk/gilesm/files/OPRE_2008.pdf).

## Experiment 4 — Synthetic calibration and held-out contracts

The [20 training contracts](../research/baseline/training_quotes.csv) combine
strikes 80, 90, 100, 110 and 120 with maturities of 3, 6, 12 and 24 months.
The [eight holdouts](../research/baseline/holdout_quotes.csv) combine strikes
85, 95, 105 and 115 with maturities of 9 and 18 months. All prices use
the same Heston model, with finer quadrature for generation than fitting.
The holdouts therefore test interpolation under that law.

Bounded least squares uses multiple starts and finite-difference Jacobians.
The output records start costs, failures, active bounds, residuals, numerical
rank and singular values. A small singular value indicates weak local
identification in the chosen coordinates. Rescaling the parameters changes
the condition number. Differencing and quadrature noise can lift the
observed rank near a degenerate limit. [Cui, del Baño Rollin and Germano (2017)](https://arxiv.org/abs/1511.08718)
study the calibration geometry using analytic gradients.

## Experiment 5 — Quote perturbation and parameter stress

Three independent Gaussian perturbations with standard deviation 0.02
currency units produce the [refits](../research/baseline/quote_sensitivity.csv).
We clip each price to its individual call bounds and start from the clean
fit. Clipping alters the noise law and allows violations of joint convexity
or calendar consistency. A warm start can keep the optimizer in one basin.
Three fits give little information about a sampling distribution.

A [separate stress calculation](../research/baseline/model_stress.csv)
reprices strikes 80, 100 and 120 with higher volatility of variance,
weaker negative correlation or double the initial variance. No probabilities
are assigned to those scenarios.

## Experiment 6 — Discrete stock/cash hedging with costs

Both delta policies receive the same Fourier premium and trade on the
same paths. One uses the initial implied volatility throughout. The other
uses the current square root of effective variance. For each policy the
[accounting rules](hedging.md) apply fees at entry, adjustment and exit.
A pathwise comparison keeps the covariance between losses in its
estimated standard error.

Loss is the negative of terminal profit. The tail integral gives fractional
weight to an observation that straddles the boundary, following
[Rockafellar and Uryasev (2002)](https://www.sciencedirect.com/science/article/pii/S0378426602002716).
The simulation uses the pricing measure. Physical loss probabilities require
a separate law. The study omits impact, stochastic funding and dividends.

## Verification strategy

The [test map](theory.md#13-theory-to-code-map) covers analytic limits,
Riccati integration, deterministic shocks, fine/coarse coupling, pairwise
standard errors, cash-flow examples and losses with atoms. The C++ and
Python engines use independent pseudo-random streams. Their comparison
uses both estimates of sampling variance.

## Reproduction and evidence files

Run either profile after installing the package. Choose fresh output directories.

```bash
python -m svlab run --config configs/quick.json --output artifacts/quick-study
python -m svlab verify artifacts/quick-study
python -m svlab run --config configs/research.json --output artifacts/research-study
python -m svlab verify artifacts/research-study
```

The run identifier depends on the configuration and Python and C++ source
hashes. The root seed and named streams isolate each experiment's random
draws. The [manifest](../research/baseline/manifest.json) records the runtime,
package versions and checksums. Verification detects changed files.
Reproduction across libraries, compilers and hardware can require numerical
tolerances.

| Evidence | Purpose |
|---|---|
| `configuration.json` | Exact model and simulation settings |
| `manifest.json` | Source/configuration/artifact SHA-256 hashes and runtime versions |
| `results.json` | Machine-readable numerical results and estimator metadata |
| `report.md` | Human-readable results with embedded figures and interpretation limits |
| `volatility_surface.csv` | Model prices and implied volatilities |
| `estimators.csv` | Estimates, sampling intervals, and sampling-unit counts |
| `time_convergence.csv` | Fixed-grid prices and their sampling error |
| `mlmc_levels.csv` | Coupled level corrections, variances, counts, and work |
| `training_quotes.csv`, `holdout_quotes.csv` | The actual synthetic contracts and quotes |
| `calibration_residuals.csv`, `quote_sensitivity.csv` | Fit and perturbation diagnostics |
| `model_stress.csv` | Declared parameter-stress prices |
| `hedging.csv`, `hedging_pnl.csv` | Aggregate hedging statistics and pathwise terminal P&Ls |
| `sample_paths.csv` | A small interpretable sample with raw variance retained |
| `figures/` | Standalone generated plots |

## Paired fee experiment

The [article](../paper/article.pdf) uses the same fixed implied volatility
and premium as experiment 6. The [replication script](../scripts/hedge_frontier.py)
simulates two named streams with 8,192 independent paths each. It evaluates
each schedule at 0 and 20 basis points to recover the financed fee per
basis point, then verifies squared profit at 7 basis points on every path.
The [coefficient file](../paper/frontier.csv) stores mean squared errors
as polynomials in basis points, in ascending order of degree. Compare
the one-step and four-step policies by subtracting coefficients within
each stream. The [paired estimates](../paper/paired.csv) report uncertainty in the
difference at each fixed fee and in the estimated crossing. The
[fee timing paper](../paper/timing.pdf) considers a separate experiment
in which the execution costs can vary across dates.

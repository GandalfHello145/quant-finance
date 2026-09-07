# Stochastic Volatility Research Lab

**Numerical model risk in Heston pricing, calibration and discrete hedging.**

A connected computational research project in Python and C++20, with full
mathematical derivations, executable notebooks, reproducible simulations and
primary research sources. The central question is how numerical approximation,
sampling uncertainty, quote perturbations and transaction costs change the
conclusions drawn from the same stochastic-volatility model.

**Start with the [executed research report](research/baseline/report.md),
[mathematical theory](docs/theory.md), or [notebooks](notebooks/).**

![Synthetic Heston volatility surface](research/baseline/figures/volatility_surface.svg)

## What the project implements

| Component | Implementation | Evidence |
|---|---|---|
| Analytic pricing | Black–Scholes calls/puts, delta, vega, implied volatility, deterministic-variance limit | Analytic benchmark, parity, finite-difference Greek checks |
| Heston pricing | Stable affine characteristic function; Gaussian-controlled Lewis inversion; fixed and adaptive quadrature | Independent Riccati ODE comparison and quadrature refinement |
| Simulation | Log-stock full-truncation Euler; explicit generators; terminal and full-path modes | Exact constant-variance path identities and moment checks |
| Variance reduction | Antithetic pairs, independent-pilot stock control, independent scrambled Sobol replicates | Standard errors calculated at the correct independent-unit level |
| Multilevel Monte Carlo | Coupled fine/coarse Brownian increments and fixed sample allocations | Telescoping, correction variances, and computational work |
| Calibration | Bounded multistart weighted least squares, held-out contracts, singular-value diagnostics | Synthetic recovery, perturbation study and deliberately deficient quote designs |
| Hedging | Self-financing cash/stock accounting; fixed and instantaneous-volatility delta; optional Heston delta | Complete initial/rebalance/liquidation costs and pathwise P&L |
| Tail risk | Empirical loss VaR and exact quantile-integral expected shortfall | Fractional probability mass at the tail boundary |
| C++20 engine | Standalone Heston antithetic Monte Carlo and JSON CLI | Analytic validation and statistical agreement with Python |
| Research workflow | Strict configs, named random streams, CSV/JSON, vector plots and manifests | Executed baseline and checksums |

The implementation is an original research-software and numerical-reproduction
project. It does not claim a new scientific discovery or observed market
performance. All supplied data are explicitly synthetic.

## Run the complete study

```bash
git clone https://github.com/GandalfHello145/quant-finance.git
cd quant-finance
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m svlab run --config configs/quick.json --output artifacts/quick
python -m svlab verify artifacts/quick
```

On Windows, activate with `.venv\Scripts\activate`. The installed `svlab`
command is equivalent to `python -m svlab`. After installation, the study runs
entirely offline. No API keys or external datasets are needed.

The larger study used for the committed report is:

```bash
python -m svlab run --config configs/research.json --output artifacts/research
python -m svlab verify artifacts/research
```

Use a new output directory for each run. The [research configuration](configs/research.json)
uses 65,536 production paths, 256 pricing steps, convergence grids up to 512
steps, 16 independent Sobol scrambles, seven MLMC levels, and 8,192 shared
hedging paths across 32 policy/cost/frequency combinations. It also fits 20
synthetic training quotes and evaluates eight held-out contracts.

To match the baseline's Python dependency versions, install
`requirements-repro.txt` before `pip install -e . --no-deps`. The baseline
manifest records its interpreter and platform; a seed alone does not guarantee
identical floating-point output on every environment.

## A mathematical through-line

Under the pricing measure, with time measured in years,

```math
\begin{aligned}
dS_t &= (r-q)S_t\,dt + \sqrt{v_t}S_t\,dW_t^S,\\
dv_t &= \kappa(\theta-v_t)\,dt + \xi\sqrt{v_t}\,dW_t^v,\\
d\langle W^S,W^v\rangle_t &= \rho\,dt.
\end{aligned}
```

The theory develops the state space and boundary conditions, applies Itô's
formula to derive the generator and pricing PDE, solves the affine Riccati
system, derives the half-strip pricing integral, and follows the resulting
price into simulation, calibration and discrete hedging.

The baseline has $2\kappa\theta/\xi^2=0.64$, so it deliberately includes an
attainable variance boundary. The continuous variance is nonnegative; the
full-truncation scheme has a raw auxiliary variance that may be negative and
uses its positive part in diffusion coefficients.

For an estimator of the finite-grid payoff $P_h$, the distinction between
sampling uncertainty and numerical bias is explicit:

```math
\begin{aligned}
\mathbb E\bigl[(\widehat P_{h,N}-P)^2\bigr]
&= \frac{\operatorname{Var}(P_h)}{N}
 + \bigl(\mathbb E[P_h]-P\bigr)^2.
\end{aligned}
```

Here $P$ is the continuous-model price and the identity assumes independent
samples with finite variance. Antithetic and randomized-QMC methods require
their own independent sampling units, derived in the documentation. Narrower
sampling intervals do not establish lower discretization bias.

## Executed experiments

1. **Pricing and surface:** Fourier reference, quadrature refinement and a
   three-dimensional implied-volatility surface.
2. **Sampling:** plain MC, antithetic, pilot control and randomized Sobol at a
   common time grid, with method-specific uncertainty.
3. **Discretization and coupling:** time-grid sensitivity and MLMC correction
   means, variances, sample counts and work.
4. **Calibration:** clean recovery, held-out maturities, Jacobian singular
   values and numerical failure diagnostics.
5. **Perturbation and stress:** quote-noise refits and parameter-stress prices.
6. **Hedging:** shared-path policy comparisons with financing, proportional
   fees, full terminal P&L observations and empirical tail risk.

Read the [research protocol](docs/research_design.md) for hypotheses,
experiment settings and interpretation. The [baseline report](research/baseline/report.md)
contains the computed tables and six vector figures. The
[machine-readable results](research/baseline/results.json) and
[manifest](research/baseline/manifest.json) preserve the evidence behind them.

![Hedging experiment](research/baseline/figures/hedging_risk.svg)

## Notebooks

- [01 — Pricing and sampling](notebooks/01_pricing_and_sampling.ipynb): Fourier
  reference, estimator uncertainty and grid sensitivity.
- [02 — Calibration and identifiability](notebooks/02_calibration_and_identifiability.ipynb):
  holdouts, quote perturbations and rank-deficient data.
- [03 — Multilevel and hedging](notebooks/03_multilevel_and_hedging.ipynb):
  telescoping corrections, self-financing strategies and fractional-tail ES.

The notebooks contain executed text outputs and mathematical exercises. Open
with Jupyter after `pip install -e '.[notebooks]'`, or reproduce the supplied
plain-Python cells with `python scripts/execute_notebooks.py`.

## Validation and C++

```bash
python -m unittest discover -s tests -v
make -C cpp all test
./cpp/build/heston_mc --paths 200000 --steps 256 --seed 42
```

Tests check independent numerical methods and accounting identities rather
than relying only on stored outputs. CI runs the Python suite and complete
quick study on Python 3.11–3.13, plus standalone C++ tests.
See [C++ mathematics and build instructions](docs/cpp.md).

## Documentation and sources

- [Mathematical foundations](docs/theory.md): full derivations and
  theory-to-code/test mapping.
- [Hedging accounting and tail risk](docs/hedging.md): cash recursion, residual
  stochastic-volatility risk and exact empirical expected shortfall.
- [Research design](docs/research_design.md): protocol and interpretation.
- [Architecture and reproducibility](docs/architecture.md): modules, runtime,
  random streams, source hashes and numerical limits.
- [Verified primary bibliography](docs/references.md) and
  [BibTeX](docs/references.bib).

Core sources include [Heston (1993)](https://doi.org/10.1093/rfs/6.2.327),
[Lord, Koekkoek and van Dijk (2010)](https://doi.org/10.1080/14697680802392496),
[Giles (2008)](https://doi.org/10.1287/opre.1070.0496),
[Owen (1997)](https://doi.org/10.1137/S0036142994277468), and
[Cui, del Baño Rollin and Germano (2017)](https://doi.org/10.1016/j.ejor.2017.05.018).
The bibliography identifies exactly which methods each source supports.

## Interpretation limits

The study uses risk-neutral synthetic paths and synthetic option quotes.
Physical-measure estimation and real-market validation are separate problems.
Fourier quadrature can require refinement for extreme parameters; passing
no-arbitrage bounds is not a certificate of accuracy. Reported Monte Carlo
intervals exclude discretization bias. MLMC uses fixed allocations and does not
certify an adaptive total-error tolerance. Stock-only deltas do not eliminate
independent variance risk. Trading costs are proportional and omit market
impact and stochastic funding.

Version 2 replaces the earlier Quant Finance Lab implementation and its
`qflab` commands. Previous contents remain accessible in Git history. The
repository URL is retained; the current project is the stochastic-volatility
research study described here.

MIT license. See [LICENSE](LICENSE) and [citation metadata](CITATION.cff).


# Mathematical foundations

The [mathematical supplement](../paper/supplement.pdf) contains the proofs
and a worked cash account. Its numbered sections correspond to the entries
below. The sources are [supplement.tex](../paper/supplement.tex) and
[foundations.tex](../paper/foundations.tex).

The [frequency study](../paper/article.pdf) uses Sections 4, 5 and 7 for the
premium and the simulated paths. The [fee timing study](../paper/timing.pdf)
uses the same financing convention. Sections 1 and 2 of
[Hedging errors and simulation benchmarks](../paper/methods.pdf) derive the
residual variance of a stock hedge and empirical expected shortfall.

## 1. State space, units, and probability measures

The pricing measure fixes the drift and the convention for dividends. See [Heston (1993)](https://academic.oup.com/rfs/article-abstract/6/2/327/1574747).

## 2. The variance boundary and analytic checks

The square-root process can reach zero for the parameters used here. See [Cox, Ingersoll and Ross (1985)](https://www.jstor.org/stable/1911242).

## 3. Generator and pricing equation

The shared Brownian component contributes a mixed derivative to the pricing equation.

## 4. Affine characteristic function

The Riccati equations determine the transform. The choice of complex logarithm matters when evaluating it numerically. See [Albrecher et al.](https://lirias.kuleuven.be/1744129).

## 5. A single half-strip Fourier pricing integral

Fourier inversion on the shifted contour and a Gaussian control give the call premium. See [Lewis (2001)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=282110).

## 6. Deterministic variance and the Black–Scholes limit

Integrated variance gives an analytic call price. Section 4 of the [methods note](../paper/methods.pdf) also derives the finite-grid price and the sign of its bias.

## 7. Log full-truncation Euler simulation

The diffusion coefficients use the positive part of the raw Euler variance. See [Lord, Koekkoek and van Dijk (2010)](https://papers.tinbergen.nl/06046.pdf).

## 8. Sampling uncertainty and discretization error

Proposition 8.1 decomposes mean squared pricing error into sampling variance and squared bias. Sections 8.1–8.3 cover antithetic pairs, the independent pilot and scrambled nets. See [Owen (1997)](https://epubs.siam.org/doi/10.1137/S0036142994277468) and [Owen (2025)](https://arxiv.org/abs/2501.00150).

## 9. Multilevel Monte Carlo at a fixed finest level

Coupling adjacent grids reduces the variance of a correction when fine and coarse payoffs are sufficiently correlated. See [Giles (2008)](https://people.maths.ox.ac.uk/gilesm/files/OPRE_2008.pdf).

## 10. Calibration is an inverse problem

Small singular values of the weighted Jacobian indicate directions of weak local identification. See [Cui, del Baño Rollin and Germano (2017)](https://arxiv.org/abs/1511.08718).

## 11. Discrete self-financing hedging and residual risk

The [accounting example](hedging.md) follows cash from the opening purchase to liquidation. Section 11.1 treats fractional tail mass following [Rockafellar and Uryasev (2002)](https://www.sciencedirect.com/science/article/pii/S0378426602002716).

## 12. Sources of error

The [experimental design](research_design.md) separates grid error, sampling uncertainty, sensitivity to quotes and trading losses.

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

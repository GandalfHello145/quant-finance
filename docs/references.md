# Research sources and method provenance

The [fee timing paper](../paper/timing.pdf) uses recent work on hedging with costs
alongside earlier results on dispersion. The references below describe
the role of each paper. The [BibTeX file](references.bib) includes both studies.

## Fee timing and matched comparisons

- [Cont and Vuletić (2026), *Data-driven hedging with generative models*](https://doi.org/10.1007/s10479-025-06867-3), *Annals of Operations Research* 366, 281–312. Section 2.3 discusses the cross terms caused by putting costs inside a squared loss. The fee timing paper retains those terms and identifies the constraint under which they simplify.
- [Muhle-Karbe, Ruf and Wang (2026), *Benchmarking Deep Hedging*](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7737700), working paper dated 21 November. The fitted benchmark motivates selecting a simple band under a common objective. Our band has one fitted width and a fixed delta target.
- [Arzel and Lehdili (2026), *Bridging Stochastic Control and Deep Hedging*](https://arxiv.org/abs/2603.29994), preprint. The experiments use a projection onto a no-trade interval. All parameters are fixed before evaluation.
- [Chevalier, Hafsi, Ly Vath and Pulido, *Optimal Execution under Liquidity Uncertainty*](https://arxiv.org/abs/2506.11813), preprint revised in 2026. Their execution problem allows a liquidity state to affect decisions. The new comparison conditions on the trades that occurred.

## Mathematical antecedents

- [Bellini, Fadina, Wang and Wei (2022)](https://doi.org/10.1016/j.insmatheco.2022.07.009) relate absolute deviation about the median to inter-Expected Shortfall. The normalized symmetric support in Theorem 2 is this deviation under exposure weights.
- [Ben-Tal and Hochman (1972)](https://doi.org/10.2307/3212616) give bounds on convex expectations with a known mean and absolute deviation. The three-point upper distribution in Theorem 4 is an instance of this construction.
- [Roos, Brekelmans, van Eekelen, den Hertog and van Leeuwaarden (2022)](https://doi.org/10.1016/j.ejor.2021.12.010) study distribution-free tail bounds using related moment information. The present problem minimizes a sum over a common scalar across reporting periods.
- [Massart (1990)](https://doi.org/10.1214/aop/1176990746) gives the empirical distribution inequality used for the simultaneous strict-win curves. The reported standard errors for mean gaps use a separate paired calculation.

## Pricing, simulation and calibration

The earlier numerical study uses the sources below. Its results were generated independently of the fee timing experiments.

| Source | Role in this project | Scope qualification |
|---|---|---|
| Heston (1993) | Risk-neutral stochastic-volatility model and affine characteristic function | European vanilla pricing; no claim that a fitted Heston model is the data-generating process |
| Cox, Ingersoll, and Ross (1985) | Square-root variance-process background | The original paper models interest rates; the same diffusion is used here for variance |
| Albrecher et al. (2007) | Numerical branch issues in Heston transforms | Use a decaying-exponential representation and verify limits; no universal floating-point guarantee |
| Lewis (2001) | Fourier-space option valuation | The exact half-strip identity used here is derived in theory.md directly for the Heston terminal law |
| Lord, Koekkoek, and van Dijk (2010) | Full-truncation variance discretization | Full truncation is implemented; QE and exact Heston simulation are not |
| Giles (2008) | Coupled telescoping estimators and cost allocation | The implementation uses a fixed finest level and caller-specified counts; optimal allocation is derived as design guidance |
| Owen (1997) | Scrambled-net integration theory | No smooth-integrand rate is asserted for the nonsmooth Heston payoff map |
| Owen (2025 preprint) | RQMC error assessment by independent randomizations | Replicate intervals are approximate; pointwise payoffs within a net are dependent |
| Cui, del Baño Rollin, and Germano (2017) | Calibration as nonlinear least squares and sensitivity geometry | The implementation does not reproduce the paper's analytic-gradient calibration algorithm |
| Rockafellar and Uryasev (2002) | Expected shortfall for general loss distributions | Empirical quantile integration includes fractional boundary mass |
| Acerbi and Tasche (2002) | Additional foundations for expected shortfall with discontinuous distributions | Supporting reading; no portfolio-risk optimization is implemented |

## Verified bibliography

1. **Steven L. Heston (1993).** “A Closed-Form Solution for Options with Stochastic Volatility with Applications to Bond and Currency Options.” *The Review of Financial Studies* **6**(2), 327–343. [Publisher record](https://academic.oup.com/rfs/article-abstract/6/2/327/1574747), [university-hosted paper](https://www.ma.imperial.ac.uk/~ajacquie/IC_Num_Methods/IC_Num_Methods_Docs/Literature/Heston.pdf), [DOI](https://doi.org/10.1093/rfs/6.2.327).

2. **John C. Cox, Jonathan E. Ingersoll Jr., and Stephen A. Ross (1985).** “A Theory of the Term Structure of Interest Rates.” *Econometrica* **53**(2), 385–407. [Journal archive](https://www.jstor.org/stable/1911242), [DOI](https://doi.org/10.2307/1911242).

3. **Hansjörg Albrecher, Philipp Mayer, Wim Schoutens, and Jurgen Tistaert (2007).** “The Little Heston Trap.” *Wilmott Magazine*, January, 83–92. [KU Leuven research record, including the 2006 working-paper version](https://lirias.kuleuven.be/1744129), [publisher article page](https://www.wilmott.com/the-little-heston-trap-wilmott-magazine-article-hansjorg-albrecher-philipp-mayer-wim-schoutens-jurgen-tistaert/). The university record dates the working paper to 2006; the bibliography cites the 2007 magazine publication. The publisher page is a later online posting, not the original publication date.

4. **Alan L. Lewis (2001).** “A Simple Option Formula for General Jump-Diffusion and Other Exponential Lévy Processes.” Working paper, September. [Author-submitted research archive](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=282110), [DOI](https://doi.org/10.2139/ssrn.282110). This is a working paper, not a peer-reviewed journal article.

5. **Roger Lord, Remmert Koekkoek, and Dick van Dijk (2010).** “A Comparison of Biased Simulation Schemes for Stochastic Volatility Models.” *Quantitative Finance* **10**(2), 177–194. [Erasmus University publication record](https://pure.eur.nl/en/publications/a-comparison-of-biased-simulation-schemes-for-stochastic-volatili/), [Tinbergen Institute working paper](https://papers.tinbergen.nl/06046.pdf), [DOI](https://doi.org/10.1080/14697680802392496). The linked preprint predates the journal publication.

6. **Michael B. Giles (2008).** “Multilevel Monte Carlo Path Simulation.” *Operations Research* **56**(3), 607–617. [Author-hosted published paper](https://people.maths.ox.ac.uk/gilesm/files/OPRE_2008.pdf), [author's MLMC research page](https://people.maths.ox.ac.uk/gilesm/mlmc.html), [DOI](https://doi.org/10.1287/opre.1070.0496).

7. **Art B. Owen (1997).** “Monte Carlo Variance of Scrambled Net Quadrature.” *SIAM Journal on Numerical Analysis* **34**(5), 1884–1910. [Publisher record](https://epubs.siam.org/doi/10.1137/S0036142994277468), [DOI](https://doi.org/10.1137/S0036142994277468).

8. **Art B. Owen (2025 revision).** “Error Estimation for Quasi-Monte Carlo.” arXiv:2501.00150v3. [Research archive](https://arxiv.org/abs/2501.00150), [paper](https://arxiv.org/pdf/2501.00150). Cited as an arXiv preprint. The archive records the initial submission on 30 December 2024 and the cited revision on 15 July 2025; the identifier begins with 2501 despite the initial December submission.

9. **Yiran Cui, Sebastian del Baño Rollin, and Guido Germano (2017).** “Full and Fast Calibration of the Heston Stochastic Volatility Model.” *European Journal of Operational Research* **263**(2), 625–638. [UCL publication record](https://discovery.ucl.ac.uk/1552816/), [author manuscript](https://www0.cs.ucl.ac.uk/staff/g.germano/papers/EurJOperRes_263_625_2017.pdf), [arXiv version](https://arxiv.org/abs/1511.08718), [DOI](https://doi.org/10.1016/j.ejor.2017.05.018).

10. **R. Tyrrell Rockafellar and Stanislav Uryasev (2002).** “Conditional Value-at-Risk for General Loss Distributions.” *Journal of Banking & Finance* **26**(7), 1443–1471. [Publisher record](https://www.sciencedirect.com/science/article/pii/S0378426602002716), [DOI](https://doi.org/10.1016/S0378-4266(02)00271-6).

11. **Carlo Acerbi and Dirk Tasche (2002).** “On the Coherence of Expected Shortfall.” *Journal of Banking & Finance* **26**(7), 1487–1503. [Author-submitted preprint](https://arxiv.org/abs/cond-mat/0104295), [DOI](https://doi.org/10.1016/S0378-4266(02)00283-2).

## Reading route

Read the [mathematical supplement](../paper/supplement.pdf), Sections 1–6, together with Heston and Lewis for the model-to-price derivation. Then read Sections 7–9 with Lord et al., Giles, and Owen to understand which errors each estimator addresses. Read Section 10 with Cui et al. before interpreting fitted parameters. Finish with [hedging.md](hedging.md) and the general-distribution expected-shortfall papers before comparing hedge-loss tails.

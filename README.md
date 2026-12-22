# Trading costs and the frequency of delta hedging in the Heston model

Bakir Nahi

[Article (PDF)](paper/article.pdf) · [Mathematical supplement (PDF)](paper/supplement.pdf) · [LaTeX source](paper/article.tex) · [Numerical results](research/baseline/report.md)

A call writer can adjust a stock hedge at 256 dates before expiry or at 64.
With no trading costs, the more frequent hedge has the smaller mean squared
error in both simulations. At a fee of 12 basis points the two samples give
opposite rankings. We estimate the fee at which the two schedules are
equally accurate and the sampling uncertainty in that estimate.

## The break-even fee

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="paper/excerpts/comparison-dark.svg">
    <img src="paper/excerpts/comparison-light.svg" alt="The difference in mean squared errors increases with the one-way fee. Sample I crosses zero at 10.92 basis points and sample II at 12.76.">
  </picture>
</p>

*Figure 1.* Mean squared error for 256 trading dates minus that for 64.
The dots mark the two estimates at 12 basis points. A negative difference
favours more frequent trading.

Within each sample the two schedules use the same 8,192 simulated stock
paths. Subtracting the squared errors on each path preserves their
covariance in the standard error calculation.

| Sample | Break-even fee (bp) | Standard error (bp) | Difference in MSE at 12 bp | Standard error of the difference |
|:---|---:|---:|---:|---:|
| I | 10.92 | 1.30 | 0.090 | 0.107 |
| II | 12.76 | 1.26 | −0.067 | 0.113 |

The two fee estimates differ by 1.84 basis points. The estimated standard
error of their difference is 1.81 basis points. Neither simulation resolves
which schedule has the smaller expected squared error at 12 basis points.

[Paired estimates](paper/paired.csv) · [Quadratic coefficients](paper/frontier.csv) · [Simulation code](scripts/hedge_frontier.py)

## Stock dynamics and the hedge

The call expires in one year. The stock price and strike are both 100,
the annual interest rate is 2%, and the stock pays no dividends. Under
the pricing measure the stock price and its instantaneous variance satisfy

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="paper/excerpts/heston-dark.svg">
    <img src="paper/excerpts/heston-light.svg" alt="Heston model. The stock has drift rS and diffusion S√v. The variance has drift κ(θ−v) and diffusion ξ√v. The Brownian drivers have correlation ρ.">
  </picture>
</p>

The Fourier price is 8.33579. Both hedges use the Black–Scholes delta
with the initial implied volatility of 18.5161% held fixed. The writer
pays a fee on the opening purchase, each adjustment and liquidation.

Let *X* denote terminal profit before fees and *D* the terminal cost of
one basis point, including interest. If a change in the fee leaves the
trades unchanged, a fee of *b* basis points reduces profit by *bD* on
each path. Squaring and averaging gives equation (5) of the article.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="paper/excerpts/hedge-dark.svg">
    <img src="paper/excerpts/hedge-light.svg" alt="Mean squared error equals mean X squared minus twice b times mean XD plus b squared times mean D squared. Each mean is taken over n paths.">
  </picture>
</p>

In sample I, nearly half the increase in the difference between the two
schedules at 12 basis points comes from the cross term. Omitting that term
would reverse the ranking. The [cash account](docs/hedging.md) shows how
the cost of each trade accrues to expiry.

## Sampling error and time discretization

The Fourier price *C* refers to continuous time. For a simulation with
time step *h*, let *Pₕ* be the discounted call payoff and *Cₕ* its expectation.
For *N* independent copies with finite variance, Proposition 8.1 of the
[supplement](paper/supplement.pdf) gives

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="paper/excerpts/sampling-dark.svg">
    <img src="paper/excerpts/sampling-light.svg" alt="The mean squared pricing error equals Var(Pₕ) divided by N plus the squared bias (Cₕ − C)². The cross term vanishes because the sample mean has expectation Cₕ.">
  </picture>
</p>

Doubling the path count halves the variance term. The bias term stays
fixed. The [time-step experiment](research/baseline/time_convergence.csv)
varies the grid from 8 to 512 steps. Each independent observation in that
experiment is the mean of an antithetic pair.

## Reproduction

The experiments use synthetic prices and risk-neutral paths. They require
Python 3.11 or later and run offline after installation. From a checkout
of this repository, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m svlab run --config configs/quick.json --output artifacts/quick
python -m svlab verify artifacts/quick
```

On Windows, activate with `.venv\Scripts\activate`. The [full study](configs/research.json)
uses 65,536 pricing paths and 8,192 hedging paths. The [manifest](research/baseline/manifest.json)
records the source and artifact hashes. The Python dependencies for this run
are in [requirements-repro.txt](requirements-repro.txt).

```bash
python -m svlab run --config configs/research.json --output artifacts/research
python -m svlab verify artifacts/research
make frontier
python -m unittest discover -s tests -v
```

`make frontier` reproduces both samples and checks the quadratic against a
separate cash calculation at 7 basis points. `make surface` regenerates the
[1,342 synthetic quotes](research/surface.csv) at monthly maturities.

### Manuscript

`make article` compiles the article and supplement with pdfLaTeX.
The [article](paper/article.tex) is self-contained.
The [supplement](paper/supplement.tex) includes [foundations.tex](paper/foundations.tex).
After editing the theory or financing chapters, run `python scripts/article.py`
with Pandoc 3. Run `make excerpts` with pdfLaTeX and PyMuPDF 1.26.6 to
refresh the equations and figure on this page. `make math-check` checks the
excerpts and compiles the mathematical expressions in the documentation
and notebooks.

### Numerical methods

| Topic | Derivation or experiment |
|---|---|
| Fourier inversion and simulation | [Mathematical foundations](docs/theory.md) · [Pricing and sampling notebook](notebooks/01_pricing_and_sampling.ipynb) |
| Calibration | [Parameter identification notebook](notebooks/02_calibration_and_identifiability.ipynb) · [Quote perturbations](research/baseline/quote_sensitivity.csv) |
| Multilevel Monte Carlo and hedging | [Numerical notebook](notebooks/03_multilevel_and_hedging.ipynb) · [Terminal losses](research/baseline/hedging.csv) |
| Experimental design | [Protocol](docs/research_design.md) · [Implementation](docs/architecture.md) · [C++20 engine](docs/cpp.md) |
| Sources | [Bibliography](docs/references.md) · [BibTeX](docs/references.bib) · [Citation](CITATION.cff) · [MIT licence](LICENSE) |

Install the notebook dependencies with `python -m pip install -e '.[notebooks]'`.
The C++ tests run with `make -C cpp all test`.

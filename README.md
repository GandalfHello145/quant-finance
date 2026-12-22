# Hedge rankings at fixed total trading cost

Bakir Nahi

[Working paper (PDF)](paper/timing.pdf) · [LaTeX source](paper/timing.tex) · [Results and replication](research/timing/) · [References](docs/references.md)

A call writer can adjust a hedge at 256 dates or at 64. Suppose both
accounts pay the same rate on each date and their combined bill stays
fixed. Can a change in **when** fees are high reverse the ranking?

It can. On a four-date example, moving 0.03015 between the two accounts
reverses the ordering of their absolute errors. The paper derives the
exact range of squared-error differences for any pair of trading records.
It then asks how much of that range can be recovered when only periodic
summaries survive.

## What a quarterly record can tell us

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="paper/excerpts/bounds-dark.svg">
    <img src="paper/excerpts/bounds-light.svg" alt="Intervals inferred from 1, 4, 16 and 64 reporting periods each contain the full-record mean gap of minus 0.704. Restricting fees to a constant within each quarter gives plus 0.081.">
  </picture>
</p>

*Figure 1.* A positive gap favours frequent rebalancing. Open circles
hold fees constant within each period. Horizontal lines give the range
of worst-case mean gaps when fees may vary within periods. The filled
dots use the complete trading records.

With quarterly fees the estimated gap is **+0.081**. When only the
records are quarterly, the interval is **−0.764 to −0.524**. The
calculation retains each hedge’s total financed turnover and the total
variation distance between their normalized trade sizes within each
period. The interval measures how much information was lost in aggregation.

[Bounds by reporting period](research/timing/aggregation.csv) · [Algorithm](scripts/aggregation.py) · [Two-date construction](scripts/compression.py) · [Proof and construction, pp. 3–5](paper/timing.pdf#page=3)

## The exact range

Write the two terminal errors under flat fees as *x* and *y*. The gap
is the second squared error minus the first. A common change of at most
*h* basis points on each date gives the interval in Theorem 2.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="paper/excerpts/range-dark.svg">
    <img src="paper/excerpts/range-light.svg" alt="The gap moves in either direction by at most h times the absolute sum of the errors times Gamma. Gamma is the minimum over lambda of the sum of absolute residuals d minus lambda w.">
  </picture>
</p>

The residual compares the difference in the two fee exposures with
their sum, date by date. A weighted median gives the minimizing
multiplier. The proof constructs a fee schedule attaining each endpoint.
The [implementation](scripts/fee_geometry.py) also allows unequal limits
on fee increases and decreases.

## Shifting a periodic hedge

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="paper/excerpts/phase-dark.svg">
    <img src="paper/excerpts/phase-light.svg" alt="On dates 120 to 139 the fixed hedge has a negative spike every fourth date. Averaging over four offsets almost cancels this oscillation.">
  </picture>
</p>

*Figure 2.* Each point measures how a fee change on that date affects
the comparison. The dashed curve averages four possible trading schedules.

In a second experiment the periodic hedge shifts its 63 reviews after
entry by a single random offset of zero to three dates. We fit a common
fee pattern on 16,384 pilot paths for each schedule and evaluate it on
65,536 fresh paths. A final adjustment preserves the combined bill on
each path.

| Decrease in the mean gap per basis point | Fixed dates | Random offset |
|---|---:|---:|
| Pattern fitted on pilot paths | 0.05186 | 0.00442 |
| Worst case chosen after observing each path | 0.21936 | 0.21963 |

The **91.5%** reduction concerns sensitivity to the fitted pattern.
The worst case barely changes. The experiment uses one simulated Heston
option. It provides no estimate of savings on actual trades.

[Paired estimates](research/timing/phase.csv) · [Rates fixed before trading](research/timing/phase_checks.csv) · [Test by date](research/timing/phase_dates.csv) · [Simulation](scripts/phase.py)

## Papers and derivations

- [Hedge rankings at fixed total trading cost](paper/timing.pdf) develops the bounds, proofs and experiments above.
- [Trading costs and the frequency of delta hedging](paper/article.pdf) studies a constant fee. The [earlier study](docs/constant-fees.md) includes the break-even estimates and their uncertainty.
- [Mathematical supplement](paper/supplement.pdf) derives the pricing equation, transform, simulation and financing conventions.
- [Hedging errors and simulation benchmarks](paper/methods.pdf) derives residual variance, tail losses and a signed discretization benchmark.

## Reproduction

The Python experiments use synthetic data. From a checkout with Python 3.11 or later, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
make timing
make test
```

The [replication notes](research/timing/) identify the inputs, random streams
and output columns. The [original numerical study](research/baseline/report.md)
uses a separate [configuration](configs/research.json) and
[dependency list](requirements-repro.txt).

```bash
python -m svlab run --config configs/research.json --output artifacts/research
python -m svlab verify artifacts/research
make frontier
make surface
```

Run `make article` with pdfLaTeX to compile the four papers.
`make excerpts` uses pdfLaTeX and PyMuPDF 1.26.6 to export the equations
and TikZ figures as vector paths for both GitHub themes. `make math-check`
checks the source fingerprints and scans Markdown and notebooks for uncompiled formulas.

## Numerical methods

| Topic | Derivation or experiment |
|---|---|
| Fourier inversion and simulation | [Mathematical foundations](docs/theory.md) · [Pricing and sampling notebook](notebooks/01_pricing_and_sampling.ipynb) |
| Calibration | [Parameter identification notebook](notebooks/02_calibration_and_identifiability.ipynb) · [Quote perturbations](research/baseline/quote_sensitivity.csv) |
| Multilevel Monte Carlo and hedging | [Numerical notebook](notebooks/03_multilevel_and_hedging.ipynb) · [Terminal losses](research/baseline/hedging.csv) |
| Experimental design | [Protocol](docs/research_design.md) · [Implementation](docs/architecture.md) · [C++20 engine](docs/cpp.md) |
| Sources | [Bibliography](docs/references.md) · [BibTeX](docs/references.bib) · [Citation](CITATION.cff) · [MIT licence](LICENSE) |

Install the notebook dependencies with `python -m pip install -e '.[notebooks]'`.
The C++ tests run with `make -C cpp all test`.

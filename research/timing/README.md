# Replication of the fee timing study

These results accompany [Hedge rankings at fixed total trading cost](../../paper/timing.pdf).
Each row of a simulation compares two hedges on the same path. A positive
gap means the first hedge has the smaller squared error. The companion
[constant-fee study](../../docs/constant-fees.md) uses the opposite sign.

## Reproduce the tables

Install the project from the repository root with `python -m pip install -e .`
and run `make timing`. The following commands keep the checked-in files
intact and write a separate replication.

```bash
python -m scripts.timing --output artifacts/replication
python -m scripts.phase --output artifacts/replication
python -m scripts.aggregation --output artifacts/replication
```

Append `--smoke` to each command for a small test. The complete results
used CPython 3.12.16 on x86-64 Linux, NumPy 2.3.5 and SciPy 1.17.0.
The final digits can vary across platforms.

Inputs are the [market parameters](../../configs/research.json) and
[experiment settings](../../configs/timing.json). The latter are
copied to [design.json](design.json). Each stream uses seed 20261222
and a [distinct name](../../src/svlab/provenance.py). Market perturbations
reuse the same draws within an experiment. A batch contains 2,048 paths.

## Initial comparison

[Simulation and accounting](../../scripts/timing.py) use `timing/pilot`
and `timing/test`. The pilot chooses the band half-width minimizing mean
squared error at 12 bp. The periodic comparator buys at entry, adjusts
every fourth date and liquidates at expiry. The test uses 65,536 new paths.
The three panels use 256 steps, 512 steps with the same review opportunities,
and 256 steps with correlation changed from −0.7 to −0.2.

| Data | Interpretation |
|---|---|
| [selection.csv](selection.csv) | Pilot loss for each band width. Width zero rebalances to the full target. |
| [shapes.csv](shapes.csv) | Binary pilot pattern for each candidate and fee, including entry and liquidation. |
| [comparisons.csv](comparisons.csv) | 72 comparisons. The columns `worst` and `best` average pathwise endpoints at 4 bp. The column `stable_win` counts strict wins surviving every admissible change. |
| [curves.csv](curves.csv) | Baseline mean lower endpoint and strict win fraction for each quarter-basis-point increment up to the flat fee. |
| [sensitivity.csv](sensitivity.csv) | Change from baseline of the lower endpoint, with the standard error of paired changes. |
| [aggregation.csv](aggregation.csv) | Figure 1. The columns `lower` and `upper` bound the least favourable gap inferred from partial records. The column `constant` restricts rates within each period. |

The gap is measured in squared currency units. Slopes give a decrease per
basis point. The column `break_even_bp` truncates a negative crossing to
zero. Crossings above the flat fee are extrapolations beyond the allowed
range. Pattern scores are unrestricted by the block choices and repeat
across the three resolutions. The DKW band applies only to strict win
fractions. A sample mean plus or minus one standard error is a precision
summary, not a simultaneous confidence interval.

## Random offset experiment

The first pilot suggested shifting the periodic hedge. This follow-up
uses [new streams](../../scripts/phase.py) named `timing/phase/pilot`
and `timing/phase/test`. We compute all four offsets on each path.
The independent observation is the path after averaging over offsets.

| Data | Interpretation |
|---|---|
| [phase.csv](phase.csv) | Table 2. Each schedule is scored against both pilot patterns and a pathwise stress chosen with hindsight. |
| [phase_dates.csv](phase_dates.csv) | Figure 2 uses dates 120 through 139. All dates enter the projection and score calculations. |
| [phase_checks.csv](phase_checks.csv) | Table 3. The row labelled `original` applies the fixed schedule’s pattern and shift to both schedules. The row labelled `refit` uses each schedule’s own baseline pilot. |

The settled experiment subtracts the realized exposure-weighted average
of the pattern. Rates in the `frozen` columns instead use a single pilot
shift known before trading. The `budget` columns report the resulting
additional pooled charge in terminal currency. It can be nonzero.

## Verifying the bounds

[Weighted quantiles](../../scripts/fee_geometry.py) solve the full record
problem. [Aggregation](../../scripts/aggregation.py) computes the range of
supports over records with fixed period summaries. It scans every knot of
the lower objective because its slope can decrease. The separate
[construction](../../scripts/compression.py) produces two dates per period
at both endpoints. The example below reproduces the one-period example
on page 3 of the paper.

```python
from scripts.compression import extremal_records
from scripts.fee_geometry import asymmetric_support

low, high = extremal_records([[1.0]], [[1.0]], [[0.5]])
for a, b in (low, high):
    print(asymmetric_support(a, b, down=1.0, up=1.0)[0])
```

The values are two thirds and one. Run `make test` to compare the
constructed records with independent linear programs and the range
calculation with exhaustive enumeration. The one-period routine uses the closed form.
If a multi-period lower bound is close to zero relative to turnover,
the program reprices the extremal records to limit cancellation.

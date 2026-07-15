# Data contract

## Core invariant

Let \(P=(P_{t,i})\) denote the price matrix. Before any analysis:

$$
P_{t,i}\in(0,\infty)
$$

for every retained timestamp \(t\) and asset \(i\). The index must be chronological and
unique; columns must be unique. A missing value is a data-quality event, not the number zero.

## Validation

The validator checks:

1. input type is `pandas.DataFrame`;
2. the index can be represented as dates and contains no duplicates;
3. the frame is nonempty and has at least two observations;
4. asset names are unique strings;
5. all retained values are numeric and finite; and
6. all prices are strictly positive.

The missing-value policy is explicit:

- `raise`: reject any missing price;
- `drop`: retain only timestamps complete across the selected universe;
- `forward_fill`: carry an earlier price forward, never a future price backward.

Forward filling can understate volatility and is therefore not the default. No policy fills
leading missing observations.

## Return gaps

If an internal price is missing and the row is not removed, a return must not bridge the gap.
Given values \(P_{t-1}\), missing \(P_t\), and \(P_{t+1}\), the system must not interpret
\(P_{t+1}/P_{t-1}-1\) as a one-period return.

## Dates and calendars

The synthetic source uses business-day timestamps. A provider source retains provider dates
after sorting and de-duplication. The core code does not infer an exchange calendar, because
different assets may have different holidays and session definitions.

Annualisation is always an explicit input, normally \(A=252\) for daily equity data. It is
not inferred from row count.

## Adjustments and corporate actions

Total-return-style analysis generally requires adjusted prices. Raw closes can contain large
mechanical changes from splits or distributions. The selected field is recorded in
configuration. A research run must not change this selection midway.

For the Yahoo adapter, `data.auto_adjust` is an explicit boolean rather than being inferred
from the requested field name. With `auto_adjust: true`, the provider's adjusted series is
requested as `price_column: Close`; with `auto_adjust: false`, `Close` and `Adj Close` retain
their provider-defined meanings. Both values are recorded in run metadata.

Adjusted data available today may incorporate information that was not available in the same
form historically. This is a limitation for point-in-time simulations and must be considered
when interpreting results.

## Synthetic data

The offline generator creates correlated log returns with a persistent hidden volatility
regime. Conditional on regime \(S_t\),

$$
r_t
=
\mu_{S_t}
+
D_{S_t}Lz_t,
\qquad
z_t\sim N(0,I),
$$

where \(LL^{\mathsf T}\) is a correlation matrix and \(D_{S_t}\) is a diagonal volatility
matrix. Prices evolve as

$$
P_{t,i}
=
P_{0,i}\exp\left(\sum_{s=1}^t r_{s,i}\right).
$$

The generator is deterministic for a fixed seed and configuration. It is designed to test
software and methods, not to imitate a particular security or produce evidence of a viable
strategy.

## Online-provider caveats

Convenient public endpoints can change schema, revise observations, rate-limit requests, or
return partial histories. The optional provider adapter therefore:

- is never exercised by the offline CI path;
- validates the returned frame before analysis;
- fails if an explicitly requested asset is absent; and
- does not silently substitute another field or source.

Provider terms and data licenses remain the responsibility of the user.

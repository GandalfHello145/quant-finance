# Architecture

## Purpose

Quant Finance Lab separates data, estimators, decisions, execution, and reporting. This
separation is essential in financial research because an apparently small timing ambiguity
can turn a valid historical experiment into a look-ahead-biased one.

The default architecture is a batch research pipeline:

```mermaid
flowchart TD
    A["Source adapter"] --> B["Data contract"]
    B --> C["Returns and features"]
    C --> D["Statistical models"]
    C --> E["Risk estimators"]
    D --> F["Signals"]
    E --> G["Position sizing"]
    F --> H["Backtest"]
    G --> H
    H --> I["Artifacts and report"]
```

## Component boundaries

| Component | Receives | Produces | Must not do |
|---|---|---|---|
| Data source | request/configuration | price frame | train models |
| Validator | untrusted frame | contract-compliant frame | silently repair invalid prices |
| Feature builder | historical values | causal feature frame | read future observations |
| Model | train features/labels | forecasts | convert forecasts to fills |
| Optimiser | means/covariance/constraints | target weights | pretend targets were executed |
| Strategy | observations/forecasts | target weights | calculate performance |
| Backtester | returns/targets/cost model | accounting result | refit a predictive model |
| Reporter | immutable results | files and figures | change calculations |

## Internal price representation

The core analytical representation is a wide `pandas.DataFrame`:

- index: unique, monotone increasing `DatetimeIndex`;
- columns: unique asset identifiers;
- values: finite, strictly positive adjusted prices.

Source adapters may receive long-form OHLCV data. They must select and document the price
field before returning the core representation. Adjusted and unadjusted prices are never
combined implicitly.

## Dependency direction

Low-level modules do not import orchestration code:

```text
exceptions / configuration / reproducibility
                    ↓
data → features → analytics / risk / models / optimisation / inference
                    ↓
          strategies / backtesting
                    ↓
       reporting / dashboard / pipelines / CLI
```

Optional providers, PyTorch, Streamlit, and Plotly are imported lazily. Installing the core
package must remain sufficient for the offline research run and artifact verification.

## Temporal convention

The default daily convention is:

```text
close at t is observed
        ↓
features and targets are updated
        ↓
model/strategy decides after close t
        ↓
target is shifted by at least one bar
        ↓
position earns return at t+1
```

This convention is centralized in the backtesting engine. Strategy implementations return
desired targets, not already-shifted realized holdings.

The symbols used for targets, pre-trade weights, and post-trade weights are defined in the
[notation guide](math_notation.md). The exact event order and accounting identities are given
in [Backtesting methodology](backtesting.md).

## Error policy

Expected failures at orchestration and data boundaries use the project exception hierarchy:

- `ConfigurationError` for inconsistent YAML;
- `DataValidationError` (specifically `PriceDataError`) for invalid market data;
- `OptimizationError` for solver failures after configuration validation; and
- ordinary `ImportError` for uninstalled optional features.

Low-level numerical functions use standard `ValueError` for invalid shapes, parameters, or
insufficient observations. Numerical functions reject invalid parameters rather than clipping
them silently.

## Extending the project

A new estimator should:

1. accept ordinary NumPy/pandas objects and explicit parameters;
2. validate shapes, indices, units, and probability ranges;
3. state the sign and annualisation convention;
4. return a structured result where more than one number is meaningful;
5. accept an explicit random generator for simulation;
6. have at least one hand-computed unit test; and
7. document timing assumptions when used in a strategy.

A new source adapter should return the same validated wide-price contract. Network-dependent
tests belong in a separate opt-in workflow, never in the deterministic core suite.

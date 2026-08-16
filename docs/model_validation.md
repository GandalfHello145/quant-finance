# Model validation

## Validation hierarchy

Model evaluation has three distinct layers:

1. **Numerical validation** — does the implementation compute its stated estimator?
2. **Statistical validation** — does it predict held-out observations better than baselines?
3. **Economic validation** — do lagged, constrained, cost-adjusted decisions have useful
   characteristics?

A model can pass the first layer and fail the other two.

## Chronological walk-forward folds

Given ordered sample positions $0,\ldots,n-1$, a fold contains:

```text
training observations | purge p | gap g | test observations
```

If the test block begins at position $k_0$, the nominal training positions satisfy

```math
i<k_0-g-p.
```

When exact label-end times $e_i$ are supplied and the first test sample has timestamp
$\tau_{k_0}$, a training observation must also satisfy

```math
e_i<\tau_{k_0}.
```

The inequality is strict because a label ending at the first test decision time already uses
that boundary observation. Expanding validation retains all eligible history; rolling
validation retains only a fixed trailing window. Test blocks do not overlap.

## Fold-local preprocessing

For each outer fold:

1. select the eligible training rows;
2. fit missing-value handling on those rows;
3. fit scaling on those rows;
4. fit the estimator;
5. apply the frozen transforms to the test rows; and
6. store only test predictions.

No mean, variance, feature selection, PCA direction, class threshold, or calibration parameter
may be estimated from outer-test data.

## Baselines

The default regression configuration includes a constant historical-mean or zero-return
forecast and a regularized linear model. The default classification configuration includes
class-prior and logistic baselines. Custom `model.models` lists may omit them, so reports from
custom runs must state their selected comparison set.

A neural network is not considered useful because it improves training loss. It must be
compared out of sample against naive and linear models under the same folds.

## Metrics

Regression reports at least:

- mean absolute error;
- root mean squared error;
- Pearson correlation;
- directional accuracy; and
- fold count and out-of-sample observation count.

Classification reports:

- balanced accuracy;
- log loss when probabilities are available;
- Brier score;
- ROC-AUC when both classes are present; and
- confusion counts.

Economic evaluation is separate and includes total return, annualized volatility, Sharpe,
Sortino, maximum drawdown, turnover, and total costs.

The core economic backtest uses the model named in `model.backtest_model`, declared before
the stitched outer-fold scores are inspected. The other model rows are comparisons, not a
selection rule. Selecting the best row would require a nested validation layer or a new,
untouched evaluation period. A one-period label is economically mapped only with a one-period
execution lag; incompatible lags fail configuration validation.

## Leakage tests

### Prefix invariance

Build features from a prefix ending at $T$, append arbitrary future observations, recompute,
and verify that all rows through $T$ are unchanged.

### Future-shock test

Add an extreme future price movement and verify that earlier features, predictions, targets,
positions, and equity remain unchanged.

### Scaler isolation

Create a test fold with a dramatically shifted mean. The scaler fitted in the training fold
must retain the training mean.

### Label overlap

For every fold, assert that the maximum training label-end timestamp is strictly earlier than
the first test decision timestamp after the configured gap.

## Multiple testing

Trying many universes, features, horizons, models, seeds, and cost assumptions increases the
best observed score even if no model has genuine predictive power. A serious report records
the search process and treats the final test period as spent after it has informed a decision.

The configured research pipeline now aligns every strategy to one common evaluation window,
uses stationary-bootstrap percentile intervals for selected performance statistics, and runs
White's Reality Check on the complete paired candidate-minus-benchmark return matrix. The
bootstrap uses one shared time-index path across strategy columns and recenters the maximum
statistic under the joint null.

These safeguards cover only the strategies declared in the current run. They do not recover an
unrecorded number of earlier trials. Hansen's SPA test, the deflated Sharpe ratio, and the
probability of backtest overfitting are not currently implemented. See
[Research inference](research_inference.md) for the exact hypotheses and primary sources.

## Deep-learning validation

The optional sequence models:

- build windows ending at the current sample;
- never cross an asset boundary;
- use chronological validation for early stopping;
- reserve a later chronological test partition for final example metrics;
- fit normalization only on eligible training rows;
- restore the best validation state;
- clip gradients;
- record seeds and device; and
- expose a deterministic CPU path where supported.

GPU determinism depends on hardware and library versions. The project does not claim bitwise
identity across different accelerators.

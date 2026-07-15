"""Compare naive, linear, and tree forecasts on untouched chronological folds."""

import pandas as pd
from qf_lab.data import generate_synthetic_prices
from qf_lab.features import build_return_prediction_dataset
from qf_lab.models import (
    PurgedWalkForwardSplit,
    make_model,
    regression_metrics,
    walk_forward_predictions,
)

prices = generate_synthetic_prices(symbols=("ALPHA",), periods=1000, seed=19)
dataset = build_return_prediction_dataset(
    prices,
    horizon=1,
    lags=(1, 2, 5, 10, 21),
    rolling_windows=(10, 21, 63),
)
splitter = PurgedWalkForwardSplit(
    min_train_size=252,
    test_size=42,
    step_size=42,
    gap=1,
    purge=1,
    expanding=True,
)

rows = []
for name in ("naive", "ridge", "random_forest"):
    params = {"n_estimators": 100, "max_depth": 8} if name == "random_forest" else None
    model = make_model(name, task="regression", seed=19, params=params)
    predictions = walk_forward_predictions(
        model,
        dataset.features,
        dataset.targets.iloc[:, 0],
        splitter,
    )
    metrics = dict(
        regression_metrics(
            predictions["actual"].to_numpy(),
            predictions["prediction"].to_numpy(),
        )
    )
    metrics.update(model=name, observations=len(predictions))
    rows.append(metrics)

print(pd.DataFrame(rows).set_index("model").round(6))

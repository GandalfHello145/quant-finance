"""End-to-end construction of leakage-resistant return-prediction data."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from qf_lab.features.engineering import lagged_features, rolling_features, technical_features
from qf_lab.features.returns import compute_returns
from qf_lab.features.targets import (
    SupervisedDataset,
    TargetMethod,
    build_supervised_dataset,
    forward_return_targets,
)


def build_return_prediction_dataset(
    prices: pd.DataFrame,
    *,
    horizon: int = 1,
    target_method: TargetMethod = "log",
    lags: Sequence[int] = (1, 2, 5, 21),
    rolling_windows: Sequence[int] = (5, 21, 63),
    technical_windows: Sequence[int] | None = None,
    include_technical: bool = True,
) -> SupervisedDataset:
    """Build a complete supervised dataset from a validated price frame.

    Every feature at timestamp ``t`` uses data through ``t-1`` at the latest,
    while each target measures the return from ``t`` to ``t+horizon``.
    """

    backward_returns = compute_returns(prices, method="log", drop_missing=False)
    feature_parts = [
        lagged_features(backward_returns, lags=lags),
        rolling_features(
            backward_returns,
            windows=rolling_windows,
            statistics=("mean", "std", "min", "max"),
            information_lag=1,
        ),
    ]
    if include_technical:
        feature_parts.append(
            technical_features(
                prices,
                windows=rolling_windows if technical_windows is None else technical_windows,
                information_lag=1,
            )
        )
    features = pd.concat(feature_parts, axis=1)
    targets = forward_return_targets(
        prices,
        horizon=horizon,
        method=target_method,
        drop_missing=False,
    )
    # ``forward_return_targets`` returns the canonicalized (UTC) index.  Build
    # label intervals from that exact index so naive caller timestamps cannot
    # be silently misaligned during supervised-frame validation.
    label_end_times = targets.index.to_series(index=targets.index).shift(-horizon)
    label_end_times.name = "label_end_time"
    return build_supervised_dataset(
        features,
        targets,
        drop_missing=True,
        label_end_times=label_end_times,
    )

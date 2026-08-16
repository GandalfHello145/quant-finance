"""Forward targets and aligned supervised-learning datasets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from qf_lab.data.validation import validate_price_frame
from qf_lab.features.engineering import validate_feature_frame

TargetMethod = Literal["arithmetic", "log"]


@dataclass(frozen=True, slots=True)
class SupervisedDataset:
    """Time-aligned feature matrix and one or more prediction targets."""

    features: pd.DataFrame
    targets: pd.DataFrame
    label_end_times: pd.Series | None = None

    @property
    def X(self) -> pd.DataFrame:
        """Scikit-learn-style alias for the feature matrix."""

        return self.features

    @property
    def y(self) -> pd.DataFrame:
        """Scikit-learn-style alias for the target matrix."""

        return self.targets

    @property
    def frame(self) -> pd.DataFrame:
        """Return features and targets in one inspection-friendly frame."""

        return pd.concat([self.features, self.targets], axis=1)


def forward_return_targets(
    prices: pd.DataFrame,
    *,
    horizon: int = 1,
    method: TargetMethod = "log",
    drop_missing: bool = False,
) -> pd.DataFrame:
    """Construct the return from ``t`` to ``t + horizon`` at row ``t``."""

    if horizon < 1:
        raise ValueError("horizon must be positive")
    if method not in {"arithmetic", "log"}:
        raise ValueError(f"unsupported target method: {method}")
    canonical = validate_price_frame(prices)
    ratio = canonical.shift(-horizon) / canonical
    targets = ratio - 1.0 if method == "arithmetic" else np.log(ratio)
    targets.columns = pd.Index(
        [f"{column}__target_{method}_return_h{horizon}" for column in canonical.columns]
    )
    if drop_missing:
        targets = targets.dropna(axis=0, how="any")
    return targets


def build_supervised_dataset(
    features: pd.DataFrame,
    targets: pd.DataFrame,
    *,
    drop_missing: bool = True,
    label_end_times: pd.Series | None = None,
) -> SupervisedDataset:
    """Align features and targets by timestamp without imputing either side."""

    canonical_features = validate_feature_frame(features, allow_missing=True)
    canonical_targets = validate_feature_frame(targets, allow_missing=True)
    overlap = set(canonical_features.columns).intersection(canonical_targets.columns)
    if overlap:
        raise ValueError(f"feature and target names overlap: {sorted(overlap)}")
    common_index = canonical_features.index.intersection(canonical_targets.index, sort=False)
    if common_index.empty:
        raise ValueError("features and targets have no timestamps in common")
    aligned_features = canonical_features.loc[common_index]
    aligned_targets = canonical_targets.loc[common_index]
    aligned_label_ends: pd.Series | None = None
    if label_end_times is not None:
        if not isinstance(label_end_times, pd.Series):
            raise TypeError("label_end_times must be a pandas Series")
        if not label_end_times.index.is_unique:
            raise ValueError("label_end_times index must be unique")
        aligned_label_ends = label_end_times.reindex(common_index)
    if drop_missing:
        complete = pd.concat([aligned_features, aligned_targets], axis=1).notna().all(axis=1)
        if aligned_label_ends is not None:
            complete &= aligned_label_ends.notna()
        aligned_features = aligned_features.loc[complete]
        aligned_targets = aligned_targets.loc[complete]
        if aligned_label_ends is not None:
            aligned_label_ends = aligned_label_ends.loc[complete]
    if aligned_features.empty:
        raise ValueError("no complete supervised observations remain after alignment")
    return SupervisedDataset(
        features=aligned_features,
        targets=aligned_targets,
        label_end_times=aligned_label_ends,
    )

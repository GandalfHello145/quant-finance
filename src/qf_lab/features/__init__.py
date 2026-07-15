"""Leakage-resistant transformations for financial time series."""

from qf_lab.features.engineering import (
    RollingStatistic,
    lagged_features,
    rolling_features,
    technical_features,
    validate_feature_frame,
)
from qf_lab.features.pipeline import build_return_prediction_dataset
from qf_lab.features.returns import ReturnMethod, arithmetic_returns, compute_returns, log_returns
from qf_lab.features.targets import (
    SupervisedDataset,
    TargetMethod,
    build_supervised_dataset,
    forward_return_targets,
)

__all__ = [
    "ReturnMethod",
    "RollingStatistic",
    "SupervisedDataset",
    "TargetMethod",
    "arithmetic_returns",
    "build_return_prediction_dataset",
    "build_supervised_dataset",
    "compute_returns",
    "forward_return_targets",
    "lagged_features",
    "log_returns",
    "rolling_features",
    "technical_features",
    "validate_feature_frame",
]

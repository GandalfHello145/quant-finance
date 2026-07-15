"""Prediction metrics with robust handling of degenerate financial samples."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


def _paired_finite(actual: np.ndarray, predicted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    left = np.asarray(actual, dtype=float).reshape(-1)
    right = np.asarray(predicted, dtype=float).reshape(-1)
    if len(left) != len(right):
        raise ValueError("actual and predicted must have equal length")
    finite = np.isfinite(left) & np.isfinite(right)
    if not finite.any():
        raise ValueError("no finite actual/prediction pairs")
    return left[finite], right[finite]


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> Mapping[str, float]:
    """Return scale, correlation, and directional metrics."""

    y, p = _paired_finite(actual, predicted)
    pearson = float(np.corrcoef(y, p)[0, 1]) if np.std(y) > 0 and np.std(p) > 0 else np.nan
    rank = float(spearmanr(y, p).statistic) if len(y) > 1 else np.nan
    return {
        "mae": float(mean_absolute_error(y, p)),
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "r2": float(r2_score(y, p)) if len(y) > 1 else np.nan,
        "pearson": pearson,
        "spearman": rank,
        "directional_accuracy": float(np.mean(np.signbit(y) == np.signbit(p))),
        "n_observations": float(len(y)),
    }


def classification_metrics(actual: np.ndarray, probability: np.ndarray) -> Mapping[str, float]:
    """Evaluate binary-event probabilities rather than hard labels alone."""

    y, p = _paired_finite(actual, probability)
    if not np.isin(y, [0.0, 1.0]).all():
        raise ValueError("classification actual values must be binary")
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    predicted_class = (p >= 0.5).astype(int)
    actual_class = y.astype(int)
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan
    return {
        "accuracy": float(accuracy_score(y, predicted_class)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted_class)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "roc_auc": auc,
        "true_positive": float(np.sum((actual_class == 1) & (predicted_class == 1))),
        "true_negative": float(np.sum((actual_class == 0) & (predicted_class == 0))),
        "false_positive": float(np.sum((actual_class == 0) & (predicted_class == 1))),
        "false_negative": float(np.sum((actual_class == 1) & (predicted_class == 0))),
        "n_observations": float(len(y)),
    }


__all__ = ["classification_metrics", "regression_metrics"]

"""Descriptive statistics with explicit finite-sample conventions."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats


def _finite_vector(values: Any, *, name: str = "values") -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.size == 0:
        raise ValueError(f"{name} must contain at least one observation")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def descriptive_statistics(values: Any, *, ddof: int = 1) -> dict[str, float | int]:
    """Return standard sample statistics for a one-dimensional series.

    Skewness is the bias-corrected Fisher-Pearson coefficient.  Kurtosis is excess
    kurtosis, so a Gaussian population has value zero.  Statistics that cannot be
    estimated from the available sample are returned as ``nan``.
    """

    x = _finite_vector(values)
    standard_deviation = float("nan") if ddof < 0 or ddof >= x.size else float(np.std(x, ddof=ddof))
    skewness = float(stats.skew(x, bias=False)) if x.size >= 3 else float("nan")
    excess_kurtosis = (
        float(stats.kurtosis(x, fisher=True, bias=False)) if x.size >= 4 else float("nan")
    )
    return {
        "count": int(x.size),
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "standard_deviation": standard_deviation,
        "minimum": float(np.min(x)),
        "maximum": float(np.max(x)),
        "skewness": skewness,
        "excess_kurtosis": excess_kurtosis,
    }

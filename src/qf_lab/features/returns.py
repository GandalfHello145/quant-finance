"""Return transformations with explicit mathematical conventions."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from qf_lab.data.validation import validate_price_frame

ReturnMethod = Literal["arithmetic", "log"]


def compute_returns(
    prices: pd.DataFrame,
    *,
    method: ReturnMethod = "log",
    periods: int = 1,
    drop_missing: bool = True,
) -> pd.DataFrame:
    """Compute backward-looking arithmetic or logarithmic returns.

    At timestamp ``t`` and lag ``k``, arithmetic returns are
    ``P[t] / P[t-k] - 1`` and log returns are ``log(P[t] / P[t-k])``.
    Consequently this transformation never uses an observation after ``t``.
    """

    if periods < 1:
        raise ValueError("periods must be positive")
    if method not in {"arithmetic", "log"}:
        raise ValueError(f"unsupported return method: {method}")
    canonical = validate_price_frame(prices)
    ratio = canonical / canonical.shift(periods)
    result = ratio - 1.0 if method == "arithmetic" else np.log(ratio)
    result.columns = pd.Index([str(column) for column in canonical.columns])
    result.index.name = canonical.index.name
    if drop_missing:
        result = result.dropna(axis=0, how="any")
    return result


def arithmetic_returns(
    prices: pd.DataFrame,
    *,
    periods: int = 1,
    drop_missing: bool = True,
) -> pd.DataFrame:
    """Return ``P[t] / P[t-periods] - 1`` for each asset."""

    return compute_returns(
        prices,
        method="arithmetic",
        periods=periods,
        drop_missing=drop_missing,
    )


def log_returns(
    prices: pd.DataFrame,
    *,
    periods: int = 1,
    drop_missing: bool = True,
) -> pd.DataFrame:
    """Return ``log(P[t] / P[t-periods])`` for each asset."""

    return compute_returns(prices, method="log", periods=periods, drop_missing=drop_missing)

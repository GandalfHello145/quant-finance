"""Finite-sample summaries of terminal hedge profit and loss.

Loss is defined as minus profit. VaR uses the left-continuous empirical
quantile convention, and expected shortfall averages exactly the worst
``1 - confidence`` probability mass, including a fractional boundary atom.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike


def empirical_var_es(
    losses: ArrayLike, confidence: float = 0.95
) -> tuple[float, float]:
    """Return empirical loss VaR and expected shortfall.

    Each observation has probability ``1 / n``. If ``(1-alpha) * n``
    is not integral, only the required fraction of the boundary observation
    enters ES. Thus even a one-observation sample is well-defined. Values
    can be negative if every outcome is a profit; no floor at zero is used.
    """
    values = np.asarray(losses, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("losses must be a nonempty one-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("losses must contain only finite values")
    if not np.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be strictly between zero and one")

    ordered = np.sort(values)
    n = ordered.size
    # For the empirical CDF F_n, q_alpha = inf{x : F_n(x) >= alpha}.
    # Avoid moving to the next atom when an intended integer such as
    # 100 * 0.07 is represented as 7.000000000000001.
    quantile_count = confidence * n
    nearest_quantile = round(quantile_count)
    if math.isclose(
        quantile_count, nearest_quantile, rel_tol=0.0,
        abs_tol=8.0 * np.finfo(float).eps * n,
    ):
        quantile_count = float(nearest_quantile)
    var_index = min(n - 1, max(0, math.ceil(quantile_count) - 1))
    value_at_risk = float(ordered[var_index])

    tail_count = (1.0 - confidence) * n
    # Decimal confidence levels may put an intended integer just below it.
    # Snap only at floating-point roundoff scale, not statistical tolerance.
    nearest = round(tail_count)
    if nearest >= 1 and math.isclose(
        tail_count, nearest, rel_tol=0.0,
        abs_tol=8.0 * np.finfo(float).eps * n,
    ):
        tail_count = float(nearest)
    full_count = int(math.floor(tail_count))
    fraction = tail_count - full_count
    descending = ordered[::-1]
    tail_sum = float(np.sum(descending[:full_count], dtype=np.float64))
    if fraction > 0.0:
        tail_sum += fraction * float(descending[full_count])
    expected_shortfall = tail_sum / tail_count
    return value_at_risk, float(expected_shortfall)


def risk_summary(pnl: ArrayLike, confidence: float = 0.95) -> dict[str, float | int]:
    """Summarize terminal P&L using JSON-serializable Python scalars.

    ``std`` is the sample standard deviation (zero for a singleton), while
    ``rmse`` is sqrt(mean(P&L**2)). Displayed P&L quantiles interpolate
    linearly; VaR and ES instead use the empirical distribution itself.
    ``mean_standard_error`` assumes independent paths. Antithetic samples
    and shared factors require a dependence-aware standard-error estimate.
    """
    values = np.asarray(pnl, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("pnl must be a nonempty one-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("pnl must contain only finite values")
    var, es = empirical_var_es(-values, confidence)
    std = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
    quantiles = np.quantile(values, [0.01, 0.05, 0.5, 0.95, 0.99])
    return {
        "n_paths": int(values.size),
        "mean": float(np.mean(values)),
        "std": std,
        "mean_standard_error": std / math.sqrt(values.size),
        "rmse": float(np.sqrt(np.mean(np.square(values)))),
        "q01": float(quantiles[0]),
        "q05": float(quantiles[1]),
        "median": float(quantiles[2]),
        "q95": float(quantiles[3]),
        "q99": float(quantiles[4]),
        "loss_probability": float(np.mean(values < 0.0)),
        "confidence": float(confidence),
        "value_at_risk": var,
        "expected_shortfall": es,
    }

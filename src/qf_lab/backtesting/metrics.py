"""Financial performance metrics for out-of-sample return streams."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


def performance_metrics(
    returns: pd.Series | np.ndarray,
    *,
    periods_per_year: int = 252,
    annual_risk_free_rate: float = 0.0,
) -> Mapping[str, float]:
    """Compute compounded, risk-adjusted, and drawdown statistics.

    Annual return is geometric.  Sharpe and Sortino use the periodic equivalent
    of the supplied annual risk-free rate.
    """

    values = np.asarray(returns, dtype=float).reshape(-1)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        raise ValueError("returns must contain at least one finite value")
    if periods_per_year <= 0 or annual_risk_free_rate <= -1.0:
        raise ValueError("invalid annualisation inputs")
    if np.any(values <= -1.0):
        raise ValueError("period returns cannot be less than or equal to -100%")

    wealth: np.ndarray = np.concatenate((np.array([1.0], dtype=float), np.cumprod(1.0 + values)))
    total_return = float(wealth[-1] - 1.0)
    annual_return = float(wealth[-1] ** (periods_per_year / len(values)) - 1.0)
    annual_volatility = (
        float(np.std(values, ddof=1) * np.sqrt(periods_per_year)) if len(values) > 1 else np.nan
    )
    periodic_rf = (1.0 + annual_risk_free_rate) ** (1.0 / periods_per_year) - 1.0
    excess = values - periodic_rf
    excess_std = float(np.std(excess, ddof=1)) if len(excess) > 1 else np.nan
    sharpe = (
        float(np.mean(excess) / excess_std * np.sqrt(periods_per_year))
        if np.isfinite(excess_std) and excess_std > 0.0
        else np.nan
    )
    downside_deviation = float(np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2)))
    sortino = (
        float(np.mean(excess) / downside_deviation * np.sqrt(periods_per_year))
        if downside_deviation > np.finfo(float).eps
        else np.nan
    )
    running_peak = np.maximum.accumulate(wealth)
    drawdowns = wealth / running_peak - 1.0
    maximum_drawdown = float(np.min(drawdowns))
    calmar = float(annual_return / abs(maximum_drawdown)) if maximum_drawdown < 0.0 else np.nan
    return {
        "total_return": total_return,
        "annual_return": annual_return,
        "annual_volatility": annual_volatility,
        "sharpe": sharpe,
        "sortino": sortino,
        "maximum_drawdown": maximum_drawdown,
        "calmar": calmar,
        "hit_rate": float(np.mean(values > 0.0)),
        "n_periods": float(len(values)),
    }


__all__ = ["performance_metrics"]

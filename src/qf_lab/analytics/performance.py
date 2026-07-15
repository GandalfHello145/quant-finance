"""Portfolio-performance measures under documented return conventions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def _returns(values: Any, *, name: str = "returns") -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.ndim != 1 or result.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional series")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    if np.any(result < -1.0):
        raise ValueError("simple returns cannot be less than -1")
    return result


def _positive_frequency(periods_per_year: float) -> float:
    frequency = float(periods_per_year)
    if not np.isfinite(frequency) or frequency <= 0.0:
        raise ValueError("periods_per_year must be finite and positive")
    return frequency


def _periodic_benchmark(value: Any, n: int, *, name: str) -> np.ndarray:
    benchmark = np.asarray(value, dtype=float)
    if benchmark.ndim == 0:
        benchmark = np.full(n, float(benchmark))
    if benchmark.shape != (n,) or not np.all(np.isfinite(benchmark)):
        raise ValueError(f"{name} must be a finite scalar or have the same length as returns")
    return benchmark


def wealth_index(returns: Any, *, initial_wealth: float = 1.0) -> np.ndarray:
    """Compute ``W_t = W_0 product_{s<=t} (1 + R_s)``."""

    r = _returns(returns)
    if not np.isfinite(initial_wealth) or initial_wealth <= 0.0:
        raise ValueError("initial_wealth must be finite and positive")
    return float(initial_wealth) * np.cumprod(1.0 + r)


def annualized_return(returns: Any, *, periods_per_year: float) -> float:
    """Geometrically annualise a series of simple periodic returns."""

    r = _returns(returns)
    frequency = _positive_frequency(periods_per_year)
    terminal_growth = float(np.prod(1.0 + r))
    if terminal_growth == 0.0:
        return -1.0
    return float(terminal_growth ** (frequency / r.size) - 1.0)


def annualized_volatility(returns: Any, *, periods_per_year: float, ddof: int = 1) -> float:
    """Annualise sample volatility by square-root-of-time scaling."""

    r = _returns(returns)
    frequency = _positive_frequency(periods_per_year)
    if ddof < 0 or ddof >= r.size:
        return float("nan")
    return float(np.std(r, ddof=ddof) * np.sqrt(frequency))


def sharpe_ratio(
    returns: Any,
    *,
    risk_free: Any = 0.0,
    periods_per_year: float,
    ddof: int = 1,
) -> float:
    """Annualised arithmetic Sharpe ratio of periodic excess returns."""

    r = _returns(returns)
    frequency = _positive_frequency(periods_per_year)
    excess = r - _periodic_benchmark(risk_free, r.size, name="risk_free")
    if ddof < 0 or ddof >= excess.size:
        return float("nan")
    volatility = float(np.std(excess, ddof=ddof))
    if volatility <= np.finfo(float).eps:
        return float("nan")
    return float(np.sqrt(frequency) * np.mean(excess) / volatility)


def sortino_ratio(
    returns: Any,
    *,
    target_return: Any = 0.0,
    periods_per_year: float,
) -> float:
    """Annualised Sortino ratio using lower partial moment of order two.

    The downside deviation is ``sqrt(mean(min(R_t - target_t, 0)^2))``; the
    denominator therefore includes all periods, not only downside observations.
    """

    r = _returns(returns)
    frequency = _positive_frequency(periods_per_year)
    target = _periodic_benchmark(target_return, r.size, name="target_return")
    excess = r - target
    downside_deviation = float(np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2)))
    if downside_deviation <= np.finfo(float).eps:
        return float("nan")
    return float(np.sqrt(frequency) * np.mean(excess) / downside_deviation)


def drawdown_series(returns: Any, *, initial_wealth: float = 1.0) -> np.ndarray:
    """Return the fractional drawdown from the running wealth maximum."""

    wealth = wealth_index(returns, initial_wealth=initial_wealth)
    wealth_with_origin: np.ndarray = np.concatenate(
        (np.array([float(initial_wealth)], dtype=float), wealth)
    )
    running_maximum = np.maximum.accumulate(wealth_with_origin)[1:]
    return wealth / running_maximum - 1.0


def maximum_drawdown(returns: Any) -> float:
    """Return maximum drawdown as a non-positive number."""

    return float(np.min(drawdown_series(returns)))


def calmar_ratio(returns: Any, *, periods_per_year: float) -> float:
    annual_return = annualized_return(returns, periods_per_year=periods_per_year)
    maximum_loss = abs(maximum_drawdown(returns))
    if maximum_loss <= np.finfo(float).eps:
        return float("nan")
    return float(annual_return / maximum_loss)


def tracking_error(
    returns: Any,
    benchmark_returns: Any,
    *,
    periods_per_year: float,
    ddof: int = 1,
) -> float:
    r = _returns(returns)
    benchmark = _periodic_benchmark(benchmark_returns, r.size, name="benchmark_returns")
    frequency = _positive_frequency(periods_per_year)
    if ddof < 0 or ddof >= r.size:
        return float("nan")
    return float(np.std(r - benchmark, ddof=ddof) * np.sqrt(frequency))


def information_ratio(
    returns: Any,
    benchmark_returns: Any,
    *,
    periods_per_year: float,
    ddof: int = 1,
) -> float:
    r = _returns(returns)
    benchmark = _periodic_benchmark(benchmark_returns, r.size, name="benchmark_returns")
    active = r - benchmark
    error = tracking_error(r, benchmark, periods_per_year=periods_per_year, ddof=ddof)
    if not np.isfinite(error) or error <= np.finfo(float).eps:
        return float("nan")
    return float(np.mean(active) * periods_per_year / error)


@dataclass(frozen=True)
class PerformanceSummary:
    """A compact, serialisable collection of core performance statistics."""

    total_return: float
    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    maximum_drawdown: float
    calmar_ratio: float
    hit_rate: float


def performance_summary(
    returns: Any,
    *,
    periods_per_year: float,
    risk_free: Any = 0.0,
    target_return: Any = 0.0,
) -> PerformanceSummary:
    r = _returns(returns)
    return PerformanceSummary(
        total_return=float(np.prod(1.0 + r) - 1.0),
        annualized_return=annualized_return(r, periods_per_year=periods_per_year),
        annualized_volatility=annualized_volatility(r, periods_per_year=periods_per_year),
        sharpe_ratio=sharpe_ratio(r, risk_free=risk_free, periods_per_year=periods_per_year),
        sortino_ratio=sortino_ratio(
            r, target_return=target_return, periods_per_year=periods_per_year
        ),
        maximum_drawdown=maximum_drawdown(r),
        calmar_ratio=calmar_ratio(r, periods_per_year=periods_per_year),
        hit_rate=float(np.mean(r > 0.0)),
    )

"""Statistical coverage tests for out-of-sample VaR forecasts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats
from scipy.special import xlogy


@dataclass(frozen=True)
class CoverageTestResult:
    statistic: float
    p_value: float
    degrees_of_freedom: int


@dataclass(frozen=True)
class VaRBacktestResult:
    observations: int
    violations: int
    expected_violations: float
    violation_rate: float
    kupiec: CoverageTestResult
    christoffersen_independence: CoverageTestResult
    conditional_coverage: CoverageTestResult


def _indicator(values: Any) -> np.ndarray:
    indicator = np.asarray(values)
    if indicator.ndim != 1 or indicator.size == 0:
        raise ValueError("violations must be a non-empty vector")
    if not np.all(np.isin(indicator, [0, 1, False, True])):
        raise ValueError("violations must contain only zero and one")
    return indicator.astype(int)


def _bernoulli_log_likelihood(successes: int, trials: int, probability: float) -> float:
    if trials == 0:
        return 0.0
    return float(xlogy(successes, probability) + xlogy(trials - successes, 1.0 - probability))


def kupiec_coverage_test(violations: Any, *, confidence: float = 0.95) -> CoverageTestResult:
    """Kupiec likelihood-ratio test of unconditional exception coverage."""

    indicator = _indicator(violations)
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    n = indicator.size
    x = int(np.sum(indicator))
    null_probability = 1.0 - confidence
    maximum_likelihood_probability = x / n
    null_log_likelihood = _bernoulli_log_likelihood(x, n, null_probability)
    fitted_log_likelihood = _bernoulli_log_likelihood(x, n, maximum_likelihood_probability)
    statistic = max(0.0, -2.0 * (null_log_likelihood - fitted_log_likelihood))
    return CoverageTestResult(
        statistic=float(statistic),
        p_value=float(stats.chi2.sf(statistic, 1)),
        degrees_of_freedom=1,
    )


def christoffersen_independence_test(violations: Any) -> CoverageTestResult:
    """Christoffersen likelihood-ratio test of first-order independence."""

    indicator = _indicator(violations)
    if indicator.size < 2:
        return CoverageTestResult(float("nan"), float("nan"), 1)
    previous = indicator[:-1]
    current = indicator[1:]
    n00 = int(np.sum((previous == 0) & (current == 0)))
    n01 = int(np.sum((previous == 0) & (current == 1)))
    n10 = int(np.sum((previous == 1) & (current == 0)))
    n11 = int(np.sum((previous == 1) & (current == 1)))
    total = n00 + n01 + n10 + n11
    unconditional_probability = (n01 + n11) / total
    null_log_likelihood = _bernoulli_log_likelihood(n01 + n11, total, unconditional_probability)
    p01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    p11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    alternative_log_likelihood = _bernoulli_log_likelihood(n01, n00 + n01, p01)
    alternative_log_likelihood += _bernoulli_log_likelihood(n11, n10 + n11, p11)
    statistic = max(0.0, -2.0 * (null_log_likelihood - alternative_log_likelihood))
    return CoverageTestResult(
        statistic=float(statistic),
        p_value=float(stats.chi2.sf(statistic, 1)),
        degrees_of_freedom=1,
    )


def var_backtest(
    losses: Any,
    value_at_risk: Any,
    *,
    confidence: float = 0.95,
) -> VaRBacktestResult:
    """Backtest forecasts using violations ``1{loss_t > VaR_t}``."""

    loss = np.asarray(losses, dtype=float)
    forecast = np.asarray(value_at_risk, dtype=float)
    if loss.ndim != 1 or loss.size == 0 or not np.all(np.isfinite(loss)):
        raise ValueError("losses must be a finite, non-empty vector")
    if forecast.ndim == 0:
        forecast = np.full(loss.size, float(forecast))
    if forecast.shape != loss.shape or not np.all(np.isfinite(forecast)):
        raise ValueError("value_at_risk must be finite and match losses")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    violations = (loss > forecast).astype(int)
    kupiec = kupiec_coverage_test(violations, confidence=confidence)
    independence = christoffersen_independence_test(violations)
    conditional_statistic = kupiec.statistic + independence.statistic
    conditional = CoverageTestResult(
        statistic=float(conditional_statistic),
        p_value=float(stats.chi2.sf(conditional_statistic, 2)),
        degrees_of_freedom=2,
    )
    count = int(np.sum(violations))
    return VaRBacktestResult(
        observations=loss.size,
        violations=count,
        expected_violations=loss.size * (1.0 - confidence),
        violation_rate=count / loss.size,
        kupiec=kupiec,
        christoffersen_independence=independence,
        conditional_coverage=conditional,
    )

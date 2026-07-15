"""Value at Risk and Expected Shortfall under a positive-loss convention."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class RiskEstimate:
    """A loss-distribution risk estimate.

    ``value_at_risk`` and ``expected_shortfall`` use monetary or return-loss units
    matching the input.  They are not floored at zero: negative VaR is meaningful.
    """

    confidence: float
    value_at_risk: float
    expected_shortfall: float
    loss_mean: float
    loss_volatility: float
    method: str

    @property
    def var(self) -> float:
        """Conventional short alias for ``value_at_risk``."""

        return self.value_at_risk

    @property
    def es(self) -> float:
        """Short alias for ``expected_shortfall``."""

        return self.expected_shortfall


def _confidence(value: float) -> float:
    result = float(value)
    if not np.isfinite(result) or not 0.0 < result < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    return result


def _losses(values: Any) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.ndim != 1 or result.size == 0:
        raise ValueError("losses must be a non-empty one-dimensional series")
    if not np.all(np.isfinite(result)):
        raise ValueError("losses must contain only finite values")
    return result


def historical_var(losses: Any, *, confidence: float = 0.95) -> float:
    """Empirical generalized-inverse quantile ``L_(ceil(n q))``."""

    values = np.sort(_losses(losses))
    q = _confidence(confidence)
    order = min(int(np.ceil(values.size * q)), values.size)
    return float(values[order - 1])


def historical_expected_shortfall(losses: Any, *, confidence: float = 0.95) -> float:
    """Empirical quantile-integral ES with fractional mass at the boundary.

    This implements ``(1-q)^(-1) integral_q^1 VaR_u du``.  Unlike a conditional
    average using ``L >= VaR``, it does not over-count atoms at the empirical VaR.
    """

    values = np.sort(_losses(losses))
    q = _confidence(confidence)
    tail_count = values.size * (1.0 - q)
    full_observations = int(np.floor(tail_count + 1e-14))
    fractional_mass = tail_count - full_observations
    total = float(np.sum(values[-full_observations:])) if full_observations else 0.0
    if fractional_mass > 1e-14:
        boundary_index = values.size - full_observations - 1
        total += fractional_mass * float(values[boundary_index])
    return float(total / tail_count)


def historical_var_es(losses: Any, *, confidence: float = 0.95) -> RiskEstimate:
    values = _losses(losses)
    q = _confidence(confidence)
    volatility = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
    return RiskEstimate(
        confidence=q,
        value_at_risk=historical_var(values, confidence=q),
        expected_shortfall=historical_expected_shortfall(values, confidence=q),
        loss_mean=float(np.mean(values)),
        loss_volatility=volatility,
        method="historical",
    )


def gaussian_var_es(
    mean_loss: float,
    loss_volatility: float,
    *,
    confidence: float = 0.95,
) -> RiskEstimate:
    """Analytic risk for ``L ~ Normal(mean_loss, loss_volatility^2)``."""

    q = _confidence(confidence)
    mean = float(mean_loss)
    volatility = float(loss_volatility)
    if not np.isfinite(mean):
        raise ValueError("mean_loss must be finite")
    if not np.isfinite(volatility) or volatility < 0.0:
        raise ValueError("loss_volatility must be finite and non-negative")
    quantile = float(stats.norm.ppf(q))
    value_at_risk = mean + volatility * quantile
    expected_shortfall = mean + volatility * float(stats.norm.pdf(quantile)) / (1.0 - q)
    return RiskEstimate(
        confidence=q,
        value_at_risk=float(value_at_risk),
        expected_shortfall=float(expected_shortfall),
        loss_mean=mean,
        loss_volatility=volatility,
        method="gaussian",
    )


def portfolio_gaussian_var_es(
    weights: Any,
    mean_returns: Any,
    covariance: Any,
    *,
    confidence: float = 0.95,
    portfolio_value: float = 1.0,
) -> RiskEstimate:
    """Gaussian risk for loss ``L=-V w'R``."""

    w = np.asarray(weights, dtype=float)
    mean = np.asarray(mean_returns, dtype=float)
    cov = np.asarray(covariance, dtype=float)
    if w.ndim != 1 or mean.shape != w.shape:
        raise ValueError("weights and mean_returns must be vectors of equal length")
    if cov.shape != (w.size, w.size):
        raise ValueError("covariance has an invalid shape")
    if not np.all(np.isfinite(w)) or not np.all(np.isfinite(mean)) or not np.all(np.isfinite(cov)):
        raise ValueError("portfolio inputs must be finite")
    if not np.isfinite(portfolio_value) or portfolio_value <= 0.0:
        raise ValueError("portfolio_value must be finite and positive")
    cov = 0.5 * (cov + cov.T)
    if np.min(np.linalg.eigvalsh(cov)) < -1e-10:
        raise ValueError("covariance must be positive semidefinite")
    variance = float(w @ cov @ w)
    if variance < -1e-12:
        raise ValueError("covariance implies a negative portfolio variance")
    loss_mean = -float(portfolio_value) * float(w @ mean)
    loss_volatility = float(portfolio_value) * float(np.sqrt(max(variance, 0.0)))
    estimate = gaussian_var_es(loss_mean, loss_volatility, confidence=confidence)
    return RiskEstimate(
        confidence=estimate.confidence,
        value_at_risk=estimate.value_at_risk,
        expected_shortfall=estimate.expected_shortfall,
        loss_mean=estimate.loss_mean,
        loss_volatility=estimate.loss_volatility,
        method="portfolio_gaussian",
    )


def cornish_fisher_var_es(losses: Any, *, confidence: float = 0.95) -> RiskEstimate:
    """Modified VaR and ES from a fourth-order Cornish-Fisher quantile expansion.

    If ``z=Phi^-1(q)``, skewness is ``gamma_1``, and excess kurtosis is
    ``gamma_2``, the standardized quantile approximation is

    ``z + gamma_1(z^2-1)/6 + gamma_2(z^3-3z)/24
       - gamma_1^2(2z^3-5z)/36``.

    ES is obtained by analytically integrating this same approximate quantile
    function from ``q`` to one; it is not a Gaussian ES evaluated at an adjusted
    quantile.
    """

    values = _losses(losses)
    q = _confidence(confidence)
    if values.size < 4:
        raise ValueError("Cornish-Fisher estimation requires at least four losses")
    mean = float(np.mean(values))
    volatility = float(np.std(values, ddof=1))
    if volatility <= np.finfo(float).eps:
        return RiskEstimate(q, mean, mean, mean, volatility, "cornish_fisher")
    skewness = float(stats.skew(values, bias=False))
    excess_kurtosis = float(stats.kurtosis(values, fisher=True, bias=False))
    z = float(stats.norm.ppf(q))
    adjusted_z = (
        z
        + (skewness / 6.0) * (z**2 - 1.0)
        + (excess_kurtosis / 24.0) * (z**3 - 3.0 * z)
        - (skewness**2 / 36.0) * (2.0 * z**3 - 5.0 * z)
    )
    value_at_risk = mean + volatility * adjusted_z
    integrated_multiplier = (
        1.0
        + (skewness / 6.0) * z
        + (excess_kurtosis / 24.0) * (z**2 - 1.0)
        - (skewness**2 / 36.0) * (2.0 * z**2 - 1.0)
    )
    expected_shortfall = (
        mean + volatility * (float(stats.norm.pdf(z)) / (1.0 - q)) * integrated_multiplier
    )
    return RiskEstimate(
        confidence=q,
        value_at_risk=float(value_at_risk),
        expected_shortfall=float(expected_shortfall),
        loss_mean=mean,
        loss_volatility=volatility,
        method="cornish_fisher",
    )

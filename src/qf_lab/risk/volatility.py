"""Causal EWMA and Gaussian GARCH(1,1) volatility models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import optimize
from scipy.special import softmax


def _series(values: Any) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.ndim != 1 or result.size < 2:
        raise ValueError("returns must contain at least two observations")
    if not np.all(np.isfinite(result)):
        raise ValueError("returns must contain only finite values")
    return result


def ewma_variance_path(
    returns: Any,
    *,
    decay: float = 0.94,
    initial_variance: float | None = None,
    mean: float = 0.0,
) -> np.ndarray:
    """Return causal variance forecasts.

    Element ``t`` is measurable before return ``t``: for ``t>=1`` it equals
    ``lambda sigma²_(t-1) + (1-lambda)(r_(t-1)-mean)²``.  Element zero is the
    supplied initial variance or the full-sample variance used only as an explicit
    initialisation convention.
    """

    r = _series(returns)
    if not np.isfinite(decay) or not 0.0 < decay < 1.0:
        raise ValueError("decay must lie strictly between zero and one")
    if not np.isfinite(mean):
        raise ValueError("mean must be finite")
    if initial_variance is None:
        initial_variance = float(np.var(r, ddof=1))
    if not np.isfinite(initial_variance) or initial_variance < 0.0:
        raise ValueError("initial_variance must be finite and non-negative")
    path = np.empty(r.size, dtype=float)
    path[0] = float(initial_variance)
    for t in range(1, r.size):
        path[t] = decay * path[t - 1] + (1.0 - decay) * (r[t - 1] - mean) ** 2
    return path


def garch11_filter(
    returns: Any,
    *,
    omega: float,
    alpha: float,
    beta: float,
    mean: float = 0.0,
    initial_variance: float | None = None,
) -> np.ndarray:
    """Filter ``sigma_t²=omega+alpha epsilon_(t-1)²+beta sigma_(t-1)²``."""

    r = _series(returns)
    parameters = np.asarray([omega, alpha, beta, mean], dtype=float)
    if not np.all(np.isfinite(parameters)):
        raise ValueError("GARCH parameters must be finite")
    if omega <= 0.0 or alpha < 0.0 or beta < 0.0 or alpha + beta >= 1.0:
        raise ValueError("require omega>0, alpha>=0, beta>=0, and alpha+beta<1")
    if initial_variance is None:
        initial_variance = float(omega / (1.0 - alpha - beta))
    if not np.isfinite(initial_variance) or initial_variance <= 0.0:
        raise ValueError("initial_variance must be finite and positive")
    variance = np.empty(r.size, dtype=float)
    variance[0] = float(initial_variance)
    for t in range(1, r.size):
        innovation = r[t - 1] - mean
        variance[t] = omega + alpha * innovation**2 + beta * variance[t - 1]
    return variance


@dataclass(frozen=True)
class GARCH11Result:
    omega: float
    alpha: float
    beta: float
    mean: float
    conditional_variance: np.ndarray
    log_likelihood: float
    converged: bool
    message: str

    @property
    def unconditional_variance(self) -> float:
        return self.omega / (1.0 - self.alpha - self.beta)


def _decode_parameters(raw: np.ndarray) -> tuple[float, float, float]:
    omega = float(np.exp(np.clip(raw[0], -50.0, 50.0)))
    proportions = softmax(np.array([raw[1], raw[2], 0.0]))
    alpha = float((1.0 - 1e-8) * proportions[0])
    beta = float((1.0 - 1e-8) * proportions[1])
    return omega, alpha, beta


def fit_garch11(returns: Any, *, mean: float | None = None) -> GARCH11Result:
    """Fit a stationary Gaussian GARCH(1,1) by maximum likelihood using SciPy."""

    r = _series(returns)
    fitted_mean = float(np.mean(r)) if mean is None else float(mean)
    if not np.isfinite(fitted_mean):
        raise ValueError("mean must be finite")
    sample_variance = max(float(np.var(r, ddof=1)), 1e-12)
    initial_alpha = 0.05
    initial_beta = 0.90
    remainder = 1.0 - initial_alpha - initial_beta
    initial_omega = sample_variance * remainder
    initial_raw = np.array(
        [
            np.log(max(initial_omega, 1e-16)),
            np.log(initial_alpha / remainder),
            np.log(initial_beta / remainder),
        ]
    )

    def negative_log_likelihood(raw: np.ndarray) -> float:
        omega, alpha, beta = _decode_parameters(raw)
        variance = garch11_filter(
            r,
            omega=omega,
            alpha=alpha,
            beta=beta,
            mean=fitted_mean,
            initial_variance=sample_variance,
        )
        innovations = r - fitted_mean
        return float(
            0.5
            * np.sum(
                np.log(2.0 * np.pi)
                + np.log(np.maximum(variance, 1e-18))
                + innovations**2 / np.maximum(variance, 1e-18)
            )
        )

    fitted = optimize.minimize(
        negative_log_likelihood,
        initial_raw,
        method="L-BFGS-B",
        options={"maxiter": 2_000, "ftol": 1e-12},
    )
    omega, alpha, beta = _decode_parameters(fitted.x)
    conditional_variance = garch11_filter(
        r,
        omega=omega,
        alpha=alpha,
        beta=beta,
        mean=fitted_mean,
        initial_variance=sample_variance,
    )
    return GARCH11Result(
        omega=omega,
        alpha=alpha,
        beta=beta,
        mean=fitted_mean,
        conditional_variance=conditional_variance,
        log_likelihood=-float(fitted.fun),
        converged=bool(fitted.success),
        message=str(fitted.message),
    )


def garch11_forecast(
    result: GARCH11Result,
    *,
    last_return: float,
    horizon: int = 1,
) -> np.ndarray:
    """Forecast conditional variances after the fitted sample."""

    if horizon < 1:
        raise ValueError("horizon must be at least one")
    if not np.isfinite(last_return):
        raise ValueError("last_return must be finite")
    forecast = np.empty(horizon, dtype=float)
    forecast[0] = (
        result.omega
        + result.alpha * (last_return - result.mean) ** 2
        + result.beta * result.conditional_variance[-1]
    )
    persistence = result.alpha + result.beta
    for step in range(1, horizon):
        forecast[step] = result.omega + persistence * forecast[step - 1]
    return forecast

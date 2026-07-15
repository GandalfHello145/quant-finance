"""Ordinary least-squares CAPM and linear factor models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np


@dataclass(frozen=True)
class FactorModelResult:
    """Result of one or several factor regressions sharing a design matrix.

    Arrays use the convention ``(coefficient, asset)``.  Consequently ``betas``
    has shape ``(n_factors, n_assets)`` and ``alpha`` has shape ``(n_assets,)``.
    """

    alpha: np.ndarray
    betas: np.ndarray
    coefficients: np.ndarray
    fitted_values: np.ndarray
    residuals: np.ndarray
    r_squared: np.ndarray
    adjusted_r_squared: np.ndarray
    standard_errors: np.ndarray
    t_statistics: np.ndarray
    residual_covariance: np.ndarray
    n_observations: int
    degrees_of_freedom: int
    covariance_type: str


def _matrix(values: Any, *, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.ndim == 1:
        result = result[:, None]
    if result.ndim != 2 or result.shape[0] == 0 or result.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty vector or matrix")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    return result


def _risk_free_vector(risk_free: Any, n: int) -> np.ndarray:
    result = np.asarray(risk_free, dtype=float)
    if result.ndim == 0:
        result = np.full(n, float(result))
    if result.shape != (n,) or not np.all(np.isfinite(result)):
        raise ValueError("risk_free must be a finite scalar or a vector matching observations")
    return result


def _classic_covariance(
    design: np.ndarray, residuals: np.ndarray, degrees_of_freedom: int
) -> np.ndarray:
    gram_inverse = np.linalg.inv(design.T @ design)
    variances = np.sum(residuals**2, axis=0) / degrees_of_freedom
    return np.stack([variance * gram_inverse for variance in variances], axis=2)


def _hac_covariance(
    design: np.ndarray,
    residuals: np.ndarray,
    max_lags: int,
) -> np.ndarray:
    """Newey-West covariance with Bartlett kernel and finite-sample correction."""

    n, p = design.shape
    inverse_gram = np.linalg.inv(design.T @ design)
    covariance = np.empty((p, p, residuals.shape[1]))
    correction = n / (n - p)
    for asset in range(residuals.shape[1]):
        error = residuals[:, asset]
        meat = np.zeros((p, p), dtype=float)
        for t in range(n):
            xt = design[t][:, None]
            meat += error[t] ** 2 * (xt @ xt.T)
        for lag in range(1, max_lags + 1):
            weight = 1.0 - lag / (max_lags + 1.0)
            lag_cross = np.zeros((p, p), dtype=float)
            for t in range(lag, n):
                xt = design[t][:, None]
                xlag = design[t - lag][:, None]
                lag_cross += error[t] * error[t - lag] * (xt @ xlag.T)
            meat += weight * (lag_cross + lag_cross.T)
        covariance[:, :, asset] = correction * inverse_gram @ meat @ inverse_gram
    return covariance


def fit_factor_model(
    asset_returns: Any,
    factors: Any,
    *,
    risk_free: Any = 0.0,
    add_intercept: bool = True,
    covariance_type: Literal["classic", "hac"] = "classic",
    max_lags: int | None = None,
) -> FactorModelResult:
    """Fit ``R_i - R_f = alpha_i + beta_i' F + epsilon_i`` by OLS.

    Factor columns are assumed already to have the desired interpretation (for
    example, traded factors should normally be excess returns).  ``fit_capm`` is
    provided to subtract the risk-free rate from both asset and market returns.
    """

    y = _matrix(asset_returns, name="asset_returns")
    factor_matrix = _matrix(factors, name="factors")
    if y.shape[0] != factor_matrix.shape[0]:
        raise ValueError("asset_returns and factors must have the same row count")
    risk_free_vector = _risk_free_vector(risk_free, y.shape[0])
    y = y - risk_free_vector[:, None]
    design = (
        np.column_stack((np.ones(y.shape[0]), factor_matrix))
        if add_intercept
        else factor_matrix.copy()
    )
    n, p = design.shape
    if n <= p:
        raise ValueError("OLS requires more observations than fitted coefficients")
    if np.linalg.matrix_rank(design) < p:
        raise ValueError("factor design matrix is rank deficient")

    coefficients, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    fitted = design @ coefficients
    residuals = y - fitted
    degrees_of_freedom = n - p
    residual_covariance = (residuals.T @ residuals) / degrees_of_freedom

    reference = y - np.mean(y, axis=0) if add_intercept else y
    total_sum_squares = np.sum(reference**2, axis=0)
    residual_sum_squares = np.sum(residuals**2, axis=0)
    r_squared = np.full(y.shape[1], np.nan)
    nonconstant = total_sum_squares > np.finfo(float).eps
    r_squared[nonconstant] = 1.0 - (
        residual_sum_squares[nonconstant] / total_sum_squares[nonconstant]
    )
    adjusted = np.full_like(r_squared, np.nan)
    numerator_degrees = n - 1.0 if add_intercept else float(n)
    adjusted[nonconstant] = 1.0 - (1.0 - r_squared[nonconstant]) * (
        numerator_degrees / degrees_of_freedom
    )

    if covariance_type == "classic":
        coefficient_covariance = _classic_covariance(design, residuals, degrees_of_freedom)
    elif covariance_type == "hac":
        if max_lags is None:
            max_lags = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
        if max_lags < 0 or max_lags >= n:
            raise ValueError("max_lags must lie between zero and n_observations - 1")
        coefficient_covariance = _hac_covariance(design, residuals, max_lags)
    else:
        raise ValueError("covariance_type must be 'classic' or 'hac'")

    standard_errors = np.sqrt(
        np.maximum(
            np.stack(
                [np.diag(coefficient_covariance[:, :, i]) for i in range(y.shape[1])],
                axis=1,
            ),
            0.0,
        )
    )
    t_statistics = np.divide(
        coefficients,
        standard_errors,
        out=np.full_like(coefficients, np.nan),
        where=standard_errors > np.finfo(float).eps,
    )
    alpha = coefficients[0].copy() if add_intercept else np.zeros(y.shape[1])
    betas = coefficients[1:].copy() if add_intercept else coefficients.copy()
    return FactorModelResult(
        alpha=alpha,
        betas=betas,
        coefficients=coefficients,
        fitted_values=fitted,
        residuals=residuals,
        r_squared=r_squared,
        adjusted_r_squared=adjusted,
        standard_errors=standard_errors,
        t_statistics=t_statistics,
        residual_covariance=residual_covariance,
        n_observations=n,
        degrees_of_freedom=degrees_of_freedom,
        covariance_type=covariance_type,
    )


def fit_capm(
    asset_returns: Any,
    market_returns: Any,
    *,
    risk_free: Any = 0.0,
    covariance_type: Literal["classic", "hac"] = "classic",
    max_lags: int | None = None,
) -> FactorModelResult:
    """Fit CAPM after subtracting the periodic risk-free rate from both sides."""

    assets = _matrix(asset_returns, name="asset_returns")
    market = np.asarray(market_returns, dtype=float)
    if market.ndim != 1 or market.shape[0] != assets.shape[0]:
        raise ValueError("market_returns must be a vector matching asset observations")
    if not np.all(np.isfinite(market)):
        raise ValueError("market_returns must contain only finite values")
    rf = _risk_free_vector(risk_free, market.size)
    return fit_factor_model(
        assets,
        market - rf,
        risk_free=rf,
        add_intercept=True,
        covariance_type=covariance_type,
        max_lags=max_lags,
    )


def capm_expected_return(
    beta: Any, *, risk_free_rate: float, expected_market_return: float
) -> np.ndarray:
    """Compute ``E[R_i] = R_f + beta_i (E[R_m] - R_f)``."""

    beta_array = np.asarray(beta, dtype=float)
    if not np.all(np.isfinite(beta_array)):
        raise ValueError("beta must be finite")
    if not np.isfinite(risk_free_rate) or not np.isfinite(expected_market_return):
        raise ValueError("rates must be finite")
    return risk_free_rate + beta_array * (expected_market_return - risk_free_rate)

"""Mathematically explicit mean-variance and risk-budgeting portfolios."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import optimize


@dataclass(frozen=True)
class OptimizationResult:
    weights: np.ndarray
    expected_return: float
    volatility: float
    sharpe_ratio: float
    objective_value: float
    success: bool
    message: str


@dataclass(frozen=True)
class EfficientFrontier:
    target_returns: np.ndarray
    volatilities: np.ndarray
    weights: np.ndarray
    results: tuple[OptimizationResult, ...]


def _covariance(values: Any) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("covariance must be a non-empty square matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("covariance must contain only finite values")
    matrix = 0.5 * (matrix + matrix.T)
    if np.min(np.linalg.eigvalsh(matrix)) < -1e-10:
        raise ValueError("covariance must be positive semidefinite")
    return matrix


def _means(values: Any, n_assets: int) -> np.ndarray:
    vector = np.asarray(values, dtype=float)
    if vector.shape != (n_assets,) or not np.all(np.isfinite(vector)):
        raise ValueError("mean_returns must be a finite vector matching covariance")
    return vector


def _weights(values: Any, n_assets: int) -> np.ndarray:
    vector = np.asarray(values, dtype=float)
    if vector.shape != (n_assets,) or not np.all(np.isfinite(vector)):
        raise ValueError("weights must be a finite vector matching covariance")
    return vector


def portfolio_return(weights: Any, mean_returns: Any) -> float:
    w = np.asarray(weights, dtype=float)
    mean = np.asarray(mean_returns, dtype=float)
    if (
        w.ndim != 1
        or mean.shape != w.shape
        or not np.all(np.isfinite(w))
        or not np.all(np.isfinite(mean))
    ):
        raise ValueError("weights and mean_returns must be finite equal-length vectors")
    return float(w @ mean)


def portfolio_variance(weights: Any, covariance: Any) -> float:
    cov = _covariance(covariance)
    w = _weights(weights, cov.shape[0])
    variance = float(w @ cov @ w)
    return max(variance, 0.0)


def portfolio_volatility(weights: Any, covariance: Any) -> float:
    return float(np.sqrt(portfolio_variance(weights, covariance)))


def marginal_risk_contributions(weights: Any, covariance: Any) -> np.ndarray:
    """Return ``(Sigma w)_i / sqrt(w' Sigma w)``."""

    cov = _covariance(covariance)
    w = _weights(weights, cov.shape[0])
    volatility = portfolio_volatility(w, cov)
    if volatility <= np.finfo(float).eps:
        raise ValueError("risk contributions are undefined at zero volatility")
    return cov @ w / volatility


def risk_contributions(weights: Any, covariance: Any) -> np.ndarray:
    """Return Euler components ``w_i (Sigma w)_i / sqrt(w' Sigma w)``."""

    cov = _covariance(covariance)
    w = _weights(weights, cov.shape[0])
    return w * marginal_risk_contributions(w, cov)


def _bounds(
    n_assets: int,
    *,
    long_only: bool,
    bounds: Sequence[tuple[float | None, float | None]] | None,
) -> tuple[tuple[float | None, float | None], ...]:
    if bounds is None:
        return tuple((0.0, 1.0) if long_only else (None, None) for _ in range(n_assets))
    if len(bounds) != n_assets:
        raise ValueError("bounds must contain one pair per asset")
    normalized: list[tuple[float | None, float | None]] = []
    for lower, upper in bounds:
        if lower is not None and not np.isfinite(lower):
            raise ValueError("finite lower bounds are required")
        if upper is not None and not np.isfinite(upper):
            raise ValueError("finite upper bounds are required")
        if lower is not None and upper is not None and lower > upper:
            raise ValueError("a lower bound cannot exceed its upper bound")
        if long_only and lower is not None and lower < 0.0:
            raise ValueError("long_only is incompatible with a negative lower bound")
        if long_only and lower is None:
            lower = 0.0
        normalized.append((lower, upper))
    lower_sum = sum(lower for lower, _ in normalized if lower is not None)
    finite_uppers = [upper for _, upper in normalized if upper is not None]
    if lower_sum > 1.0 + 1e-12:
        raise ValueError("lower bounds are incompatible with full investment")
    if len(finite_uppers) == n_assets and sum(finite_uppers) < 1.0 - 1e-12:
        raise ValueError("upper bounds are incompatible with full investment")
    return tuple(normalized)


def _initial_weights(
    n_assets: int, bounds: tuple[tuple[float | None, float | None], ...]
) -> np.ndarray:
    equal = np.full(n_assets, 1.0 / n_assets)
    if all(
        (lower is None or equal[i] >= lower) and (upper is None or equal[i] <= upper)
        for i, (lower, upper) in enumerate(bounds)
    ):
        return equal
    result = optimize.minimize(
        lambda w: float(np.sum((w - equal) ** 2)),
        equal,
        method="SLSQP",
        bounds=bounds,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        options={"ftol": 1e-12, "maxiter": 2_000},
    )
    if not result.success:
        raise ValueError(f"could not construct a feasible initial portfolio: {result.message}")
    return np.asarray(result.x, dtype=float)


def _result(
    weights: np.ndarray,
    mean: np.ndarray,
    covariance: np.ndarray,
    *,
    risk_free_rate: float,
    objective_value: float,
    success: bool,
    message: str,
) -> OptimizationResult:
    expected_return = float(weights @ mean)
    volatility = portfolio_volatility(weights, covariance)
    sharpe = (
        float((expected_return - risk_free_rate) / volatility)
        if volatility > np.finfo(float).eps
        else float("nan")
    )
    return OptimizationResult(
        weights=np.asarray(weights, dtype=float),
        expected_return=expected_return,
        volatility=volatility,
        sharpe_ratio=sharpe,
        objective_value=float(objective_value),
        success=bool(success),
        message=str(message),
    )


def global_minimum_variance_closed_form(covariance: Any) -> np.ndarray:
    """Unconstrained GMV weights ``Sigma^-1 1 / (1' Sigma^-1 1)``.

    A linear solve is used instead of explicitly forming the inverse.
    """

    cov = _covariance(covariance)
    ones = np.ones(cov.shape[0])
    try:
        direction = np.linalg.solve(cov, ones)
    except np.linalg.LinAlgError:
        direction = np.linalg.pinv(cov) @ ones
    denominator = float(ones @ direction)
    if abs(denominator) <= np.finfo(float).eps:
        raise ValueError("GMV normalisation is undefined for this covariance matrix")
    return direction / denominator


def minimum_variance(
    covariance: Any,
    *,
    mean_returns: Any | None = None,
    target_return: float | None = None,
    long_only: bool = True,
    bounds: Sequence[tuple[float | None, float | None]] | None = None,
) -> OptimizationResult:
    """Minimise ``w' Sigma w`` subject to full investment and optional target."""

    cov = _covariance(covariance)
    mean = np.zeros(cov.shape[0]) if mean_returns is None else _means(mean_returns, cov.shape[0])
    if target_return is not None and mean_returns is None:
        raise ValueError("target_return requires mean_returns")
    if target_return is not None and not np.isfinite(target_return):
        raise ValueError("target_return must be finite")
    normalized_bounds = _bounds(cov.shape[0], long_only=long_only, bounds=bounds)
    if not long_only and bounds is None and target_return is None:
        weights = global_minimum_variance_closed_form(cov)
        objective = float(weights @ cov @ weights)
        return _result(
            weights,
            mean,
            cov,
            risk_free_rate=0.0,
            objective_value=objective,
            success=True,
            message="closed-form unconstrained solution",
        )
    constraints: list[dict[str, Any]] = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
    if target_return is not None:
        constraints.append({"type": "eq", "fun": lambda w: float(w @ mean - target_return)})
    initial = _initial_weights(cov.shape[0], normalized_bounds)
    if target_return is not None:
        feasibility = optimize.minimize(
            lambda w: float((w @ mean - target_return) ** 2),
            initial,
            method="SLSQP",
            bounds=normalized_bounds,
            constraints=constraints[0],
            options={"ftol": 1e-14, "maxiter": 2_000},
        )
        if feasibility.success:
            initial = feasibility.x
    fitted = optimize.minimize(
        lambda w: float(w @ cov @ w),
        initial,
        jac=lambda w: 2.0 * cov @ w,
        method="SLSQP",
        bounds=normalized_bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 2_000},
    )
    return _result(
        fitted.x,
        mean,
        cov,
        risk_free_rate=0.0,
        objective_value=float(fitted.fun),
        success=fitted.success,
        message=str(fitted.message),
    )


def max_sharpe(
    mean_returns: Any,
    covariance: Any,
    *,
    risk_free_rate: float = 0.0,
    long_only: bool = True,
    bounds: Sequence[tuple[float | None, float | None]] | None = None,
) -> OptimizationResult:
    """Maximise ``(w' mu-r_f)/sqrt(w' Sigma w)`` under full investment."""

    cov = _covariance(covariance)
    mean = _means(mean_returns, cov.shape[0])
    if not np.isfinite(risk_free_rate):
        raise ValueError("risk_free_rate must be finite")
    normalized_bounds = _bounds(cov.shape[0], long_only=long_only, bounds=bounds)
    initial = _initial_weights(cov.shape[0], normalized_bounds)

    def negative_sharpe(w: np.ndarray) -> float:
        variance = float(w @ cov @ w)
        if variance <= 1e-18:
            return 1e12
        return -float((w @ mean - risk_free_rate) / np.sqrt(variance))

    fitted = optimize.minimize(
        negative_sharpe,
        initial,
        method="SLSQP",
        bounds=normalized_bounds,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        options={"ftol": 1e-12, "maxiter": 2_000},
    )
    return _result(
        fitted.x,
        mean,
        cov,
        risk_free_rate=risk_free_rate,
        objective_value=float(fitted.fun),
        success=fitted.success,
        message=str(fitted.message),
    )


def mean_variance(
    mean_returns: Any,
    covariance: Any,
    *,
    risk_aversion: float = 1.0,
    long_only: bool = True,
    bounds: Sequence[tuple[float | None, float | None]] | None = None,
) -> OptimizationResult:
    """Minimise ``0.5 gamma w' Sigma w - mu' w`` under full investment."""

    cov = _covariance(covariance)
    mean = _means(mean_returns, cov.shape[0])
    if not np.isfinite(risk_aversion) or risk_aversion <= 0.0:
        raise ValueError("risk_aversion must be finite and positive")
    normalized_bounds = _bounds(cov.shape[0], long_only=long_only, bounds=bounds)
    initial = _initial_weights(cov.shape[0], normalized_bounds)

    def objective(w: np.ndarray) -> float:
        return float(0.5 * risk_aversion * (w @ cov @ w) - w @ mean)

    fitted = optimize.minimize(
        objective,
        initial,
        jac=lambda w: risk_aversion * (cov @ w) - mean,
        method="SLSQP",
        bounds=normalized_bounds,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        options={"ftol": 1e-12, "maxiter": 2_000},
    )
    return _result(
        fitted.x,
        mean,
        cov,
        risk_free_rate=0.0,
        objective_value=float(fitted.fun),
        success=fitted.success,
        message=str(fitted.message),
    )


def risk_parity(
    covariance: Any,
    *,
    risk_budgets: Any | None = None,
) -> OptimizationResult:
    """Construct a long-only risk-budgeting portfolio.

    The convex auxiliary objective is
    ``0.5 x' Sigma x - sum_i b_i log(x_i)`` for ``x_i>0``.  Normalising its
    minimiser by ``sum(x)`` produces weights whose volatility contributions have
    proportions ``b_i``.
    """

    cov = _covariance(covariance)
    n_assets = cov.shape[0]
    if np.any(np.diag(cov) <= np.finfo(float).eps):
        raise ValueError("positive risk budgets require every asset to have positive variance")
    if risk_budgets is None:
        budgets = np.full(n_assets, 1.0 / n_assets)
    else:
        budgets = np.asarray(risk_budgets, dtype=float)
        if budgets.shape != (n_assets,) or not np.all(np.isfinite(budgets)):
            raise ValueError("risk_budgets must be a finite vector matching covariance")
        if np.any(budgets <= 0.0):
            raise ValueError("all risk budgets must be strictly positive")
        budgets = budgets / np.sum(budgets)

    initial = 1.0 / np.sqrt(np.maximum(np.diag(cov), 1e-12))

    def objective(x: np.ndarray) -> float:
        return float(0.5 * (x @ cov @ x) - budgets @ np.log(x))

    def gradient(x: np.ndarray) -> np.ndarray:
        return cov @ x - budgets / x

    fitted = optimize.minimize(
        objective,
        initial,
        jac=gradient,
        method="L-BFGS-B",
        bounds=[(1e-12, None)] * n_assets,
        options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 10_000},
    )
    if not fitted.success:
        fitted = optimize.minimize(
            objective,
            np.maximum(np.asarray(fitted.x, dtype=float), 1e-10),
            jac=gradient,
            method="SLSQP",
            bounds=[(1e-12, None)] * n_assets,
            options={"ftol": 1e-12, "maxiter": 10_000},
        )
    weights = fitted.x / np.sum(fitted.x)
    mean = np.zeros(n_assets)
    return _result(
        weights,
        mean,
        cov,
        risk_free_rate=0.0,
        objective_value=float(fitted.fun),
        success=fitted.success,
        message=str(fitted.message),
    )


def efficient_frontier(
    mean_returns: Any,
    covariance: Any,
    target_returns: Any,
    *,
    long_only: bool = True,
    bounds: Sequence[tuple[float | None, float | None]] | None = None,
) -> EfficientFrontier:
    """Compute minimum-variance portfolios at a sequence of target returns."""

    cov = _covariance(covariance)
    mean = _means(mean_returns, cov.shape[0])
    targets = np.asarray(target_returns, dtype=float)
    if targets.ndim != 1 or targets.size == 0 or not np.all(np.isfinite(targets)):
        raise ValueError("target_returns must be a finite, non-empty vector")
    results: list[OptimizationResult] = []
    for target in targets:
        result = minimum_variance(
            cov,
            mean_returns=mean,
            target_return=float(target),
            long_only=long_only,
            bounds=bounds,
        )
        if not result.success:
            raise ValueError(f"target return {target} is infeasible: {result.message}")
        results.append(result)
    return EfficientFrontier(
        target_returns=targets.copy(),
        volatilities=np.array([result.volatility for result in results]),
        weights=np.stack([result.weights for result in results]),
        results=tuple(results),
    )


# Descriptive aliases that read naturally in notebooks and public APIs.
minimum_variance_portfolio = minimum_variance
maximum_sharpe_portfolio = max_sharpe
mean_variance_portfolio = mean_variance
risk_parity_portfolio = risk_parity

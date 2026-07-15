"""Deterministic stress scenarios and reproducible Monte Carlo portfolio risk."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from qf_lab.risk.var import RiskEstimate, historical_var_es


@dataclass(frozen=True)
class ScenarioResult:
    names: tuple[str, ...]
    portfolio_returns: np.ndarray
    profit_and_loss: np.ndarray
    losses: np.ndarray


@dataclass(frozen=True)
class MonteCarloResult:
    risk: RiskEstimate
    simulated_returns: np.ndarray
    simulated_losses: np.ndarray
    distribution: str
    simulations: int


def _portfolio_inputs(
    weights: Any, mean_returns: Any, covariance: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = np.asarray(weights, dtype=float)
    mean = np.asarray(mean_returns, dtype=float)
    cov = np.asarray(covariance, dtype=float)
    if w.ndim != 1 or w.size == 0 or mean.shape != w.shape:
        raise ValueError("weights and mean_returns must be non-empty equal-length vectors")
    if cov.shape != (w.size, w.size):
        raise ValueError("covariance has an invalid shape")
    if not np.all(np.isfinite(w)) or not np.all(np.isfinite(mean)) or not np.all(np.isfinite(cov)):
        raise ValueError("portfolio inputs must be finite")
    cov = 0.5 * (cov + cov.T)
    if np.min(np.linalg.eigvalsh(cov)) < -1e-10:
        raise ValueError("covariance must be positive semidefinite")
    return w, mean, cov


def scenario_analysis(
    weights: Any,
    scenarios: Any,
    *,
    portfolio_value: float = 1.0,
    names: list[str] | tuple[str, ...] | None = None,
) -> ScenarioResult:
    """Apply deterministic simple-return shocks to a linear portfolio."""

    w = np.asarray(weights, dtype=float)
    shocks = np.asarray(scenarios, dtype=float)
    if w.ndim != 1 or w.size == 0 or not np.all(np.isfinite(w)):
        raise ValueError("weights must be a finite, non-empty vector")
    if shocks.ndim == 1:
        shocks = shocks[None, :]
    if shocks.ndim != 2 or shocks.shape[1] != w.size or not np.all(np.isfinite(shocks)):
        raise ValueError("scenarios must have one column per portfolio weight")
    if not np.isfinite(portfolio_value) or portfolio_value <= 0.0:
        raise ValueError("portfolio_value must be finite and positive")
    if names is None:
        scenario_names = tuple(f"scenario_{i}" for i in range(shocks.shape[0]))
    else:
        scenario_names = tuple(names)
        if len(scenario_names) != shocks.shape[0]:
            raise ValueError("names must contain one label per scenario")
    portfolio_returns = shocks @ w
    profit_and_loss = float(portfolio_value) * portfolio_returns
    return ScenarioResult(
        names=scenario_names,
        portfolio_returns=portfolio_returns,
        profit_and_loss=profit_and_loss,
        losses=-profit_and_loss,
    )


def monte_carlo_portfolio_risk(
    weights: Any,
    mean_returns: Any,
    covariance: Any,
    *,
    simulations: int = 100_000,
    confidence: float = 0.95,
    portfolio_value: float = 1.0,
    distribution: Literal["normal", "student_t"] = "normal",
    degrees_of_freedom: float = 6.0,
    rng: np.random.Generator | None = None,
) -> MonteCarloResult:
    """Simulate linear portfolio losses with covariance-preserving innovations."""

    w, mean, cov = _portfolio_inputs(weights, mean_returns, covariance)
    if not isinstance(simulations, int | np.integer) or simulations < 1:
        raise ValueError("simulations must be a positive integer")
    if not np.isfinite(portfolio_value) or portfolio_value <= 0.0:
        raise ValueError("portfolio_value must be finite and positive")
    generator = np.random.default_rng() if rng is None else rng
    zero = np.zeros(w.size)
    gaussian = generator.multivariate_normal(zero, cov, size=simulations, check_valid="raise")
    if distribution == "normal":
        innovations = gaussian
    elif distribution == "student_t":
        if not np.isfinite(degrees_of_freedom) or degrees_of_freedom <= 2.0:
            raise ValueError("degrees_of_freedom must exceed two to define covariance")
        chi_squared = generator.chisquare(degrees_of_freedom, size=simulations)
        multiplier = np.sqrt((degrees_of_freedom - 2.0) / chi_squared)
        innovations = gaussian * multiplier[:, None]
    else:
        raise ValueError("distribution must be 'normal' or 'student_t'")
    simulated_returns = mean + innovations
    losses = -float(portfolio_value) * (simulated_returns @ w)
    empirical = historical_var_es(losses, confidence=confidence)
    risk = RiskEstimate(
        confidence=empirical.confidence,
        value_at_risk=empirical.value_at_risk,
        expected_shortfall=empirical.expected_shortfall,
        loss_mean=empirical.loss_mean,
        loss_volatility=empirical.loss_volatility,
        method=f"monte_carlo_{distribution}",
    )
    return MonteCarloResult(
        risk=risk,
        simulated_returns=simulated_returns,
        simulated_losses=losses,
        distribution=distribution,
        simulations=int(simulations),
    )

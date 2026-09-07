"""Heston simulation with full truncation and a log-Euler stock update.

The variance state is the *untruncated* Euler state.  Its positive part is
used in both coefficients.  This distinction matters: resetting the state
to zero after each step would be a different numerical scheme.
"""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from .models import HestonParams


@dataclass(frozen=True)
class SimulationResult:
    terminal_spot: np.ndarray
    terminal_variance: np.ndarray
    spot_paths: np.ndarray | None = None
    variance_paths: np.ndarray | None = None


def _positive_integer(value: int, name: str, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    if value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _validate_inputs(spot, maturity, rate, params, dividend=0.0):
    values = [spot, maturity, rate, dividend, params.kappa, params.theta,
              params.xi, params.rho, params.v0]
    if not all(isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
               and np.isfinite(value) for value in values):
        raise ValueError("Market inputs and model parameters must be finite real scalars")
    if spot <= 0 or maturity < 0:
        raise ValueError("spot must be positive and maturity nonnegative")
    if min(params.kappa, params.theta, params.xi, params.v0) < 0:
        raise ValueError("kappa, theta, xi and v0 must be nonnegative")
    if abs(params.rho) > 1:
        raise ValueError("rho must lie in [-1, 1]")


def _validate_rng(rng):
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be an explicit numpy.random.Generator")


def _step(log_spot, variance, z_variance, z_independent, dt, rate, dividend, params):
    """One step; input arrays are not modified in place."""
    positive_variance = np.maximum(variance, 0.0)
    diffusion = np.sqrt(positive_variance * dt)
    z_stock = params.rho * z_variance + np.sqrt(1.0 - params.rho**2) * z_independent
    next_log_spot = log_spot + (rate - dividend - 0.5 * positive_variance) * dt + diffusion * z_stock
    next_variance = variance + params.kappa * (params.theta - positive_variance) * dt + params.xi * diffusion * z_variance
    return next_log_spot, next_variance


def simulate_heston(
    spot: float,
    maturity: float,
    rate: float,
    params: HestonParams,
    n_paths: int,
    n_steps: int,
    rng: np.random.Generator,
    dividend: float = 0.0,
    return_paths: bool = False,
    antithetic: bool = False,
    normals: np.ndarray | None = None,
) -> SimulationResult:
    """Simulate risk-neutral Heston paths with O(n_paths) terminal storage.

    ``spot_paths`` and ``variance_paths`` have shape (n_paths, n_steps+1)
    when requested, including time zero. Variance outputs are raw Euler
    states and can be negative; effective variance is their positive part.

    Antithetic output uses adjacent (+Z, -Z) pairs. ``normals`` optionally
    supplies independent standard-normal drivers of shape
    (n_paths, n_steps, 2), ordered (variance, independent stock). Supplied
    normals and antithetic generation are mutually exclusive. This hook
    permits exact coupling tests and randomized Sobol integration.

    Every expectation is for this time-discretized model. A Monte Carlo
    confidence interval does not account for time-discretization bias.
    """
    _validate_inputs(spot, maturity, rate, params, dividend)
    _validate_rng(rng)
    n_paths = _positive_integer(n_paths, "n_paths")
    n_steps = _positive_integer(n_steps, "n_steps")
    if antithetic and n_paths % 2:
        raise ValueError("Antithetic simulation requires an even n_paths")
    if normals is not None:
        if antithetic:
            raise ValueError("Supplied normals cannot be combined with antithetic=True")
        normals = np.asarray(normals, dtype=float)
        if normals.shape != (n_paths, n_steps, 2) or not np.all(np.isfinite(normals)):
            raise ValueError("normals must be finite with shape (n_paths, n_steps, 2)")
    dt = maturity / n_steps
    log_spot = np.full(n_paths, np.log(spot), dtype=float)
    variance = np.full(n_paths, params.v0, dtype=float)
    spot_paths = np.empty((n_paths, n_steps + 1)) if return_paths else None
    variance_paths = np.empty((n_paths, n_steps + 1)) if return_paths else None
    if return_paths:
        spot_paths[:, 0] = spot
        variance_paths[:, 0] = params.v0
    for step in range(n_steps):
        if normals is not None:
            drivers = normals[:, step, :]
        elif antithetic:
            independent = rng.standard_normal((n_paths // 2, 2))
            drivers = np.empty((n_paths, 2))
            drivers[0::2] = independent
            drivers[1::2] = -independent
        else:
            drivers = rng.standard_normal((n_paths, 2))
        log_spot, variance = _step(log_spot, variance, drivers[:, 0], drivers[:, 1], dt, rate, dividend, params)
        if return_paths:
            spot_paths[:, step + 1] = np.exp(log_spot)
            variance_paths[:, step + 1] = variance
    terminal_spot = np.exp(log_spot)
    if not np.all(np.isfinite(terminal_spot)) or not np.all(np.isfinite(variance)):
        raise FloatingPointError("Simulation overflowed; inspect parameter scale and time step")
    return SimulationResult(terminal_spot, variance, spot_paths, variance_paths)

"""Fixed-allocation multilevel Monte Carlo with coupled Brownian increments.

No adaptive tolerance guarantee is made. The estimator targets the finest
time-discretized expectation, with a reported *sampling* standard error.
"""

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from .estimators import _Moments, _blocks, _validate_pricing
from .models import HestonParams
from .simulation import (_positive_integer, _step, _validate_inputs,
                         _validate_rng, simulate_heston)


@dataclass(frozen=True)
class CoupledSimulationResult:
    fine_terminal_spot: np.ndarray
    coarse_terminal_spot: np.ndarray
    fine_terminal_variance: np.ndarray
    coarse_terminal_variance: np.ndarray


@dataclass(frozen=True)
class MLMCLevelResult:
    level: int
    n_paths: int
    n_steps: int
    estimate: float
    sample_variance: float
    standard_error: float
    cost: int


@dataclass(frozen=True)
class MLMCResult:
    estimate: float
    standard_error: float
    confidence_interval: tuple[float, float]
    levels: tuple[MLMCLevelResult, ...]
    total_cost: int
    finest_steps: int
    confidence: float
    interval_scope: str = "sampling uncertainty only; discretization bias excluded"
    method: str = "fixed_allocation_mlmc"


def simulate_coupled_heston(
    spot: float, maturity: float, rate: float, params: HestonParams,
    n_paths: int, n_coarse_steps: int, rng: np.random.Generator,
    dividend: float = 0.0, fine_normals: np.ndarray | None = None,
) -> CoupledSimulationResult:
    """Couple h and 2h steps by Z_coarse=(Z_fine,1+Z_fine,2)/sqrt(2).

    Optional fine_normals has shape (n_paths, 2*n_coarse_steps, 2).
    Both independent Brownian drivers are summed before stock correlation
    is applied. Fine and coarse paths consequently have correct marginals.
    """
    _validate_inputs(spot, maturity, rate, params, dividend)
    _validate_rng(rng)
    n_paths = _positive_integer(n_paths, "n_paths")
    n_coarse_steps = _positive_integer(n_coarse_steps, "n_coarse_steps")
    if fine_normals is not None:
        fine_normals = np.asarray(fine_normals, dtype=float)
        if (fine_normals.shape != (n_paths, 2 * n_coarse_steps, 2)
                or not np.all(np.isfinite(fine_normals))):
            raise ValueError("fine_normals must be finite with shape (n_paths, 2*n_coarse_steps, 2)")
    dt = maturity / (2 * n_coarse_steps)
    fine_log = np.full(n_paths, np.log(spot))
    coarse_log = fine_log.copy()
    fine_v = np.full(n_paths, params.v0, dtype=float)
    coarse_v = fine_v.copy()
    for step in range(n_coarse_steps):
        z = (rng.standard_normal((n_paths, 2, 2)) if fine_normals is None
             else fine_normals[:, 2 * step:2 * step + 2, :])
        for half in range(2):
            fine_log, fine_v = _step(fine_log, fine_v, z[:, half, 0], z[:, half, 1],
                                     dt, rate, dividend, params)
        coarse_z = (z[:, 0, :] + z[:, 1, :]) / np.sqrt(2.0)
        coarse_log, coarse_v = _step(coarse_log, coarse_v, coarse_z[:, 0], coarse_z[:, 1],
                                     2 * dt, rate, dividend, params)
    fine_spot, coarse_spot = np.exp(fine_log), np.exp(coarse_log)
    if not all(np.all(np.isfinite(a)) for a in (fine_spot, coarse_spot, fine_v, coarse_v)):
        raise FloatingPointError("Coupled simulation overflowed")
    return CoupledSimulationResult(fine_spot, coarse_spot, fine_v, coarse_v)


def price_european_call_mlmc(
    spot: float, strike: float, maturity: float, rate: float,
    params: HestonParams, level_samples, rng: np.random.Generator,
    dividend: float = 0.0, base_steps: int = 4,
    block_size: int = 8192, confidence: float = 0.95,
) -> MLMCResult:
    """Estimate E[P_L] = E[P_0] + sum_l E[P_l-P_(l-1)].

    level_samples prescribes >=2 independent samples on each level.
    Different levels consume disjoint random draws. cost counts simulated
    path time steps (fine plus coarse), not wall time or equivalent FLOPs.
    With L=len(level_samples)-1, finest_steps=base_steps*2**L.
    """
    _validate_pricing(spot, strike, maturity, rate, params, dividend, confidence)
    _validate_rng(rng)
    base_steps = _positive_integer(base_steps, "base_steps")
    _positive_integer(block_size, "block_size")
    try:
        counts = tuple(_positive_integer(n, "level sample count", 2) for n in level_samples)
    except TypeError as exc:
        raise ValueError("level_samples must be a nonempty iterable of integer counts") from exc
    if not counts:
        raise ValueError("level_samples must be nonempty")
    discount = np.exp(-rate * maturity)
    levels = []
    for level, n_paths in enumerate(counts):
        n_steps = base_steps * 2**level
        moments = _Moments()
        for count in _blocks(n_paths, block_size):
            if level == 0:
                terminal = simulate_heston(spot, maturity, rate, params, count, n_steps,
                                           rng, dividend).terminal_spot
                differences = discount * np.maximum(terminal - strike, 0)
            else:
                coupled = simulate_coupled_heston(spot, maturity, rate, params, count,
                                                  n_steps // 2, rng, dividend)
                differences = discount * (np.maximum(coupled.fine_terminal_spot - strike, 0)
                                            - np.maximum(coupled.coarse_terminal_spot - strike, 0))
            moments.update(differences)
        cost = n_paths * (n_steps if level == 0 else n_steps + n_steps // 2)
        levels.append(MLMCLevelResult(level, n_paths, n_steps, moments.mean,
                                      moments.variance, moments.standard_error, cost))
    estimate = float(sum(level.estimate for level in levels))
    se = float(np.sqrt(sum(level.sample_variance / level.n_paths for level in levels)))
    width = float(norm.ppf((1 + confidence) / 2) * se)
    return MLMCResult(estimate, se, (estimate - width, estimate + width), tuple(levels),
                      sum(level.cost for level in levels), levels[-1].n_steps, confidence)

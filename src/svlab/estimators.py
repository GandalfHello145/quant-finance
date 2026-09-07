"""European call estimators with uncertainty at the independent-unit level."""

from dataclasses import dataclass, field
from numbers import Real

import numpy as np
from scipy.special import ndtri
from scipy.stats import norm, qmc, t

from .models import HestonParams
from .simulation import _positive_integer, _validate_inputs, _validate_rng, simulate_heston


@dataclass(frozen=True)
class EstimatorResult:
    estimate: float
    standard_error: float
    confidence_interval: tuple[float, float]
    n_paths: int
    n_independent: int
    method: str
    diagnostics: dict = field(default_factory=dict)


class _Moments:
    """Stable parallel/Welford aggregation without retaining all samples."""
    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0

    def update(self, values):
        values = np.asarray(values, dtype=float).ravel()
        if not np.all(np.isfinite(values)):
            raise FloatingPointError("Nonfinite estimator samples")
        count = values.size
        if not count:
            return
        mean = float(np.mean(values))
        m2 = float(np.sum((values - mean) ** 2))
        delta = mean - self.mean
        total = self.n + count
        self.m2 += m2 + delta**2 * self.n * count / total
        self.mean += delta * count / total
        self.n = total

    @property
    def variance(self):
        return max(0.0, self.m2 / (self.n - 1)) if self.n > 1 else float("nan")

    @property
    def standard_error(self):
        return float(np.sqrt(self.variance / self.n))


def _validate_pricing(spot, strike, maturity, rate, params, dividend, confidence):
    _validate_inputs(spot, maturity, rate, params, dividend)
    if (not isinstance(strike, Real) or isinstance(strike, (bool, np.bool_))
            or not np.isfinite(strike) or strike <= 0):
        raise ValueError("strike must be a positive finite scalar")
    if not isinstance(confidence, Real) or not np.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between zero and one")


def _blocks(n_paths, block_size, paired=False):
    block_size = _positive_integer(block_size, "block_size", 2 if paired else 1)
    if paired:
        block_size -= block_size % 2
    for start in range(0, n_paths, block_size):
        yield min(block_size, n_paths - start)


def _result(moments, n_paths, method, confidence, diagnostics=None, student=False):
    quantile = (t.ppf((1 + confidence) / 2, moments.n - 1) if student
                else norm.ppf((1 + confidence) / 2))
    se = moments.standard_error
    half_width = float(quantile * se)
    return EstimatorResult(moments.mean, se,
                           (moments.mean - half_width, moments.mean + half_width),
                           n_paths, moments.n, method,
                           {"confidence": confidence, "interval_scope": "sampling uncertainty only",
                            **(diagnostics or {})})


def price_european_call_mc(
    spot: float, strike: float, maturity: float, rate: float,
    params: HestonParams, n_paths: int, n_steps: int,
    rng: np.random.Generator, dividend: float = 0.0,
    antithetic: bool = False, block_size: int = 8192,
    confidence: float = 0.95,
) -> EstimatorResult:
    """Plain or antithetic MC; pair means determine antithetic standard error.

    The confidence interval is an asymptotic normal interval. For a fixed
    seed, keep block_size fixed to reproduce individual sampled paths.
    """
    _validate_pricing(spot, strike, maturity, rate, params, dividend, confidence)
    _validate_rng(rng)
    n_paths = _positive_integer(n_paths, "n_paths", 4 if antithetic else 2)
    n_steps = _positive_integer(n_steps, "n_steps")
    if antithetic and n_paths % 2:
        raise ValueError("Antithetic pricing requires even n_paths >= 4")
    moments = _Moments()
    discount = np.exp(-rate * maturity)
    for count in _blocks(n_paths, block_size, antithetic):
        terminal = simulate_heston(spot, maturity, rate, params, count, n_steps, rng,
                                   dividend, antithetic=antithetic).terminal_spot
        samples = discount * np.maximum(terminal - strike, 0.0)
        moments.update(samples.reshape(-1, 2).mean(axis=1) if antithetic else samples)
    return _result(moments, n_paths, "antithetic" if antithetic else "plain_mc", confidence,
                   {"n_steps": n_steps, "block_size": block_size,
                    "independent_unit": "pair mean" if antithetic else "path payoff"})


def price_european_call_control_variate(
    spot: float, strike: float, maturity: float, rate: float,
    params: HestonParams, n_paths: int, n_steps: int,
    rng: np.random.Generator, dividend: float = 0.0,
    pilot_paths: int = 4096, block_size: int = 8192,
    confidence: float = 0.95,
) -> EstimatorResult:
    """Discounted-stock control with beta fitted on an independent pilot.

    The known discrete-scheme expectation is E[e^(-rT) S_T] = S_0 e^(-qT).
    Production draws follow pilot draws in the supplied Generator. The
    reported standard error is conditional on the independent pilot, and
    excludes model discretization bias. n_paths counts production paths.
    """
    _validate_pricing(spot, strike, maturity, rate, params, dividend, confidence)
    _validate_rng(rng)
    n_paths = _positive_integer(n_paths, "n_paths", 2)
    pilot_paths = _positive_integer(pilot_paths, "pilot_paths", 2)
    n_steps = _positive_integer(n_steps, "n_steps")
    _positive_integer(block_size, "block_size")
    discount = np.exp(-rate * maturity)
    # Streaming covariance: the pilot has O(block_size) memory as well.
    pilot_x, pilot_y = _Moments(), _Moments()
    cross = 0.0
    for count in _blocks(pilot_paths, block_size):
        terminal = simulate_heston(spot, maturity, rate, params, count, n_steps, rng, dividend).terminal_spot
        x, y = discount * terminal, discount * np.maximum(terminal - strike, 0.0)
        mean_x, mean_y = float(x.mean()), float(y.mean())
        old_n = pilot_x.n
        cross += float(np.sum((x - mean_x) * (y - mean_y)))
        cross += (mean_x - pilot_x.mean) * (mean_y - pilot_y.mean) * old_n * count / (old_n + count)
        pilot_x.update(x)
        pilot_y.update(y)
    beta = cross / pilot_x.m2 if pilot_x.m2 > 0 else 0.0
    expectation = spot * np.exp(-dividend * maturity)
    adjusted, raw = _Moments(), _Moments()
    for count in _blocks(n_paths, block_size):
        terminal = simulate_heston(spot, maturity, rate, params, count, n_steps, rng, dividend).terminal_spot
        payoff = discount * np.maximum(terminal - strike, 0.0)
        raw.update(payoff)
        adjusted.update(payoff - beta * (discount * terminal - expectation))
    return _result(adjusted, n_paths, "independent_pilot_control_variate", confidence,
                   {"control_coefficient": float(beta), "control_expectation": float(expectation),
                    "pilot_paths": pilot_paths, "total_simulated_paths": n_paths + pilot_paths,
                    "raw_estimate": raw.mean, "raw_standard_error": raw.standard_error,
                    "n_steps": n_steps, "block_size": block_size})


def price_european_call_sobol(
    spot: float, strike: float, maturity: float, rate: float,
    params: HestonParams, n_paths: int, n_steps: int,
    rng: np.random.Generator, dividend: float = 0.0,
    n_scrambles: int = 8, confidence: float = 0.95,
) -> EstimatorResult:
    """Randomized Sobol: n_paths is a power of two *per scramble*.

    Independent scrambled-net means, not within-net payoffs, supply the
    standard error. The Student interval across scrambles is approximate.
    Paths use chronological normals without a Brownian bridge; no general
    efficiency improvement over pseudorandom MC is claimed. Each scramble
    temporarily stores O(n_paths*n_steps) normal coordinates.
    """
    _validate_pricing(spot, strike, maturity, rate, params, dividend, confidence)
    _validate_rng(rng)
    n_paths = _positive_integer(n_paths, "n_paths", 2)
    n_steps = _positive_integer(n_steps, "n_steps")
    n_scrambles = _positive_integer(n_scrambles, "n_scrambles", 2)
    if n_paths & (n_paths - 1):
        raise ValueError("Sobol n_paths must be a power of two")
    if 2 * n_steps > 21201:
        raise ValueError("Sobol dimension 2*n_steps exceeds SciPy's supported dimension")
    estimates, seeds = [], []
    discount = np.exp(-rate * maturity)
    for _ in range(n_scrambles):
        seed = int(rng.integers(0, 2**63 - 1))
        seeds.append(seed)
        engine = qmc.Sobol(d=2 * n_steps, scramble=True, seed=seed)
        uniform = engine.random_base2(n_paths.bit_length() - 1)
        np.clip(uniform, np.finfo(float).eps, 1 - np.finfo(float).eps, out=uniform)
        ndtri(uniform, out=uniform)
        normals = uniform.reshape(n_paths, n_steps, 2)
        terminal = simulate_heston(spot, maturity, rate, params, n_paths, n_steps, rng,
                                   dividend, normals=normals).terminal_spot
        estimates.append(float(np.mean(discount * np.maximum(terminal - strike, 0.0))))
    moments = _Moments()
    moments.update(estimates)
    return _result(moments, n_paths * n_scrambles, "randomized_sobol", confidence,
                   {"paths_per_scramble": n_paths, "n_scrambles": n_scrambles,
                    "replicate_estimates": estimates, "scramble_seeds": seeds,
                    "n_steps": n_steps, "independent_unit": "scrambled-net mean",
                    "interval_approximation": "Student t across independent scrambles"}, student=True)

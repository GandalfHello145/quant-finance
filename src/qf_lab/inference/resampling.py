"""Dependence-aware resampling and data-snooping diagnostics.

The stationary bootstrap follows Politis and Romano (1994): every resampled
observation either continues the current circular block or starts a new block
at a uniformly sampled position.  White's Reality Check (2000) is implemented
for a family of candidate return streams relative to one benchmark.

The functions are intentionally estimator-agnostic.  They neither claim
stationarity for financial returns nor infer an optimal block length; those are
research assumptions that must be declared by the caller.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class BootstrapInterval:
    """A percentile interval and Monte Carlo distribution summary."""

    estimate: float
    standard_error: float
    lower: float
    upper: float
    confidence_level: float
    bootstrap_samples: int
    expected_block_length: float


@dataclass(frozen=True, slots=True)
class RealityCheckResult:
    """White Reality Check for the best candidate against a benchmark."""

    observed_statistic: float
    p_value: float
    best_candidate: int
    mean_differentials: np.ndarray
    bootstrap_samples: int
    n_observations: int
    expected_block_length: float


def _rng(generator: np.random.Generator | None) -> np.random.Generator:
    return np.random.default_rng() if generator is None else generator


def _positive_integer(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _finite_vector(values: np.ndarray, *, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float).reshape(-1)
    if len(array) < 2:
        raise ValueError(f"{name} must contain at least two observations")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite observations")
    return array


def stationary_bootstrap_indices(
    n_observations: int,
    bootstrap_samples: int,
    *,
    expected_block_length: float,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Draw circular stationary-bootstrap index paths.

    At each position after the first, a fresh uniformly distributed starting
    index is drawn with probability ``1 / expected_block_length``.  Otherwise
    the preceding index advances by one modulo ``n_observations``.  Consequently
    block lengths are geometrically distributed with the requested expectation.
    """

    n = _positive_integer("n_observations", n_observations)
    samples = _positive_integer("bootstrap_samples", bootstrap_samples)
    block_length = float(expected_block_length)
    if not np.isfinite(block_length) or block_length < 1.0:
        raise ValueError("expected_block_length must be finite and at least one")

    generator = _rng(rng)
    indices = np.empty((samples, n), dtype=np.int64)
    indices[:, 0] = generator.integers(0, n, size=samples)
    if n == 1:
        return indices

    restart_probability = 1.0 / block_length
    restarts = generator.random((samples, n - 1)) < restart_probability
    fresh_starts = generator.integers(0, n, size=(samples, n - 1))
    for position in range(1, n):
        continued = (indices[:, position - 1] + 1) % n
        indices[:, position] = np.where(
            restarts[:, position - 1],
            fresh_starts[:, position - 1],
            continued,
        )
    return indices


def stationary_bootstrap_interval(
    values: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    *,
    bootstrap_samples: int,
    confidence_level: float,
    expected_block_length: float,
    rng: np.random.Generator | None = None,
) -> BootstrapInterval:
    """Estimate a scalar statistic's stationary-bootstrap percentile interval."""

    series = _finite_vector(values, name="values")
    samples = _positive_integer("bootstrap_samples", bootstrap_samples)
    confidence = float(confidence_level)
    if not np.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError("confidence_level must lie strictly between zero and one")

    estimate = float(statistic(series))
    if not np.isfinite(estimate):
        raise ValueError("statistic must be finite on the original sample")
    indices = stationary_bootstrap_indices(
        len(series),
        samples,
        expected_block_length=expected_block_length,
        rng=rng,
    )
    distribution = np.empty(samples, dtype=float)
    for sample in range(samples):
        distribution[sample] = float(statistic(series[indices[sample]]))
    if not np.isfinite(distribution).all():
        raise ValueError("statistic must be finite on every bootstrap sample")

    tail = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(distribution, [tail, 1.0 - tail])
    standard_error = float(np.std(distribution, ddof=1)) if samples > 1 else float("nan")
    return BootstrapInterval(
        estimate=estimate,
        standard_error=standard_error,
        lower=float(lower),
        upper=float(upper),
        confidence_level=confidence,
        bootstrap_samples=samples,
        expected_block_length=float(expected_block_length),
    )


def white_reality_check(
    candidate_returns: np.ndarray,
    benchmark_returns: np.ndarray,
    *,
    bootstrap_samples: int,
    expected_block_length: float,
    rng: np.random.Generator | None = None,
) -> RealityCheckResult:
    """Test whether the best candidate outperforms a benchmark in mean return.

    Let ``d[t, k]`` be candidate ``k``'s return minus the benchmark return.
    The observed statistic is ``sqrt(n) * max_k(mean(d[:, k]))``.  Its null
    distribution is estimated from recentered stationary-bootstrap samples.
    The returned Monte Carlo p-value uses the plus-one correction and therefore
    cannot be exactly zero.

    The family contains only the supplied candidate columns.  The result cannot
    correct for undisclosed strategies, universes, windows, or earlier trials.
    """

    candidates = np.asarray(candidate_returns, dtype=float)
    if candidates.ndim == 1:
        candidates = candidates.reshape(-1, 1)
    if candidates.ndim != 2 or candidates.shape[1] == 0:
        raise ValueError("candidate_returns must have shape (observations, candidates)")
    benchmark = _finite_vector(benchmark_returns, name="benchmark_returns")
    if candidates.shape[0] != len(benchmark):
        raise ValueError("candidate and benchmark returns must have equal observation counts")
    if candidates.shape[0] < 2:
        raise ValueError("at least two aligned observations are required")
    if not np.isfinite(candidates).all():
        raise ValueError("candidate_returns must contain only finite observations")

    samples = _positive_integer("bootstrap_samples", bootstrap_samples)
    differentials = candidates - benchmark[:, None]
    mean_differentials = np.mean(differentials, axis=0)
    scale = float(np.sqrt(len(benchmark)))
    observed = scale * float(np.max(mean_differentials))
    best = int(np.argmax(mean_differentials))

    indices = stationary_bootstrap_indices(
        len(benchmark),
        samples,
        expected_block_length=expected_block_length,
        rng=rng,
    )
    centered = differentials - mean_differentials
    bootstrap_statistics = np.empty(samples, dtype=float)
    for sample in range(samples):
        resampled_means = np.mean(centered[indices[sample]], axis=0)
        bootstrap_statistics[sample] = scale * float(np.max(resampled_means))
    exceedances = int(np.count_nonzero(bootstrap_statistics >= observed))
    p_value = float((exceedances + 1) / (samples + 1))

    return RealityCheckResult(
        observed_statistic=observed,
        p_value=p_value,
        best_candidate=best,
        mean_differentials=np.asarray(mean_differentials, dtype=float),
        bootstrap_samples=samples,
        n_observations=len(benchmark),
        expected_block_length=float(expected_block_length),
    )


__all__ = [
    "BootstrapInterval",
    "RealityCheckResult",
    "stationary_bootstrap_indices",
    "stationary_bootstrap_interval",
    "white_reality_check",
]

"""Dependence-aware statistical inference for strategy return streams."""

from qf_lab.inference.performance import (
    PERFORMANCE_METRICS,
    performance_bootstrap_intervals,
)
from qf_lab.inference.resampling import (
    BootstrapInterval,
    RealityCheckResult,
    stationary_bootstrap_indices,
    stationary_bootstrap_interval,
    white_reality_check,
)

__all__ = [
    "BootstrapInterval",
    "PERFORMANCE_METRICS",
    "RealityCheckResult",
    "performance_bootstrap_intervals",
    "stationary_bootstrap_indices",
    "stationary_bootstrap_interval",
    "white_reality_check",
]

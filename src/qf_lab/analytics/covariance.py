"""Covariance estimation, shrinkage, and numerical PSD safeguards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from sklearn.covariance import OAS, LedoitWolf


@dataclass(frozen=True)
class CovarianceEstimate:
    matrix: np.ndarray
    method: str
    n_observations: int
    shrinkage: float | None = None
    repaired: bool = False

    @property
    def is_positive_semidefinite(self) -> bool:
        return bool(np.min(np.linalg.eigvalsh(self.matrix)) >= -1e-10)


def _return_matrix(values: Any) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    if matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[1] == 0:
        raise ValueError("returns must contain at least two observations")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("returns must contain only finite values")
    return matrix


def sample_covariance(returns: Any, *, ddof: int = 1) -> np.ndarray:
    matrix = _return_matrix(returns)
    if ddof < 0 or ddof >= matrix.shape[0]:
        raise ValueError("ddof must be non-negative and less than the observation count")
    centered = matrix - np.mean(matrix, axis=0)
    return (centered.T @ centered) / (matrix.shape[0] - ddof)


def nearest_positive_semidefinite(matrix: Any, *, minimum_eigenvalue: float = 0.0) -> np.ndarray:
    """Project a symmetric matrix onto the PSD cone by eigenvalue clipping."""

    covariance = np.asarray(matrix, dtype=float)
    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
        raise ValueError("matrix must be square")
    if not np.all(np.isfinite(covariance)):
        raise ValueError("matrix must contain only finite values")
    if minimum_eigenvalue < 0.0:
        raise ValueError("minimum_eigenvalue must be non-negative")
    symmetric = 0.5 * (covariance + covariance.T)
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    clipped = np.maximum(eigenvalues, minimum_eigenvalue)
    projected = (eigenvectors * clipped) @ eigenvectors.T
    return 0.5 * (projected + projected.T)


def _shrinkage_target(sample: np.ndarray, target: str) -> np.ndarray:
    n_assets = sample.shape[0]
    if target == "diagonal":
        return np.diag(np.diag(sample))
    if target == "scaled_identity":
        return np.eye(n_assets) * float(np.trace(sample) / n_assets)
    if target == "constant_correlation":
        standard_deviations = np.sqrt(np.maximum(np.diag(sample), 0.0))
        denominator = np.outer(standard_deviations, standard_deviations)
        correlation = np.divide(
            sample,
            denominator,
            out=np.eye(n_assets),
            where=denominator > np.finfo(float).eps,
        )
        if n_assets == 1:
            average_correlation = 0.0
        else:
            average_correlation = float(
                (np.sum(correlation) - np.trace(correlation)) / (n_assets * (n_assets - 1))
            )
        target_matrix = average_correlation * denominator
        np.fill_diagonal(target_matrix, np.diag(sample))
        return target_matrix
    raise ValueError("target must be 'diagonal', 'scaled_identity', or 'constant_correlation'")


def shrink_covariance(
    returns: Any,
    *,
    shrinkage: float,
    target: Literal["diagonal", "scaled_identity", "constant_correlation"] = "diagonal",
) -> np.ndarray:
    """Compute ``(1-delta) S + delta F`` for ``delta`` in ``[0, 1]``."""

    if not np.isfinite(shrinkage) or not 0.0 <= shrinkage <= 1.0:
        raise ValueError("shrinkage must lie in [0, 1]")
    sample = sample_covariance(returns)
    target_matrix = _shrinkage_target(sample, target)
    estimate = (1.0 - shrinkage) * sample + shrinkage * target_matrix
    return 0.5 * (estimate + estimate.T)


def ewma_covariance(
    returns: Any,
    *,
    decay: float = 0.94,
    demean: bool = True,
    initial_covariance: Any | None = None,
) -> np.ndarray:
    """RiskMetrics recursion ``Sigma_t=lambda Sigma_{t-1}+(1-lambda)e_t e_t'``."""

    observations = _return_matrix(returns)
    if not np.isfinite(decay) or not 0.0 < decay < 1.0:
        raise ValueError("decay must lie strictly between zero and one")
    innovations = observations - np.mean(observations, axis=0) if demean else observations.copy()
    if initial_covariance is None:
        covariance = np.outer(innovations[0], innovations[0])
        start = 1
    else:
        covariance = np.asarray(initial_covariance, dtype=float)
        expected_shape = (observations.shape[1], observations.shape[1])
        if covariance.shape != expected_shape or not np.all(np.isfinite(covariance)):
            raise ValueError("initial_covariance has an invalid shape or non-finite values")
        covariance = 0.5 * (covariance + covariance.T)
        start = 0
    for innovation in innovations[start:]:
        covariance = decay * covariance + (1.0 - decay) * np.outer(innovation, innovation)
    return 0.5 * (covariance + covariance.T)


def estimate_covariance(
    returns: Any,
    *,
    method: Literal[
        "sample",
        "ewma",
        "ledoit_wolf",
        "oas",
        "diagonal_shrinkage",
        "constant_correlation",
    ] = "sample",
    shrinkage: float | None = None,
    decay: float = 0.94,
    ensure_psd: bool = True,
    minimum_eigenvalue: float = 0.0,
) -> CovarianceEstimate:
    observations = _return_matrix(returns)
    estimated_shrinkage: float | None = None
    if method == "sample":
        covariance = sample_covariance(observations)
    elif method == "ewma":
        covariance = ewma_covariance(observations, decay=decay)
    elif method == "ledoit_wolf":
        estimator = LedoitWolf().fit(observations)
        covariance = estimator.covariance_
        estimated_shrinkage = float(estimator.shrinkage_)
    elif method == "oas":
        estimator = OAS().fit(observations)
        covariance = estimator.covariance_
        estimated_shrinkage = float(estimator.shrinkage_)
    elif method in {"diagonal_shrinkage", "constant_correlation"}:
        if shrinkage is None:
            raise ValueError(f"{method} requires an explicit shrinkage value")
        target: Literal["diagonal", "constant_correlation"] = (
            "diagonal" if method == "diagonal_shrinkage" else "constant_correlation"
        )
        covariance = shrink_covariance(observations, shrinkage=shrinkage, target=target)
        estimated_shrinkage = float(shrinkage)
    else:
        raise ValueError(f"unknown covariance method: {method}")

    symmetric = 0.5 * (covariance + covariance.T)
    repaired = False
    if ensure_psd:
        eigenvalues = np.linalg.eigvalsh(symmetric)
        scale = max(1.0, float(np.max(np.abs(eigenvalues))))
        tolerance = 100.0 * np.finfo(float).eps * scale
        if float(eigenvalues.min()) < minimum_eigenvalue - tolerance:
            symmetric = nearest_positive_semidefinite(
                symmetric,
                minimum_eigenvalue=minimum_eigenvalue,
            )
            repaired = True
    return CovarianceEstimate(
        matrix=symmetric,
        method=method,
        n_observations=observations.shape[0],
        shrinkage=estimated_shrinkage,
        repaired=repaired,
    )

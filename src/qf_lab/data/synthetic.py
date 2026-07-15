"""Deterministic synthetic market data for offline research and tests."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd

from qf_lab.data.validation import validate_price_frame

ScalarOrSequence = float | Sequence[float]


@dataclass(frozen=True, slots=True)
class SyntheticMarketConfig:
    """Parameters of a correlated Markov regime-switching diffusion."""

    symbols: tuple[str, ...] = ("ALPHA", "BETA", "GAMMA")
    periods: int = 756
    start: str | pd.Timestamp = "2022-01-03"
    seed: int = 20260714
    periods_per_year: int = 252
    initial_prices: ScalarOrSequence = 100.0
    annual_drifts: ScalarOrSequence = 0.07
    annual_volatilities: ScalarOrSequence = 0.20
    correlation: float | Sequence[Sequence[float]] = 0.45
    transition_matrix: tuple[tuple[float, ...], ...] = ((0.975, 0.025), (0.10, 0.90))
    regime_drift_multipliers: tuple[float, ...] = (1.0, -1.5)
    regime_volatility_multipliers: tuple[float, ...] = (0.75, 2.25)
    regime_names: tuple[str, ...] = ("calm", "stress")
    initial_regime: int = 0


@dataclass(frozen=True, slots=True)
class SyntheticMarket:
    """Prices, innovations and latent regimes from one simulation."""

    prices: pd.DataFrame
    log_returns: pd.DataFrame
    regimes: pd.Series


def _asset_vector(value: ScalarOrSequence, size: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        array = np.repeat(array, size)
    if array.shape != (size,):
        raise ValueError(f"{name} must be a scalar or have one value per symbol")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite values")
    return array


def _correlation_matrix(correlation: float | Sequence[Sequence[float]], size: int) -> np.ndarray:
    if np.isscalar(correlation):
        rho = float(cast(float, correlation))
        lower_bound = -1.0 if size == 1 else -1.0 / (size - 1)
        if not lower_bound < rho < 1.0 and size > 1:
            raise ValueError(f"equicorrelation must lie strictly between {lower_bound} and 1")
        matrix = np.full((size, size), rho, dtype=float)
        np.fill_diagonal(matrix, 1.0)
    else:
        matrix = np.asarray(correlation, dtype=float)
    if matrix.shape != (size, size):
        raise ValueError("correlation matrix has the wrong shape")
    if not np.isfinite(matrix).all():
        raise ValueError("correlation matrix must be finite")
    if not np.allclose(matrix, matrix.T, atol=1e-12):
        raise ValueError("correlation matrix must be symmetric")
    if not np.allclose(np.diag(matrix), 1.0, atol=1e-12):
        raise ValueError("correlation matrix must have a unit diagonal")
    eigenvalues = np.linalg.eigvalsh(matrix)
    if eigenvalues.min() < -1e-10:
        raise ValueError("correlation matrix must be positive semidefinite")
    return matrix


def _validate_transition_matrix(matrix: np.ndarray, regimes: int) -> None:
    if matrix.shape != (regimes, regimes):
        raise ValueError("transition matrix must be square with one row per regime")
    if not np.isfinite(matrix).all() or np.any(matrix < 0.0):
        raise ValueError("transition probabilities must be finite and nonnegative")
    if not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-12):
        raise ValueError("each row of the transition matrix must sum to one")


def generate_regime_switching_market(
    config: SyntheticMarketConfig | None = None,
) -> SyntheticMarket:
    """Simulate correlated prices under a latent finite-state Markov chain.

    Conditional on regime ``s`` and with one period equal to ``dt`` years, the
    model advances log-prices by

    ``(mu_s - sigma_s**2 / 2) * dt + sigma_s * sqrt(dt) * epsilon``.

    A local NumPy generator is used, so the result depends only on ``config``
    and never mutates global random state.
    """

    cfg = config or SyntheticMarketConfig()
    asset_count = len(cfg.symbols)
    if asset_count == 0 or len(set(cfg.symbols)) != asset_count:
        raise ValueError("symbols must be non-empty and unique")
    if any(not str(symbol).strip() for symbol in cfg.symbols):
        raise ValueError("symbols must not be blank")
    if cfg.periods < 2:
        raise ValueError("periods must be at least two")
    if cfg.periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")

    initial_prices = _asset_vector(cfg.initial_prices, asset_count, "initial_prices")
    drifts = _asset_vector(cfg.annual_drifts, asset_count, "annual_drifts")
    volatilities = _asset_vector(cfg.annual_volatilities, asset_count, "annual_volatilities")
    if np.any(initial_prices <= 0.0):
        raise ValueError("initial prices must be positive")
    if np.any(volatilities < 0.0):
        raise ValueError("annual volatilities must be nonnegative")

    transition = np.asarray(cfg.transition_matrix, dtype=float)
    regime_count = len(cfg.regime_names)
    _validate_transition_matrix(transition, regime_count)
    drift_multipliers = np.asarray(cfg.regime_drift_multipliers, dtype=float)
    volatility_multipliers = np.asarray(cfg.regime_volatility_multipliers, dtype=float)
    if drift_multipliers.shape != (regime_count,):
        raise ValueError("regime_drift_multipliers must have one value per regime")
    if volatility_multipliers.shape != (regime_count,):
        raise ValueError("regime_volatility_multipliers must have one value per regime")
    if not np.isfinite(drift_multipliers).all():
        raise ValueError("regime drift multipliers must be finite")
    if not np.isfinite(volatility_multipliers).all() or np.any(volatility_multipliers < 0.0):
        raise ValueError("regime volatility multipliers must be finite and nonnegative")
    if not 0 <= cfg.initial_regime < regime_count:
        raise ValueError("initial_regime is outside the regime range")

    correlation = _correlation_matrix(cfg.correlation, asset_count)
    eigenvalues, eigenvectors = np.linalg.eigh(correlation)
    factor = eigenvectors @ np.diag(np.sqrt(np.clip(eigenvalues, 0.0, None)))

    start = pd.Timestamp(cfg.start)
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    dates = pd.bdate_range(start=start.normalize(), periods=cfg.periods)
    rng = np.random.default_rng(cfg.seed)

    states = np.empty(cfg.periods, dtype=np.int64)
    states[0] = cfg.initial_regime
    for time in range(1, cfg.periods):
        states[time] = rng.choice(regime_count, p=transition[states[time - 1]])

    independent_shocks = rng.standard_normal((cfg.periods - 1, asset_count))
    correlated_shocks = independent_shocks @ factor.T
    dt = 1.0 / cfg.periods_per_year
    increments = np.empty_like(correlated_shocks)
    for row, state in enumerate(states[1:]):
        sigma = volatilities * volatility_multipliers[state]
        mu = drifts * drift_multipliers[state]
        increments[row] = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * correlated_shocks[row]

    log_prices = np.empty((cfg.periods, asset_count), dtype=float)
    log_prices[0] = np.log(initial_prices)
    log_prices[1:] = log_prices[0] + np.cumsum(increments, axis=0)
    symbols = [str(symbol).strip() for symbol in cfg.symbols]
    prices = pd.DataFrame(np.exp(log_prices), index=dates, columns=symbols)
    prices.index.name = "date"
    prices = validate_price_frame(prices)
    log_returns = pd.DataFrame(increments, index=dates[1:], columns=symbols)
    log_returns.index.name = "date"
    regimes = pd.Series(
        [cfg.regime_names[state] for state in states],
        index=dates,
        name="regime",
        dtype="string",
    )
    regimes.index.name = "date"
    return SyntheticMarket(prices=prices, log_returns=log_returns, regimes=regimes)


def generate_synthetic_prices(
    *,
    symbols: tuple[str, ...] = ("ALPHA", "BETA", "GAMMA"),
    periods: int = 756,
    start: str | pd.Timestamp = "2022-01-03",
    seed: int = 20260714,
    correlation: float | Sequence[Sequence[float]] = 0.45,
) -> pd.DataFrame:
    """Convenience wrapper returning only deterministic synthetic prices."""

    return generate_regime_switching_market(
        SyntheticMarketConfig(
            symbols=symbols,
            periods=periods,
            start=start,
            seed=seed,
            annual_drifts=0.07,
            annual_volatilities=0.20,
            correlation=correlation,
        )
    ).prices

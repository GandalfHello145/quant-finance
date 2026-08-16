"""Transparent benchmark and model-driven trading strategies.

Functions return *decision-time target weights*.  They do not shift signals; the
backtesting engine owns execution timing and enforces at least one period of lag.
An all-NaN row means "do not rebalance", whereas an all-zero row means "move to
cash".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def _frame(data: pd.DataFrame | pd.Series, name: str) -> pd.DataFrame:
    frame = data.to_frame(data.name or name) if isinstance(data, pd.Series) else data.copy()
    if frame.empty or frame.shape[1] == 0:
        raise ValueError(f"{name} cannot be empty")
    if not frame.index.is_monotonic_increasing:
        raise ValueError(f"{name} index must be chronological")
    if not frame.columns.is_unique:
        raise ValueError(f"{name} columns must be unique")
    return frame.astype(float)


def _normalise_gross(raw: pd.DataFrame, gross_exposure: float) -> pd.DataFrame:
    if gross_exposure <= 0.0:
        raise ValueError("gross_exposure must be positive")
    gross = raw.abs().sum(axis=1, min_count=1)
    out = raw.div(gross.replace(0.0, np.nan), axis=0) * gross_exposure
    zero_rows = gross.eq(0.0)
    out.loc[zero_rows] = 0.0
    return out


def _cap_weights(weights: pd.DataFrame, max_weight: float | None) -> pd.DataFrame:
    if max_weight is None:
        return weights
    if not 0.0 < max_weight <= 1.0:
        raise ValueError("max_weight must lie in (0, 1]")
    result = weights.copy()
    for time, row in weights.iterrows():
        if row.isna().all():
            continue
        signs = np.sign(row.fillna(0.0).to_numpy())
        magnitudes = row.fillna(0.0).abs().to_numpy()
        target_gross = float(magnitudes.sum())
        allocated = np.zeros_like(magnitudes)
        active = magnitudes > 0.0
        remaining = min(target_gross, max_weight * int(active.sum()))
        while active.any() and remaining > 1e-15:
            proposal = remaining * magnitudes[active] / magnitudes[active].sum()
            active_indices = np.flatnonzero(active)
            capped = proposal >= max_weight - 1e-15
            if not capped.any():
                allocated[active_indices] = proposal
                remaining = 0.0
                break
            capped_indices = active_indices[capped]
            allocated[capped_indices] = max_weight
            remaining -= max_weight * len(capped_indices)
            active[capped_indices] = False
        result.loc[time] = allocated * signs
    return result


def _allocate_capped_side(
    magnitudes: np.ndarray,
    target: float,
    cap: float,
) -> np.ndarray:
    """Allocate one long or short book proportionally under a per-name cap."""

    result = np.zeros_like(magnitudes, dtype=float)
    active = magnitudes > 0.0
    remaining = min(float(target), cap * int(active.sum()))
    while active.any() and remaining > 1e-15:
        active_indices = np.flatnonzero(active)
        active_magnitudes = magnitudes[active]
        proposal = remaining * active_magnitudes / float(active_magnitudes.sum())
        capped = proposal >= cap - 1e-15
        if not capped.any():
            result[active_indices] = proposal
            break
        capped_indices = active_indices[capped]
        result[capped_indices] = cap
        remaining -= cap * len(capped_indices)
        active[capped_indices] = False
    return result


def _market_neutral_weights(
    raw: pd.DataFrame,
    *,
    gross_exposure: float,
    max_weight: float | None,
) -> pd.DataFrame:
    """Build equal-gross long and short books after all score transforms."""

    if not np.isfinite(gross_exposure) or gross_exposure <= 0.0:
        raise ValueError("gross_exposure must be finite and positive")
    cap = float("inf") if max_weight is None else float(max_weight)
    if max_weight is not None and (not np.isfinite(cap) or not 0.0 < cap <= 1.0):
        raise ValueError("max_weight must lie in (0, 1]")
    result = pd.DataFrame(0.0, index=raw.index, columns=raw.columns)
    for time, row in raw.iterrows():
        values = row.to_numpy(dtype=float)
        positive = np.maximum(values, 0.0)
        negative = np.maximum(-values, 0.0)
        positive_count = int(np.count_nonzero(positive))
        negative_count = int(np.count_nonzero(negative))
        if positive_count == 0 or negative_count == 0:
            continue
        side_target = gross_exposure / 2.0
        if np.isfinite(cap):
            side_target = min(
                side_target,
                cap * positive_count,
                cap * negative_count,
            )
        long_book = _allocate_capped_side(positive, side_target, cap)
        short_book = _allocate_capped_side(negative, side_target, cap)
        result.loc[time] = long_book - short_book
    return result


def buy_and_hold_weights(
    prices: pd.DataFrame | pd.Series,
    *,
    initial_weights: pd.Series | None = None,
    gross_exposure: float = 1.0,
) -> pd.DataFrame:
    """Issue one initial allocation and then let holdings drift without rebalancing."""

    price_frame = _frame(prices, "prices")
    if gross_exposure <= 0.0:
        raise ValueError("gross_exposure must be positive")
    if (price_frame.iloc[0] <= 0.0).any() or not np.isfinite(price_frame.iloc[0]).all():
        raise ValueError("all assets need a finite positive initial price")
    weights = pd.DataFrame(np.nan, index=price_frame.index, columns=price_frame.columns)
    if initial_weights is None:
        raw = pd.Series(1.0, index=price_frame.columns)
    else:
        raw = initial_weights.reindex(price_frame.columns)
        if raw.isna().any() or not np.isfinite(raw).all():
            raise ValueError("initial_weights must specify every asset with finite values")
    norm = float(raw.abs().sum())
    if norm <= 0.0:
        raise ValueError("initial_weights must have positive gross exposure")
    weights.iloc[0] = raw * (gross_exposure / norm)
    return weights


def moving_average_crossover_weights(
    prices: pd.DataFrame | pd.Series,
    *,
    short_window: int = 20,
    long_window: int = 100,
    long_short: bool = False,
    gross_exposure: float = 1.0,
) -> pd.DataFrame:
    """Trend weights from causal short/long moving-average comparisons."""

    if short_window <= 0 or long_window <= short_window:
        raise ValueError("require 0 < short_window < long_window")
    price_frame = _frame(prices, "prices")
    short = price_frame.rolling(short_window, min_periods=short_window).mean()
    long = price_frame.rolling(long_window, min_periods=long_window).mean()
    valid = short.notna() & long.notna()
    if long_short:
        raw = (short.gt(long).astype(float) * 2.0 - 1.0).where(valid)
    else:
        raw = short.gt(long).astype(float).where(valid)
    raw = raw.where(valid.all(axis=1), axis=0)
    return _normalise_gross(raw, gross_exposure)


def mean_reversion_weights(
    prices: pd.DataFrame | pd.Series,
    *,
    lookback: int = 20,
    entry_z: float = 1.0,
    long_short: bool = True,
    gross_exposure: float = 1.0,
) -> pd.DataFrame:
    """Contrarian weights triggered by a causal rolling price z-score."""

    if lookback < 2 or entry_z < 0.0:
        raise ValueError("lookback must be at least two and entry_z nonnegative")
    price_frame = _frame(prices, "prices")
    mean = price_frame.rolling(lookback, min_periods=lookback).mean()
    std = price_frame.rolling(lookback, min_periods=lookback).std(ddof=1)
    z_score = price_frame.sub(mean).div(std.replace(0.0, np.nan))
    if long_short:
        raw = (-np.sign(z_score)).where(z_score.abs() >= entry_z, 0.0)
    else:
        raw = z_score.lt(-entry_z).astype(float)
    raw = raw.where(z_score.notna())
    raw = raw.where(z_score.notna().all(axis=1), axis=0)
    return _normalise_gross(raw, gross_exposure)


def prediction_weights(
    predictions: pd.DataFrame | pd.Series,
    *,
    volatility: pd.DataFrame | pd.Series | None = None,
    long_short: bool = True,
    market_neutral: bool = False,
    threshold: float = 0.0,
    gross_exposure: float = 1.0,
    max_weight: float | None = None,
) -> pd.DataFrame:
    """Map model scores to bounded, optionally inverse-volatility weights."""

    if threshold < 0.0:
        raise ValueError("threshold cannot be negative")
    if market_neutral and not long_short:
        raise ValueError("market_neutral requires long_short=true")
    score = _frame(predictions, "predictions")
    if not np.isfinite(score.to_numpy()).all():
        raise ValueError("predictions must be finite")
    raw = score.copy()
    if market_neutral:
        raw = raw.sub(raw.mean(axis=1), axis=0)
    if long_short:
        raw = raw.where(raw.abs() > threshold, 0.0)
    else:
        raw = raw.clip(lower=0.0).where(raw > threshold, 0.0)
    if volatility is not None:
        vol = _frame(volatility, "volatility").reindex_like(raw)
        if not np.isfinite(vol.to_numpy()).all() or (vol <= 0.0).any().any():
            raise ValueError("volatility estimates must be finite and positive")
        raw = raw.div(vol)
    if market_neutral:
        return _market_neutral_weights(
            raw,
            gross_exposure=gross_exposure,
            max_weight=max_weight,
        )
    weights = _normalise_gross(raw, gross_exposure)
    return _cap_weights(weights, max_weight)


def volatility_target_weights(
    weights: pd.DataFrame | pd.Series,
    returns: pd.DataFrame | pd.Series,
    *,
    target_volatility: float = 0.15,
    lookback: int = 60,
    min_periods: int | None = None,
    periods_per_year: int = 252,
    max_leverage: float = 1.5,
) -> pd.DataFrame:
    """Causally scale decision weights using covariance known at each close."""

    if target_volatility <= 0.0 or lookback < 2 or periods_per_year <= 0 or max_leverage <= 0.0:
        raise ValueError("invalid volatility-targeting parameters")
    minimum = lookback if min_periods is None else min_periods
    if minimum < 2 or minimum > lookback:
        raise ValueError("min_periods must lie between two and lookback")
    raw = _frame(weights, "weights")
    observed = _frame(returns, "returns").reindex(index=raw.index, columns=raw.columns)
    result = raw.copy()
    for position, time in enumerate(raw.index):
        row = raw.iloc[position]
        if row.isna().all():
            continue
        if row.isna().any():
            raise ValueError("weights rows must be complete or entirely NaN")
        clean = row.fillna(0.0).to_numpy()
        gross = float(np.abs(clean).sum())
        if gross > max_leverage:
            clean *= max_leverage / gross
        start = max(0, position - lookback + 1)
        history = observed.iloc[start : position + 1].dropna(how="any")
        if len(history) >= minimum:
            covariance = history.cov().to_numpy() * periods_per_year
            variance = float(clean @ covariance @ clean)
            if np.isfinite(variance) and variance > 0.0:
                scale = min(
                    target_volatility / np.sqrt(variance),
                    max_leverage / max(np.abs(clean).sum(), 1e-15),
                )
                clean *= scale
        result.loc[time] = clean
    return result


@dataclass(frozen=True, slots=True)
class BuyAndHoldStrategy:
    gross_exposure: float = 1.0

    def generate(self, prices: pd.DataFrame | pd.Series) -> pd.DataFrame:
        return buy_and_hold_weights(prices, gross_exposure=self.gross_exposure)


@dataclass(frozen=True, slots=True)
class MovingAverageCrossoverStrategy:
    short_window: int = 20
    long_window: int = 100
    long_short: bool = False
    gross_exposure: float = 1.0

    def generate(self, prices: pd.DataFrame | pd.Series) -> pd.DataFrame:
        return moving_average_crossover_weights(
            prices,
            short_window=self.short_window,
            long_window=self.long_window,
            long_short=self.long_short,
            gross_exposure=self.gross_exposure,
        )


@dataclass(frozen=True, slots=True)
class MeanReversionStrategy:
    lookback: int = 20
    entry_z: float = 1.0
    long_short: bool = True
    gross_exposure: float = 1.0

    def generate(self, prices: pd.DataFrame | pd.Series) -> pd.DataFrame:
        return mean_reversion_weights(
            prices,
            lookback=self.lookback,
            entry_z=self.entry_z,
            long_short=self.long_short,
            gross_exposure=self.gross_exposure,
        )


@dataclass(frozen=True, slots=True)
class PredictionWeightStrategy:
    long_short: bool = True
    market_neutral: bool = False
    threshold: float = 0.0
    gross_exposure: float = 1.0
    max_weight: float | None = None

    def generate(
        self,
        predictions: pd.DataFrame | pd.Series,
        volatility: pd.DataFrame | pd.Series | None = None,
    ) -> pd.DataFrame:
        return prediction_weights(
            predictions,
            volatility=volatility,
            long_short=self.long_short,
            market_neutral=self.market_neutral,
            threshold=self.threshold,
            gross_exposure=self.gross_exposure,
            max_weight=self.max_weight,
        )


__all__ = [
    "BuyAndHoldStrategy",
    "MeanReversionStrategy",
    "MovingAverageCrossoverStrategy",
    "PredictionWeightStrategy",
    "buy_and_hold_weights",
    "mean_reversion_weights",
    "moving_average_crossover_weights",
    "prediction_weights",
    "volatility_target_weights",
]

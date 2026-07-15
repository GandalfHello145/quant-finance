"""Leakage-resistant lagged, rolling and technical features."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from qf_lab.data.validation import validate_price_frame

RollingStatistic = Literal["mean", "std", "min", "max", "median"]


def validate_feature_frame(
    frame: pd.DataFrame,
    *,
    allow_missing: bool = True,
) -> pd.DataFrame:
    """Validate a numeric time-indexed frame and normalize its index to UTC."""

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if frame.empty or frame.shape[1] == 0:
        raise ValueError("feature data are empty")
    result = frame.copy()
    try:
        result.index = pd.DatetimeIndex(
            pd.to_datetime(result.index, errors="raise", utc=True),
            name=result.index.name or "date",
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("feature index contains invalid timestamps") from exc
    if result.index.hasnans or not result.index.is_unique:
        raise ValueError("feature index must contain unique, non-missing timestamps")
    if not result.index.is_monotonic_increasing:
        raise ValueError("feature index must be sorted")
    result.columns = pd.Index([str(column).strip() for column in result.columns])
    if any(not column for column in result.columns) or not result.columns.is_unique:
        raise ValueError("feature names must be non-empty and unique")
    for column in result.columns:
        if is_bool_dtype(result[column].dtype) or not is_numeric_dtype(result[column].dtype):
            raise ValueError(f"feature column {column!r} must be numeric")
    result = result.astype(float)
    values = result.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("feature data contain infinite values")
    if not allow_missing and np.isnan(values).any():
        raise ValueError("feature data contain missing values")
    return result


def _positive_unique(values: Sequence[int], name: str) -> tuple[int, ...]:
    normalized = tuple(int(value) for value in values)
    if not normalized or any(value < 1 for value in normalized):
        raise ValueError(f"{name} must contain positive integers")
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{name} must not contain duplicates")
    return normalized


def lagged_features(
    values: pd.DataFrame,
    *,
    lags: Sequence[int] = (1, 2, 5, 21),
    drop_missing: bool = False,
) -> pd.DataFrame:
    """Create strictly past-value features ``x[t-lag]``.

    Zero and negative lags are rejected, making accidental inclusion of the
    contemporaneous response or future observations impossible through this
    API.
    """

    canonical = validate_feature_frame(values, allow_missing=True)
    valid_lags = _positive_unique(lags, "lags")
    parts: list[pd.Series] = []
    for column in canonical.columns:
        for lag in valid_lags:
            shifted = canonical[column].shift(lag)
            shifted.name = f"{column}__lag_{lag}"
            parts.append(shifted)
    result = pd.concat(parts, axis=1)
    if drop_missing:
        result = result.dropna(axis=0, how="any")
    return result


def rolling_features(
    values: pd.DataFrame,
    *,
    windows: Sequence[int] = (5, 21, 63),
    statistics: Sequence[RollingStatistic] = ("mean", "std"),
    information_lag: int = 1,
    min_periods: int | None = None,
    drop_missing: bool = False,
) -> pd.DataFrame:
    """Compute rolling summaries from information available before each row.

    With the default ``information_lag=1``, a feature stamped ``t`` is built
    only from values at ``t-1`` and earlier.  This conservative convention is
    suitable when features and decisions share the same timestamp.
    """

    canonical = validate_feature_frame(values, allow_missing=True)
    valid_windows = _positive_unique(windows, "windows")
    valid_statistics = tuple(statistics)
    supported = {"mean", "std", "min", "max", "median"}
    if not valid_statistics or any(statistic not in supported for statistic in valid_statistics):
        raise ValueError(f"statistics must be selected from {sorted(supported)}")
    if len(set(valid_statistics)) != len(valid_statistics):
        raise ValueError("statistics must not contain duplicates")
    if information_lag < 1:
        raise ValueError("information_lag must be at least one")
    if min_periods is not None and min_periods < 1:
        raise ValueError("min_periods must be positive or None")

    history = canonical.shift(information_lag)
    parts: list[pd.Series] = []
    for column in history.columns:
        for window in valid_windows:
            required = window if min_periods is None else min_periods
            if required > window:
                raise ValueError("min_periods cannot exceed a rolling window")
            rolling = history[column].rolling(window=window, min_periods=required)
            for statistic in valid_statistics:
                if statistic == "mean":
                    feature = rolling.mean()
                elif statistic == "std":
                    feature = rolling.std(ddof=1)
                elif statistic == "min":
                    feature = rolling.min()
                elif statistic == "max":
                    feature = rolling.max()
                else:
                    feature = rolling.median()
                feature.name = f"{column}__rolling_{statistic}_{window}"
                parts.append(feature)
    result = pd.concat(parts, axis=1)
    if drop_missing:
        result = result.dropna(axis=0, how="any")
    return result


def _relative_strength_index(prices: pd.Series, window: int) -> pd.Series:
    change = prices.diff()
    gain = change.clip(lower=0.0)
    loss = -change.clip(upper=0.0)
    average_gain = gain.ewm(
        alpha=1.0 / window,
        adjust=False,
        min_periods=window,
    ).mean()
    average_loss = loss.ewm(
        alpha=1.0 / window,
        adjust=False,
        min_periods=window,
    ).mean()
    ratio = average_gain / average_loss
    rsi = 100.0 - 100.0 / (1.0 + ratio)
    rsi = rsi.mask((average_loss == 0.0) & (average_gain > 0.0), 100.0)
    return rsi.mask((average_loss == 0.0) & (average_gain == 0.0), 50.0)


def technical_features(
    prices: pd.DataFrame,
    *,
    windows: Sequence[int] = (5, 21, 63),
    rsi_window: int = 14,
    macd: tuple[int, int, int] = (12, 26, 9),
    periods_per_year: int = 252,
    information_lag: int = 1,
    drop_missing: bool = False,
) -> pd.DataFrame:
    """Build momentum, trend, volatility, RSI, MACD and Bollinger features.

    All indicators are shifted by ``information_lag`` after they are computed.
    Thus the default feature row at ``t`` is invariant under changes to prices
    at ``t`` or any later timestamp.
    """

    canonical = validate_price_frame(prices)
    valid_windows = _positive_unique(windows, "windows")
    if rsi_window < 2:
        raise ValueError("rsi_window must be at least two")
    fast, slow, signal_window = macd
    if min(fast, slow, signal_window) < 1 or fast >= slow:
        raise ValueError("MACD periods must be positive with fast < slow")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    if information_lag < 1:
        raise ValueError("information_lag must be at least one")

    parts: list[pd.Series] = []
    for column in canonical.columns:
        price = canonical[column]
        one_period_return = price.pct_change(fill_method=None)
        for window in valid_windows:
            moving_average = price.rolling(window, min_periods=window).mean()
            rolling_std = price.rolling(window, min_periods=window).std(ddof=1)
            momentum = price / price.shift(window) - 1.0
            volatility = one_period_return.rolling(window, min_periods=window).std(
                ddof=1
            ) * np.sqrt(periods_per_year)
            indicators = {
                f"{column}__momentum_{window}": momentum,
                f"{column}__price_to_sma_{window}": price / moving_average - 1.0,
                f"{column}__volatility_{window}": volatility,
                f"{column}__bollinger_z_{window}": (price - moving_average) / rolling_std,
            }
            for name, indicator in indicators.items():
                shifted = indicator.shift(information_lag)
                shifted.name = name
                parts.append(shifted)

        rsi = _relative_strength_index(price, rsi_window).shift(information_lag)
        rsi.name = f"{column}__rsi_{rsi_window}"
        parts.append(rsi)

        fast_ema = price.ewm(span=fast, adjust=False, min_periods=fast).mean()
        slow_ema = price.ewm(span=slow, adjust=False, min_periods=slow).mean()
        macd_line = fast_ema - slow_ema
        signal_line = macd_line.ewm(
            span=signal_window,
            adjust=False,
            min_periods=signal_window,
        ).mean()
        for name, indicator in {
            f"{column}__macd_{fast}_{slow}": macd_line,
            f"{column}__macd_signal_{signal_window}": signal_line,
            f"{column}__macd_histogram": macd_line - signal_line,
        }.items():
            shifted = indicator.shift(information_lag)
            shifted.name = name
            parts.append(shifted)

    result = pd.concat(parts, axis=1)
    if np.isinf(result.to_numpy(dtype=float)).any():
        # A locally constant price window has zero Bollinger deviation.  The
        # ratio is undefined and is represented as missing, never as infinity.
        result = result.replace([np.inf, -np.inf], np.nan)
    if drop_missing:
        result = result.dropna(axis=0, how="any")
    return result

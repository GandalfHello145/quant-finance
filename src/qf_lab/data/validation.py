"""Validation and deterministic cleaning for price data.

The canonical representation used by :mod:`qf_lab` is a wide frame whose rows
are UTC timestamps and whose columns are asset symbols.  Values are strictly
positive prices.  Cleaning choices are deliberately explicit: research code
should never hide duplicate observations or impute a long missing interval.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from qf_lab.exceptions import DataValidationError

DuplicatePolicy = Literal["raise", "first", "last", "mean"]
MissingPolicy = Literal["raise", "drop", "ffill"]


class PriceDataError(DataValidationError, ValueError):
    """Raised when market-price data violate the canonical data contract."""


def _canonical_datetime_index(index: pd.Index) -> pd.DatetimeIndex:
    """Convert a date-like index to a UTC ``DatetimeIndex``.

    Numeric indexes are rejected instead of interpreting their entries as
    nanoseconds after the Unix epoch, which is almost always an input error.
    """

    if is_numeric_dtype(index.dtype) and not isinstance(index, pd.DatetimeIndex):
        raise PriceDataError("price data must have a date-like, not numeric, index")
    try:
        parsed = pd.to_datetime(index, errors="raise", utc=True)
    except (TypeError, ValueError) as exc:
        raise PriceDataError("price index contains invalid timestamps") from exc
    result = pd.DatetimeIndex(parsed, name=index.name or "date")
    if result.hasnans:
        raise PriceDataError("price index contains missing timestamps")
    return result


def validate_price_frame(
    frame: pd.DataFrame,
    *,
    require_sorted: bool = True,
    allow_missing: bool = False,
) -> pd.DataFrame:
    """Validate and return a canonical copy of a wide price frame.

    Apart from normalizing timestamps to UTC and numeric values to ``float``,
    this function does not clean data.  Use :func:`clean_price_frame` when an
    explicit duplicate or missing-value policy is desired.
    """

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if frame.empty:
        raise PriceDataError("price data are empty")
    if frame.shape[1] == 0:
        raise PriceDataError("price data contain no asset columns")

    result = frame.copy()
    result.index = _canonical_datetime_index(result.index)

    string_columns = pd.Index([str(column).strip() for column in result.columns])
    if any(not column for column in string_columns):
        raise PriceDataError("asset symbols must be non-empty")
    if not string_columns.is_unique:
        raise PriceDataError("asset symbols must be unique")
    result.columns = string_columns

    if not result.index.is_unique:
        raise PriceDataError("price index contains duplicate timestamps")
    if require_sorted and not result.index.is_monotonic_increasing:
        raise PriceDataError("price index must be sorted in increasing order")

    for column in result.columns:
        series = result[column]
        if is_bool_dtype(series.dtype) or not is_numeric_dtype(series.dtype):
            raise PriceDataError(f"price column {column!r} must be numeric")
    result = result.astype(float)

    values = result.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise PriceDataError("price data contain infinite values")
    if not allow_missing and np.isnan(values).any():
        raise PriceDataError("price data contain missing values")
    finite = np.isfinite(values)
    if np.any(values[finite] <= 0.0):
        raise PriceDataError("all observed prices must be strictly positive")
    return result


def clean_price_frame(
    frame: pd.DataFrame,
    *,
    duplicate_policy: DuplicatePolicy = "raise",
    missing_policy: MissingPolicy = "raise",
    forward_fill_limit: int | None = 1,
    coerce_numeric: bool = True,
    sort_index: bool = True,
) -> pd.DataFrame:
    """Clean price data according to explicit, bounded policies.

    ``ffill`` never backfills the beginning of a series.  Any values still
    missing after the bounded forward fill cause an exception, preventing a
    silent extrapolation across an unexpectedly long market-data gap.
    """

    if duplicate_policy not in {"raise", "first", "last", "mean"}:
        raise ValueError(f"unsupported duplicate policy: {duplicate_policy}")
    if missing_policy not in {"raise", "drop", "ffill"}:
        raise ValueError(f"unsupported missing policy: {missing_policy}")
    if forward_fill_limit is not None and forward_fill_limit < 1:
        raise ValueError("forward_fill_limit must be positive or None")
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if frame.empty or frame.shape[1] == 0:
        raise PriceDataError("price data are empty")

    result = frame.copy()
    result.index = _canonical_datetime_index(result.index)
    result.columns = pd.Index([str(column).strip() for column in result.columns])
    if any(not column for column in result.columns) or not result.columns.is_unique:
        raise PriceDataError("asset symbols must be non-empty and unique")

    if coerce_numeric:
        for column in result.columns:
            if is_bool_dtype(result[column].dtype):
                raise PriceDataError(f"price column {column!r} must not be boolean")
            try:
                result[column] = pd.to_numeric(result[column], errors="raise")
            except (TypeError, ValueError) as exc:
                raise PriceDataError(f"price column {column!r} must be numeric") from exc

    if result.index.has_duplicates:
        if duplicate_policy == "raise":
            raise PriceDataError("price index contains duplicate timestamps")
        if duplicate_policy in {"first", "last"}:
            result = result.loc[~result.index.duplicated(keep=duplicate_policy)]
        else:
            try:
                result = result.groupby(level=0, sort=True).mean()
            except TypeError as exc:
                raise PriceDataError("duplicate rows cannot be averaged") from exc

    if sort_index:
        result = result.sort_index(kind="stable")
    elif not result.index.is_monotonic_increasing:
        raise PriceDataError("price index must be sorted in increasing order")

    result = result.astype(float)
    values = result.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise PriceDataError("price data contain infinite values")

    if missing_policy == "drop":
        result = result.dropna(axis=0, how="any")
    elif missing_policy == "ffill":
        result = result.ffill(limit=forward_fill_limit)

    if result.empty:
        raise PriceDataError("no observations remain after cleaning")
    return validate_price_frame(result, require_sorted=True, allow_missing=False)

"""Local CSV and optional online market-data loaders."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from qf_lab.data.validation import (
    DuplicatePolicy,
    MissingPolicy,
    PriceDataError,
    clean_price_frame,
)


def load_csv_prices(
    path: str | Path,
    *,
    date_column: str = "date",
    symbol_column: str | None = None,
    price_column: str | None = None,
    price_columns: Sequence[str] | None = None,
    separator: str = ",",
    duplicate_policy: DuplicatePolicy = "raise",
    missing_policy: MissingPolicy = "raise",
    forward_fill_limit: int | None = 1,
) -> pd.DataFrame:
    """Load wide or long CSV prices and return the canonical wide frame.

    For long data, pass both ``symbol_column`` and ``price_column``.  Otherwise
    every non-date column, or the explicitly supplied ``price_columns``, is
    interpreted as a separate asset.
    """

    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    if duplicate_policy not in {"raise", "first", "last", "mean"}:
        raise ValueError(f"unsupported duplicate policy: {duplicate_policy}")
    raw = pd.read_csv(csv_path, sep=separator)
    if date_column not in raw.columns:
        raise PriceDataError(f"CSV is missing date column {date_column!r}")
    try:
        raw[date_column] = pd.to_datetime(raw[date_column], errors="raise", utc=True)
    except (TypeError, ValueError) as exc:
        raise PriceDataError("CSV contains invalid dates") from exc

    if (symbol_column is None) != (price_column is None):
        raise ValueError("symbol_column and price_column must be supplied together")
    if symbol_column is not None and price_column is not None:
        if price_columns is not None:
            raise ValueError("price_columns cannot be combined with long-format arguments")
        missing_columns = {
            symbol_column,
            price_column,
        }.difference(raw.columns)
        if missing_columns:
            raise PriceDataError(f"CSV is missing columns: {sorted(missing_columns)}")
        long = raw[[date_column, symbol_column, price_column]].copy()
        long[symbol_column] = long[symbol_column].astype(str).str.strip()
        if (long[symbol_column] == "").any():
            raise PriceDataError("CSV contains blank symbols")
        duplicate_keys = long.duplicated([date_column, symbol_column], keep=False)
        if duplicate_keys.any():
            if duplicate_policy == "raise":
                raise PriceDataError("CSV contains duplicate date-symbol observations")
            if duplicate_policy in {"first", "last"}:
                long = long.drop_duplicates([date_column, symbol_column], keep=duplicate_policy)
            else:
                try:
                    long[price_column] = pd.to_numeric(long[price_column], errors="raise")
                except (TypeError, ValueError) as exc:
                    raise PriceDataError("CSV price values must be numeric") from exc
                long = long.groupby([date_column, symbol_column], as_index=False, sort=True)[
                    price_column
                ].mean()
        frame = long.pivot(index=date_column, columns=symbol_column, values=price_column)
        frame.columns.name = None
        # Duplicate date-symbol pairs were handled above; any date duplicates
        # now represent distinct symbols and must not be removed.
        canonical_duplicate_policy: DuplicatePolicy = "raise"
    else:
        selected = (
            list(price_columns)
            if price_columns is not None
            else [column for column in raw.columns if column != date_column]
        )
        if not selected:
            raise PriceDataError("CSV contains no price columns")
        absent = set(selected).difference(raw.columns)
        if absent:
            raise PriceDataError(f"CSV is missing price columns: {sorted(absent)}")
        frame = raw.set_index(date_column)[selected]
        canonical_duplicate_policy = duplicate_policy

    return clean_price_frame(
        frame,
        duplicate_policy=canonical_duplicate_policy,
        missing_policy=missing_policy,
        forward_fill_limit=forward_fill_limit,
        coerce_numeric=True,
        sort_index=True,
    )


def _extract_yfinance_field(
    raw: pd.DataFrame,
    symbols: Sequence[str],
    field: str,
) -> pd.DataFrame:
    if raw.empty:
        raise PriceDataError("the online provider returned no observations")
    if isinstance(raw.columns, pd.MultiIndex):
        first = raw.columns.get_level_values(0)
        last = raw.columns.get_level_values(-1)
        if field in first:
            selected = raw[field]
        elif field in last:
            selected = raw.xs(field, axis=1, level=-1)
        else:
            raise PriceDataError(f"the online response has no {field!r} field")
    else:
        if field not in raw.columns:
            raise PriceDataError(f"the online response has no {field!r} field")
        selected = raw[[field]].copy()
        selected.columns = [symbols[0]]
    if isinstance(selected, pd.Series):
        selected = selected.to_frame(name=symbols[0])
    selected.columns = [str(column) for column in selected.columns]
    if len(symbols) == 1 and selected.shape[1] == 1:
        selected.columns = [symbols[0]]
    missing = sorted(set(symbols).difference(selected.columns))
    if missing:
        raise PriceDataError(f"the online provider omitted requested symbols: {missing}")
    return selected.loc[:, list(symbols)]


def load_yfinance_prices(
    symbols: str | Sequence[str],
    *,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    auto_adjust: bool = True,
    field: str | None = None,
    missing_policy: MissingPolicy = "raise",
    forward_fill_limit: int | None = 1,
    downloader: Callable[..., Any] | None = None,
) -> pd.DataFrame:
    """Download close prices through the optional ``yfinance`` dependency.

    ``end`` is treated according to yfinance's exclusive-end convention.  The
    injectable ``downloader`` argument exists for deterministic adapter tests;
    normal callers should leave it as ``None``.
    """

    requested = [symbols] if isinstance(symbols, str) else list(symbols)
    requested = [str(symbol).strip() for symbol in requested]
    if not requested or any(not symbol for symbol in requested):
        raise ValueError("at least one non-empty symbol is required")
    if len(set(requested)) != len(requested):
        raise ValueError("symbols must be unique")
    start_time = pd.Timestamp(start)
    end_time = pd.Timestamp(end)
    if start_time >= end_time:
        raise ValueError("start must precede end")

    if downloader is None:
        try:
            import yfinance as yf
        except ImportError as exc:
            raise ImportError(
                "yfinance is optional; install qf-research-lab[data] to use this loader"
            ) from exc
        downloader = yf.download

    raw = downloader(
        tickers=requested,
        start=start_time.strftime("%Y-%m-%d"),
        end=end_time.strftime("%Y-%m-%d"),
        auto_adjust=auto_adjust,
        progress=False,
        group_by="column",
        threads=False,
    )
    if not isinstance(raw, pd.DataFrame):
        raise PriceDataError("the online provider returned an invalid response")
    selected_field = field or ("Close" if auto_adjust else "Adj Close")
    frame = _extract_yfinance_field(raw, requested, selected_field)
    return clean_price_frame(
        frame,
        duplicate_policy="raise",
        missing_policy=missing_policy,
        forward_fill_limit=forward_fill_limit,
        coerce_numeric=True,
        sort_index=True,
    )

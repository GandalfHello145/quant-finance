"""Chronological validation tools for financial forecasting.

The splitters in this module deliberately avoid random shuffling.  A configurable
purge removes the last training observations whose forward labels could overlap a
test window, while ``gap`` models an additional embargo before execution.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


def _sample_times(X: Any, n_samples: int) -> np.ndarray:
    if hasattr(X, "index"):
        index = np.asarray(X.index)
        if index.ndim == 1 and len(index) == n_samples:
            return index
    return np.arange(n_samples)


@dataclass(frozen=True, slots=True)
class Fold:
    """Positional indices and chronology for one walk-forward fold."""

    number: int
    train: np.ndarray
    test: np.ndarray
    train_end: Any
    test_start: Any
    test_end: Any


class PurgedWalkForwardSplit:
    """Expanding or rolling chronological cross-validation.

    Parameters are expressed in observations.  ``purge`` removes observations
    immediately before the gap; for a forward label spanning ``h`` observations,
    a conservative choice is ``purge=h-1``.  If exact ``label_end_times`` are
    supplied to :meth:`split`, those are used as an additional information-time
    check.

    Test windows must not overlap.  This makes the resulting out-of-sample series
    unambiguous and prevents accidental averaging of predictions from models with
    different training cutoffs.
    """

    def __init__(
        self,
        *,
        min_train_size: int,
        test_size: int,
        step_size: int | None = None,
        gap: int = 0,
        purge: int = 0,
        max_train_size: int | None = None,
        expanding: bool = True,
    ) -> None:
        if min_train_size <= 0 or test_size <= 0:
            raise ValueError("min_train_size and test_size must be positive")
        actual_step = test_size if step_size is None else step_size
        if actual_step < test_size:
            raise ValueError("step_size must be at least test_size (test folds cannot overlap)")
        if gap < 0 or purge < 0:
            raise ValueError("gap and purge cannot be negative")
        if max_train_size is not None and max_train_size < min_train_size:
            raise ValueError("max_train_size cannot be smaller than min_train_size")
        self.min_train_size = int(min_train_size)
        self.test_size = int(test_size)
        self.step_size = int(actual_step)
        self.gap = int(gap)
        self.purge = int(purge)
        self.max_train_size = max_train_size
        self.expanding = bool(expanding)

    def _validate_times(self, times: np.ndarray) -> None:
        if len(times) > 1:
            try:
                decreasing = np.asarray(times[1:] < times[:-1], dtype=bool)
            except TypeError as exc:
                raise ValueError("sample_times must be mutually comparable") from exc
            if decreasing.any():
                raise ValueError("samples must be sorted chronologically")

    def iter_folds(
        self,
        X: Sequence[Any] | pd.DataFrame | pd.Series | np.ndarray,
        *,
        sample_times: Sequence[Any] | None = None,
        label_end_times: Sequence[Any] | None = None,
    ) -> Iterator[Fold]:
        n_samples = len(X)
        times = _sample_times(X, n_samples) if sample_times is None else np.asarray(sample_times)
        if len(times) != n_samples:
            raise ValueError("sample_times must have one value per sample")
        self._validate_times(times)

        label_ends = None if label_end_times is None else np.asarray(label_end_times)
        if label_ends is not None and len(label_ends) != n_samples:
            raise ValueError("label_end_times must have one value per sample")

        first_test = self.min_train_size + self.gap + self.purge
        fold_number = 0
        for test_start in range(first_test, n_samples, self.step_size):
            test_stop = min(test_start + self.test_size, n_samples)
            if test_stop - test_start < self.test_size:
                break

            train_stop = test_start - self.gap - self.purge
            if self.expanding and self.max_train_size is None:
                train_start = 0
            else:
                window = self.max_train_size or self.min_train_size
                train_start = max(0, train_stop - window)

            train = np.arange(train_start, train_stop, dtype=int)
            test = np.arange(test_start, test_stop, dtype=int)

            if label_ends is not None:
                # A label ending at the test decision time is not safe: its value
                # contains that boundary observation.  Require strict precedence.
                train = train[label_ends[train] < times[test_start]]

            if len(train) < self.min_train_size:
                continue

            yield Fold(
                number=fold_number,
                train=train,
                test=test,
                train_end=times[train[-1]],
                test_start=times[test[0]],
                test_end=times[test[-1]],
            )
            fold_number += 1

    def split(
        self,
        X: Sequence[Any] | pd.DataFrame | pd.Series | np.ndarray,
        y: Sequence[Any] | None = None,
        groups: Sequence[Any] | None = None,
        *,
        sample_times: Sequence[Any] | None = None,
        label_end_times: Sequence[Any] | None = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield ``(train_indices, test_indices)`` pairs.

        ``groups`` is accepted for scikit-learn compatibility.  When explicit
        ``label_end_times`` are omitted it may carry those timestamps.
        """

        del y
        effective_label_ends = label_end_times if label_end_times is not None else groups
        for fold in self.iter_folds(
            X,
            sample_times=sample_times,
            label_end_times=effective_label_ends,
        ):
            yield fold.train, fold.test

    def get_n_splits(
        self,
        X: Sequence[Any] | pd.DataFrame | pd.Series | np.ndarray | None = None,
        y: Sequence[Any] | None = None,
        groups: Sequence[Any] | None = None,
    ) -> int:
        del y
        if X is None:
            raise ValueError("X is required because the number of folds is data-dependent")
        return sum(1 for _ in self.split(X, groups=groups))


__all__ = ["Fold", "PurgedWalkForwardSplit"]

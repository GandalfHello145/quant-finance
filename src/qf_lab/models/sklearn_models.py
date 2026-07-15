"""Leakage-resistant scikit-learn baselines and walk-forward prediction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from qf_lab.models.validation import PurgedWalkForwardSplit

Task = Literal["regression", "classification"]


def make_model(
    name: str,
    *,
    task: Task = "regression",
    seed: int = 42,
    params: Mapping[str, Any] | None = None,
    scale_target: bool = False,
) -> Pipeline:
    """Construct a baseline with fold-local imputation and scaling.

    The returned object is intentionally a :class:`~sklearn.pipeline.Pipeline` so
    every call to ``fit`` estimates preprocessing from that training fold only.
    """

    options = dict(params or {})
    key = name.lower().replace("-", "_")
    if task not in {"regression", "classification"}:
        raise ValueError("task must be 'regression' or 'classification'")

    if task == "regression":
        if key in {"naive", "dummy"}:
            estimator: BaseEstimator = DummyRegressor(strategy="mean", **options)
        elif key == "ridge":
            estimator = Ridge(**({"alpha": 1.0} | options))
        elif key in {"elastic_net", "elasticnet"}:
            estimator = ElasticNet(
                **({"alpha": 0.001, "l1_ratio": 0.5, "max_iter": 5000} | options)
            )
        elif key in {"random_forest", "forest"}:
            estimator = RandomForestRegressor(
                **(
                    {"n_estimators": 200, "min_samples_leaf": 5, "n_jobs": -1, "random_state": seed}
                    | options
                )
            )
        elif key in {"hist_gradient_boosting", "gradient_boosting", "hgb"}:
            estimator = HistGradientBoostingRegressor(
                **({"max_iter": 200, "learning_rate": 0.05, "random_state": seed} | options)
            )
        else:
            raise ValueError(f"unknown regression model: {name!r}")
        if scale_target and key not in {"naive", "dummy"}:
            estimator = TransformedTargetRegressor(
                regressor=estimator,
                transformer=StandardScaler(),
            )
    else:
        if key in {"naive", "dummy"}:
            estimator = DummyClassifier(strategy="prior", **options)
        elif key in {"logistic", "logistic_regression"}:
            estimator = LogisticRegression(**({"max_iter": 2000, "random_state": seed} | options))
        elif key in {"random_forest", "forest"}:
            estimator = RandomForestClassifier(
                **(
                    {"n_estimators": 200, "min_samples_leaf": 5, "n_jobs": -1, "random_state": seed}
                    | options
                )
            )
        elif key in {"hist_gradient_boosting", "gradient_boosting", "hgb"}:
            estimator = HistGradientBoostingClassifier(
                **({"max_iter": 200, "learning_rate": 0.05, "random_state": seed} | options)
            )
        else:
            raise ValueError(f"unknown classification model: {name!r}")

    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ]
    )


def _prediction(estimator: BaseEstimator, X: pd.DataFrame, task: Task) -> np.ndarray:
    if task == "classification" and hasattr(estimator, "predict_proba"):
        probabilities = np.asarray(estimator.predict_proba(X), dtype=float)
        classes = np.asarray(getattr(estimator, "classes_", []))
        if probabilities.shape[1] == 1:
            return np.full(len(X), float(classes[0] == 1))
        positive = np.flatnonzero(classes == 1)
        column = int(positive[0]) if len(positive) else probabilities.shape[1] - 1
        return probabilities[:, column]
    return np.asarray(estimator.predict(X), dtype=float).reshape(-1)


def walk_forward_predictions(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    splitter: PurgedWalkForwardSplit,
    *,
    task: Task = "regression",
    sample_times: Sequence[Any] | None = None,
    label_end_times: Sequence[Any] | None = None,
) -> pd.DataFrame:
    """Fit a fresh pipeline per fold and return test-only predictions.

    Rows not reached by a test fold are omitted.  The function rejects duplicate
    test assignments so the chronology of each prediction is auditable.
    """

    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame so feature identity is preserved")
    target = pd.Series(np.asarray(y), index=X.index, name="actual")
    records: list[pd.DataFrame] = []
    assigned: set[int] = set()

    folds = splitter.iter_folds(
        X,
        sample_times=sample_times,
        label_end_times=label_end_times,
    )
    for fold in folds:
        if assigned.intersection(fold.test.tolist()):
            raise ValueError("a sample was assigned to more than one test fold")
        model = clone(estimator)
        model.fit(X.iloc[fold.train], target.iloc[fold.train])
        values = _prediction(model, X.iloc[fold.test], task)
        frame = pd.DataFrame(
            {
                "actual": target.iloc[fold.test].to_numpy(),
                "prediction": values,
                "fold": fold.number,
                "train_end": fold.train_end,
                "test_start": fold.test_start,
            },
            index=X.index[fold.test],
        )
        records.append(frame)
        assigned.update(fold.test.tolist())

    if not records:
        return pd.DataFrame(
            columns=["actual", "prediction", "fold", "train_end", "test_start"],
            index=X.index[:0],
        )
    return pd.concat(records).sort_index(kind="stable")


__all__ = ["Task", "make_model", "walk_forward_predictions"]

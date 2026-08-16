"""Statistical uncertainty summaries for backtested performance metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qf_lab.backtesting.metrics import performance_metrics
from qf_lab.inference.resampling import stationary_bootstrap_indices

PERFORMANCE_METRICS = (
    "annual_return",
    "annual_volatility",
    "sharpe",
    "maximum_drawdown",
)


def performance_bootstrap_intervals(
    strategy_returns: pd.DataFrame,
    *,
    periods_per_year: int,
    annual_risk_free_rate: float,
    bootstrap_samples: int,
    confidence_level: float,
    expected_block_length: float,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Return stationary-bootstrap percentile intervals by strategy and metric.

    Strategy columns are resampled separately but under identical declared
    bootstrap settings.  The function reports how many finite bootstrap
    statistics support each interval; degenerate Sharpe samples are retained as
    missing rather than silently converted to zero.
    """

    if not isinstance(strategy_returns, pd.DataFrame) or strategy_returns.empty:
        raise ValueError("strategy_returns must be a non-empty DataFrame")
    if strategy_returns.columns.duplicated().any():
        raise ValueError("strategy_returns columns must be unique")
    confidence = float(confidence_level)
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence_level must lie strictly between zero and one")

    generator = np.random.default_rng() if rng is None else rng
    tail = (1.0 - confidence) / 2.0
    rows: list[dict[str, float | int | str]] = []
    for strategy in strategy_returns.columns:
        values = strategy_returns[strategy].to_numpy(dtype=float)
        if len(values) < 2 or not np.isfinite(values).all():
            raise ValueError(f"strategy {strategy!r} must contain at least two finite returns")
        point = performance_metrics(
            values,
            periods_per_year=periods_per_year,
            annual_risk_free_rate=annual_risk_free_rate,
        )
        indices = stationary_bootstrap_indices(
            len(values),
            bootstrap_samples,
            expected_block_length=expected_block_length,
            rng=generator,
        )
        distributions = {
            metric: np.empty(bootstrap_samples, dtype=float) for metric in PERFORMANCE_METRICS
        }
        for sample in range(bootstrap_samples):
            metrics = performance_metrics(
                values[indices[sample]],
                periods_per_year=periods_per_year,
                annual_risk_free_rate=annual_risk_free_rate,
            )
            for metric in PERFORMANCE_METRICS:
                distributions[metric][sample] = metrics[metric]

        for metric in PERFORMANCE_METRICS:
            distribution = distributions[metric]
            finite = distribution[np.isfinite(distribution)]
            if len(finite) == 0:
                standard_error = lower = upper = float("nan")
            else:
                standard_error = float(np.std(finite, ddof=1)) if len(finite) > 1 else float("nan")
                lower, upper = np.quantile(finite, [tail, 1.0 - tail])
            rows.append(
                {
                    "strategy": str(strategy),
                    "metric": metric,
                    "estimate": float(point[metric]),
                    "standard_error": standard_error,
                    "ci_lower": float(lower),
                    "ci_upper": float(upper),
                    "confidence_level": confidence,
                    "bootstrap_samples": bootstrap_samples,
                    "valid_bootstrap_samples": len(finite),
                    "expected_block_length": float(expected_block_length),
                    "method": "stationary_bootstrap_percentile",
                }
            )
    return pd.DataFrame(rows)


__all__ = ["PERFORMANCE_METRICS", "performance_bootstrap_intervals"]

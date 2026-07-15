"""Vectorised-weight backtesting with explicit information and execution timing."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from qf_lab.backtesting.metrics import performance_metrics


def _panel(data: pd.DataFrame | pd.Series, name: str) -> pd.DataFrame:
    frame = data.to_frame(data.name or name) if isinstance(data, pd.Series) else data.copy()
    if frame.empty or frame.shape[1] == 0:
        raise ValueError(f"{name} cannot be empty")
    if not frame.index.is_monotonic_increasing or not frame.index.is_unique:
        raise ValueError(f"{name} index must be unique and chronological")
    if not frame.columns.is_unique:
        raise ValueError(f"{name} columns must be unique")
    return frame.astype(float)


@dataclass(frozen=True, slots=True)
class LinearCostModel:
    """Commission, spread/slippage, and convex market-impact approximation."""

    transaction_cost_bps: float = 0.0
    slippage_bps: float = 0.0
    market_impact: float = 0.0

    def __post_init__(self) -> None:
        if self.transaction_cost_bps < 0.0 or self.slippage_bps < 0.0 or self.market_impact < 0.0:
            raise ValueError("cost parameters cannot be negative")

    def fractions(self, trades: np.ndarray) -> Mapping[str, float]:
        absolute = np.abs(np.asarray(trades, dtype=float))
        turnover = float(absolute.sum())
        return {
            "commission": turnover * self.transaction_cost_bps * 1e-4,
            "slippage": turnover * self.slippage_bps * 1e-4,
            "impact": self.market_impact * float(np.power(absolute, 1.5).sum()),
        }


@dataclass(frozen=True, slots=True)
class BacktestResult:
    """Full accounting trail for a vectorised backtest."""

    initial_capital: float
    equity_curve: pd.Series
    gross_returns: pd.Series
    net_returns: pd.Series
    pretrade_weights: pd.DataFrame
    executed_weights: pd.DataFrame
    end_weights: pd.DataFrame
    turnover: pd.Series
    costs: pd.DataFrame
    periods_per_year: int

    def summary(self, annual_risk_free_rate: float = 0.0) -> Mapping[str, float]:
        metrics = dict(
            performance_metrics(
                self.net_returns,
                periods_per_year=self.periods_per_year,
                annual_risk_free_rate=annual_risk_free_rate,
            )
        )
        metrics.update(
            {
                "gross_total_return": float(np.prod(1.0 + self.gross_returns) - 1.0),
                "total_turnover": float(self.turnover.sum()),
                "total_cost": float(self.costs["total"].sum()),
                "terminal_equity": float(self.equity_curve.iloc[-1]),
            }
        )
        return metrics


class VectorizedBacktester:
    """Backtest target weights with mandatory lag and drift-aware trading.

    Return row ``t`` is the return earned after the start-of-row rebalance.  A
    decision made on row ``t`` can therefore first affect row ``t + signal_lag``.
    An all-NaN decision row means no rebalance; a zero row means liquidation.
    """

    def __init__(
        self,
        *,
        initial_capital: float = 100_000.0,
        signal_lag: int = 1,
        cost_model: LinearCostModel | None = None,
        periods_per_year: int = 252,
        max_leverage: float = 1.5,
        target_volatility: float | None = None,
        volatility_lookback: int = 60,
        volatility_min_periods: int | None = None,
    ) -> None:
        if initial_capital <= 0.0 or signal_lag < 1 or periods_per_year <= 0:
            raise ValueError("capital and periods_per_year must be positive; signal_lag >= 1")
        if max_leverage <= 0.0:
            raise ValueError("max_leverage must be positive")
        if target_volatility is not None and target_volatility <= 0.0:
            raise ValueError("target_volatility must be positive when supplied")
        if volatility_lookback < 2:
            raise ValueError("volatility_lookback must be at least two")
        minimum = volatility_lookback if volatility_min_periods is None else volatility_min_periods
        if minimum < 2 or minimum > volatility_lookback:
            raise ValueError("volatility_min_periods must be in [2, volatility_lookback]")
        self.initial_capital = float(initial_capital)
        self.signal_lag = int(signal_lag)
        self.cost_model = cost_model or LinearCostModel()
        self.periods_per_year = int(periods_per_year)
        self.max_leverage = float(max_leverage)
        self.target_volatility = target_volatility
        self.volatility_lookback = int(volatility_lookback)
        self.volatility_min_periods = int(minimum)

    def _constrain_and_target_volatility(
        self,
        desired: np.ndarray,
        returns: pd.DataFrame,
        position: int,
    ) -> np.ndarray:
        result = desired.astype(float, copy=True)
        gross = float(np.abs(result).sum())
        if gross > self.max_leverage:
            result *= self.max_leverage / gross

        if self.target_volatility is None:
            return result
        start = max(0, position - self.volatility_lookback)
        # Exclude the current return: it is realised only after this rebalance.
        history = returns.iloc[start:position].dropna(how="any")
        if len(history) < self.volatility_min_periods:
            return result
        covariance = history.cov().to_numpy() * self.periods_per_year
        variance = float(result @ covariance @ result)
        if not np.isfinite(variance) or variance <= 0.0:
            return result
        current_volatility = np.sqrt(variance)
        gross = float(np.abs(result).sum())
        leverage_headroom = self.max_leverage / max(gross, 1e-15)
        result *= min(self.target_volatility / current_volatility, leverage_headroom)
        return result

    def run(
        self,
        asset_returns: pd.DataFrame | pd.Series,
        target_weights: pd.DataFrame | pd.Series,
    ) -> BacktestResult:
        observed = _panel(asset_returns, "asset_returns")
        signals = _panel(target_weights, "target_weights")
        if set(signals.columns) != set(observed.columns):
            raise ValueError("target_weights and asset_returns must contain the same assets")
        signals = signals.reindex(index=observed.index, columns=observed.columns)
        if not np.isfinite(observed.to_numpy()).all():
            raise ValueError("asset_returns must be finite; resolve missing market data explicitly")
        if np.isinf(signals.to_numpy()).any():
            raise ValueError("target_weights cannot contain infinite values")
        if (observed <= -1.0).any().any():
            raise ValueError("asset returns cannot be less than or equal to -100%")

        lagged = signals.shift(self.signal_lag)
        n_rows, n_assets = observed.shape
        pretrade_history = np.zeros((n_rows, n_assets), dtype=float)
        executed_history = np.zeros((n_rows, n_assets), dtype=float)
        end_history = np.zeros((n_rows, n_assets), dtype=float)
        gross_returns = np.zeros(n_rows, dtype=float)
        net_returns = np.zeros(n_rows, dtype=float)
        turnovers = np.zeros(n_rows, dtype=float)
        cost_rows = np.zeros((n_rows, 4), dtype=float)
        equity_values = np.zeros(n_rows, dtype=float)

        equity = self.initial_capital
        drifted = np.zeros(n_assets, dtype=float)
        for position in range(n_rows):
            pretrade_history[position] = drifted
            row = lagged.iloc[position]
            missing = row.isna().to_numpy()
            if missing.all():
                desired = drifted.copy()
            elif missing.any():
                raise ValueError(
                    f"target_weights row {row.name!r} is partially missing; use all NaN to hold"
                )
            else:
                desired = self._constrain_and_target_volatility(
                    row.to_numpy(dtype=float), observed, position
                )

            trades = desired - drifted
            turnover = float(np.abs(trades).sum())
            fractions = self.cost_model.fractions(trades)
            total_fraction = float(sum(fractions.values()))
            if total_fraction >= 1.0:
                raise RuntimeError("trading costs consumed the entire portfolio")

            asset_return = observed.iloc[position].to_numpy(dtype=float)
            gross_return = float(desired @ asset_return)
            if 1.0 + gross_return <= 0.0:
                raise RuntimeError("portfolio equity became nonpositive before costs")
            equity_before = equity
            net_return = (1.0 - total_fraction) * (1.0 + gross_return) - 1.0
            equity *= 1.0 + net_return
            if equity <= 0.0:
                raise RuntimeError("portfolio equity became nonpositive")

            drifted = desired * (1.0 + asset_return) / (1.0 + gross_return)
            executed_history[position] = desired
            end_history[position] = drifted
            gross_returns[position] = gross_return
            net_returns[position] = net_return
            turnovers[position] = turnover
            component_dollars = (
                np.asarray([fractions["commission"], fractions["slippage"], fractions["impact"]])
                * equity_before
            )
            cost_rows[position, :3] = component_dollars
            cost_rows[position, 3] = float(component_dollars.sum())
            equity_values[position] = equity

        index = observed.index
        columns = observed.columns
        return BacktestResult(
            initial_capital=self.initial_capital,
            equity_curve=pd.Series(equity_values, index=index, name="equity"),
            gross_returns=pd.Series(gross_returns, index=index, name="gross_return"),
            net_returns=pd.Series(net_returns, index=index, name="net_return"),
            pretrade_weights=pd.DataFrame(pretrade_history, index=index, columns=columns),
            executed_weights=pd.DataFrame(executed_history, index=index, columns=columns),
            end_weights=pd.DataFrame(end_history, index=index, columns=columns),
            turnover=pd.Series(turnovers, index=index, name="turnover"),
            costs=pd.DataFrame(
                cost_rows,
                index=index,
                columns=["commission", "slippage", "impact", "total"],
            ),
            periods_per_year=self.periods_per_year,
        )


def run_backtest(
    asset_returns: pd.DataFrame | pd.Series,
    target_weights: pd.DataFrame | pd.Series,
    **kwargs: Any,
) -> BacktestResult:
    """Convenience wrapper around :class:`VectorizedBacktester`."""

    return VectorizedBacktester(**kwargs).run(asset_returns, target_weights)


__all__ = [
    "BacktestResult",
    "LinearCostModel",
    "VectorizedBacktester",
    "run_backtest",
]

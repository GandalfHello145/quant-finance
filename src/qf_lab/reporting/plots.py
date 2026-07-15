"""Headless Matplotlib figures for the generated research report."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "qflab-matplotlib"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qf_lab.backtesting import BacktestResult

COLORS = ("#2563eb", "#db2777", "#059669", "#d97706", "#7c3aed", "#0891b2")


def _save(figure: plt.Figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _price_figure(prices: pd.DataFrame, path: Path) -> None:
    normalized = prices.div(prices.iloc[0]).mul(100.0)
    figure, axis = plt.subplots(figsize=(10, 5.2))
    for position, column in enumerate(normalized.columns):
        axis.plot(
            normalized.index,
            normalized[column],
            label=str(column),
            linewidth=1.5,
            color=COLORS[position % len(COLORS)],
        )
    axis.set_title("Normalized price paths")
    axis.set_ylabel("Initial value = 100")
    axis.grid(alpha=0.22)
    axis.legend(ncol=min(4, len(normalized.columns)), frameon=False)
    _save(figure, path)


def _correlation_figure(returns: pd.DataFrame, path: Path) -> None:
    correlation = returns.corr()
    figure, axis = plt.subplots(figsize=(6.5, 5.5))
    image = axis.imshow(correlation.to_numpy(), vmin=-1.0, vmax=1.0, cmap="RdBu_r")
    labels = [str(column) for column in correlation.columns]
    axis.set_xticks(np.arange(len(labels)), labels=labels, rotation=45, ha="right")
    axis.set_yticks(np.arange(len(labels)), labels=labels)
    for row in range(len(labels)):
        for column in range(len(labels)):
            value = float(correlation.iloc[row, column])
            color = "white" if abs(value) > 0.55 else "#111827"
            axis.text(column, row, f"{value:.2f}", ha="center", va="center", color=color)
    axis.set_title("Return correlation")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    _save(figure, path)


def _distribution_figure(portfolio_returns: pd.Series, path: Path) -> None:
    values = portfolio_returns.dropna().to_numpy(dtype=float)
    figure, axis = plt.subplots(figsize=(8.5, 4.8))
    axis.hist(values, bins=50, density=True, color="#2563eb", alpha=0.75, edgecolor="white")
    if len(values) > 1 and np.std(values, ddof=1) > 0.0:
        mean = float(np.mean(values))
        standard_deviation = float(np.std(values, ddof=1))
        grid = np.linspace(values.min(), values.max(), 300)
        density = np.exp(-0.5 * ((grid - mean) / standard_deviation) ** 2) / (
            standard_deviation * np.sqrt(2.0 * np.pi)
        )
        axis.plot(grid, density, color="#dc2626", linewidth=2.0, label="Gaussian reference")
        axis.legend(frameon=False)
    axis.axvline(0.0, color="#111827", linewidth=0.9, alpha=0.6)
    axis.set_title("Portfolio return distribution")
    axis.set_xlabel("Periodic simple return")
    axis.set_ylabel("Density")
    axis.grid(alpha=0.18)
    _save(figure, path)


def _equity_figure(backtests: Mapping[str, BacktestResult], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(10, 5.2))
    for position, (name, result) in enumerate(backtests.items()):
        equity = result.equity_curve
        normalized = equity / float(equity.iloc[0])
        axis.plot(
            normalized.index,
            normalized,
            label=name.replace("_", " ").title(),
            linewidth=1.5,
            color=COLORS[position % len(COLORS)],
        )
    axis.set_title("Strategy equity")
    axis.set_ylabel("Growth of one unit")
    axis.grid(alpha=0.22)
    axis.legend(frameon=False)
    _save(figure, path)


def _drawdown_figure(backtests: Mapping[str, BacktestResult], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(10, 4.8))
    for position, (name, result) in enumerate(backtests.items()):
        equity = result.equity_curve
        drawdown = equity / equity.cummax() - 1.0
        axis.plot(
            drawdown.index,
            drawdown,
            label=name.replace("_", " ").title(),
            linewidth=1.25,
            color=COLORS[position % len(COLORS)],
        )
    axis.set_title("Strategy drawdowns")
    axis.set_ylabel("Drawdown")
    axis.grid(alpha=0.22)
    axis.legend(frameon=False)
    _save(figure, path)


def _weights_figure(weights: pd.Series, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8.5, 4.8))
    colors = [COLORS[position % len(COLORS)] for position in range(len(weights))]
    axis.bar([str(index) for index in weights.index], weights.to_numpy(), color=colors)
    axis.axhline(0.0, color="#111827", linewidth=0.8)
    axis.set_title("Full-sample diagnostic portfolio weights")
    axis.set_ylabel("Weight")
    axis.tick_params(axis="x", rotation=30)
    axis.grid(axis="y", alpha=0.2)
    _save(figure, path)


def create_research_figures(
    *,
    output_directory: str | Path,
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    portfolio_returns: pd.Series,
    portfolio_weights: pd.Series,
    backtests: Mapping[str, BacktestResult],
) -> dict[str, Path]:
    """Create the standard set of deterministic report figures."""

    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {
        "prices": directory / "prices.png",
        "correlation": directory / "correlation.png",
        "distribution": directory / "return_distribution.png",
        "weights": directory / "portfolio_weights.png",
        "equity": directory / "equity_curve.png",
        "drawdown": directory / "drawdown.png",
    }
    _price_figure(prices, paths["prices"])
    _correlation_figure(returns, paths["correlation"])
    _distribution_figure(portfolio_returns, paths["distribution"])
    _weights_figure(portfolio_weights, paths["weights"])
    _equity_figure(backtests, paths["equity"])
    _drawdown_figure(backtests, paths["drawdown"])
    return paths

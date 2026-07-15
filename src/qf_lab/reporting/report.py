"""Markdown research-report rendering without a template dependency."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd


def _markdown_table(frame: pd.DataFrame, *, float_digits: int = 6) -> str:
    if frame.empty:
        return "_No rows were produced._"
    display = frame.copy()
    for column in display.select_dtypes(include="number").columns:
        display[column] = display[column].map(
            lambda value: "" if pd.isna(value) else f"{float(value):.{float_digits}g}"
        )
    headers = [str(column) for column in display.columns]
    rows = [[str(value) for value in row] for row in display.itertuples(index=False, name=None)]
    widths = [
        max(len(headers[position]), *(len(row[position]) for row in rows))
        for position in range(len(headers))
    ]

    def render(row: list[str]) -> str:
        return (
            "| "
            + " | ".join(value.ljust(widths[position]) for position, value in enumerate(row))
            + " |"
        )

    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    return "\n".join([render(headers), separator, *(render(row) for row in rows)])


def _metric_table(metrics: Mapping[str, Mapping[str, float]]) -> pd.DataFrame:
    return pd.DataFrame(metrics).T.rename_axis("strategy").reset_index()


def render_research_report(
    *,
    path: str | Path,
    title: str,
    run_id: str,
    data_summary: Mapping[str, Any],
    descriptive_statistics: pd.DataFrame,
    portfolio_weights: pd.Series,
    risk_metrics: pd.DataFrame,
    model_comparison: pd.DataFrame,
    backtest_metrics: Mapping[str, Mapping[str, float]],
    scenario_results: pd.DataFrame,
    factor_results: pd.DataFrame,
    figures: Mapping[str, Path],
    backtest_model: str | None,
    model_backtest_enabled: bool,
) -> Path:
    """Render a review-oriented Markdown report linked to its figure bundle."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    relative_figures = {
        name: figure.relative_to(destination.parent).as_posix() for name, figure in figures.items()
    }
    weights = portfolio_weights.rename("weight").rename_axis("asset").reset_index()
    if not model_backtest_enabled:
        model_backtest_note = (
            "No model strategy is backtested: multi-period forecast labels are evaluated "
            "statistically but are not converted directly into one-period P&L."
        )
    elif backtest_model is None:
        model_backtest_note = (
            "No economic model strategy was requested; `model.backtest_model` is null."
        )
    else:
        model_backtest_note = (
            f"The economic model strategy is predeclared as `{backtest_model}`; it is not the "
            "winner selected from this comparison table."
        )
    lines = [
        f"# {title}",
        "",
        f"**Run ID:** `{run_id}`",
        "",
        "> Research and educational output. This report is not financial advice and does not",
        "> establish future profitability.",
        "",
        "## Executive summary",
        "",
        "This run applies one explicit configuration to validated price data, causal features,",
        "statistical risk estimators, constrained portfolio construction, chronological model",
        "evaluation, and lagged cost-aware backtesting. Advanced forecasts are compared with",
        "transparent baselines; synthetic results test implementation behavior only.",
        "",
        "## Data and conventions",
        "",
        *[f"- **{key.replace('_', ' ').title()}:** {value}" for key, value in data_summary.items()],
        "- Returns used by the backtester are simple returns.",
        "- Risk values use the positive-loss convention.",
        "- Annualisation is explicit and does not infer an exchange calendar.",
        "- Target weights are delayed by at least one bar before earning returns.",
        "",
        f"![Normalized price paths]({relative_figures['prices']})",
        "",
        "## Descriptive analysis",
        "",
        _markdown_table(descriptive_statistics.rename_axis("asset").reset_index()),
        "",
        f"![Return correlation]({relative_figures['correlation']})",
        "",
        "## Factor diagnostics",
        "",
        _markdown_table(factor_results),
        "",
        "CAPM coefficients are descriptive time-series estimates. They do not imply that the",
        "factor relation is stable or causal.",
        "",
        "## Portfolio construction",
        "",
        _markdown_table(weights),
        "",
        f"![Portfolio weights]({relative_figures['weights']})",
        "",
        "The table above is a full-sample diagnostic allocation and is not applied from the",
        "start of the backtest. Strategic targets are re-estimated on expanding history at",
        "each configured rebalance and then delayed by the execution lag.",
        "",
        "## Tail risk",
        "",
        _markdown_table(risk_metrics),
        "",
        f"![Return distribution]({relative_figures['distribution']})",
        "",
        "Historical, Gaussian, Cornish-Fisher, and Monte Carlo estimates answer different",
        "model questions. Their agreement is not guaranteed, especially in small or",
        "nonstationary samples.",
        "The `horizon_periods` column is explicit. Multi-period Monte Carlo uses an IID",
        "mean/covariance scaling approximation rather than a fitted path-dependent process.",
        "",
        "## Deterministic stress scenarios",
        "",
        _markdown_table(scenario_results),
        "",
        "Scenario losses are mechanical responses to specified one-period shocks, not",
        "probabilities or forecasts.",
        "",
        "## Walk-forward model comparison",
        "",
        _markdown_table(model_comparison),
        "",
        "All reported prediction metrics use stitched chronological test folds. Imputation and",
        "scaling are fitted independently inside every training fold. Training loss is not",
        "reported as evidence of predictive value.",
        model_backtest_note,
        "",
        "## Backtest comparison",
        "",
        _markdown_table(_metric_table(backtest_metrics)),
        "",
        f"![Strategy equity]({relative_figures['equity']})",
        "",
        f"![Strategy drawdowns]({relative_figures['drawdown']})",
        "",
        "Net returns include the configured proportional transaction cost and slippage. The",
        "simulation does not model order books, capacity, borrow, taxes, or operational risk.",
        "",
        "## Leakage safeguards",
        "",
        "- Rolling and technical features use strictly prior observations.",
        "- Validation folds are chronological, non-overlapping, and purged by forecast horizon.",
        "- Fold-local pipelines fit imputation and scaling only on training rows.",
        "- Strategy targets are shifted centrally by the backtesting engine.",
        "- Covariance used for execution-time volatility targeting excludes the current return.",
        "",
        "## Limitations",
        "",
        "- Synthetic prices cannot demonstrate a real trading edge.",
        "- Historical results depend on universe, period, adjustments, and model-search choices.",
        "- Public provider data may contain revision and survivorship biases.",
        "- Tail behavior, dependence, market impact, and regime change are only approximated.",
        "- Reusing the reported test interval for further selection spends its out-of-sample",
        "  status.",
        "",
        "## Reproducibility",
        "",
        "The accompanying `run_manifest.json` records the configuration hash, data hash, seed,",
        "Git commit when available, interpreter, platform, package versions, and leakage",
        "controls. Tables in this report are also saved as machine-readable CSV/JSON artifacts.",
        "",
    ]
    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination

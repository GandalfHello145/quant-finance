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
    common_backtest_metrics: Mapping[str, Mapping[str, float]],
    comparison_window: Mapping[str, Any],
    performance_inference: pd.DataFrame,
    reality_check: Mapping[str, Any],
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
        "Factor coefficients use the explicitly recorded leave-one-out equal-weight universe",
        "proxy, not an external market portfolio. They are descriptive time-series estimates",
        "and do not imply that the relation is stable, causal, or a CAPM test.",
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
        "### Common-window comparison",
        "",
        (
            f"All strategies are rebased to the common window from "
            f"`{comparison_window.get('common_start', 'unknown')}` through "
            f"`{comparison_window.get('common_end', 'unknown')}` "
            f"({comparison_window.get('common_observations', 'unknown')} observations)."
        ),
        "The start is the latest first executable target or out-of-sample forecast among",
        "the compared strategies. This avoids rewarding later-inception strategies for",
        "uninvested warm-up periods.",
        "",
        _markdown_table(_metric_table(common_backtest_metrics)),
        "",
        "Currency costs and terminal equity in this table are recomputed from the configured",
        "initial capital on the common window; they are not copied from the earlier lifecycle",
        "path.",
        "",
        "### Full-lifecycle diagnostics",
        "",
        _markdown_table(_metric_table(backtest_metrics)),
        "",
        "Full-lifecycle rows retain each strategy's own warm-up and inception history and",
        "therefore should not be used alone to rank strategies with different availability.",
        "",
        f"![Strategy equity]({relative_figures['equity']})",
        "",
        f"![Strategy drawdowns]({relative_figures['drawdown']})",
        "",
        "Net returns include the configured proportional transaction cost and slippage. The",
        "simulation does not model order books, capacity, borrow, taxes, or operational risk.",
        "",
        "## Statistical uncertainty and data snooping",
        "",
        _markdown_table(performance_inference),
        "",
        (
            "Stationary-bootstrap percentile intervals preserve local serial dependence under "
            "the declared mean block length. They require an approximately stationary, "
            "weakly dependent process and do not repair a structural break."
            if not performance_inference.empty
            else "Dependence-aware performance intervals were disabled for this run."
        ),
        "",
        (
            f"White's Reality Check compares `{reality_check.get('best_candidate')}` and the "
            f"other declared candidates with benchmark `{reality_check.get('benchmark')}`. "
            f"The familywise bootstrap p-value is `{reality_check.get('p_value')}`."
            if reality_check.get("p_value") is not None
            else "No multi-strategy Reality Check result was produced."
        ),
        "",
        str(reality_check.get("scope_warning", "")),
        (
            "See the repository's [research-inference methodology]"
            "(https://github.com/GandalfHello145/quant-finance/blob/main/docs/"
            "research_inference.md) for hypotheses, equations, assumptions, and primary "
            "references."
        ),
        "",
        "## Leakage safeguards",
        "",
        "- Rolling and technical features use strictly prior observations.",
        "- Validation folds are chronological, non-overlapping, and purged by forecast horizon.",
        "- Fold-local pipelines fit imputation and scaling only on training rows.",
        "- Strategy targets are shifted centrally by the backtesting engine.",
        "- A missing one-period model forecast is an explicit cash target, not a hold signal.",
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
        "- The Reality Check covers only the disclosed strategies in this run; it cannot infer",
        "  unrecorded prior trials or discretionary research choices.",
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

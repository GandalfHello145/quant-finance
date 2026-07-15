"""Complete reproducible quantitative-finance research pipeline."""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from qf_lab.analytics import descriptive_statistics, estimate_covariance, fit_capm
from qf_lab.backtesting import BacktestResult, LinearCostModel, VectorizedBacktester
from qf_lab.config import LabConfig
from qf_lab.data import (
    SyntheticMarketConfig,
    generate_regime_switching_market,
    load_csv_prices,
    load_yfinance_prices,
)
from qf_lab.exceptions import ConfigurationError, OptimizationError
from qf_lab.features import build_return_prediction_dataset, compute_returns
from qf_lab.models import (
    PurgedWalkForwardSplit,
    classification_metrics,
    make_model,
    regression_metrics,
    walk_forward_predictions,
)
from qf_lab.optimization import (
    efficient_frontier,
    maximum_sharpe_portfolio,
    minimum_variance_portfolio,
    risk_parity_portfolio,
)
from qf_lab.reporting import create_research_figures, render_research_report, write_json
from qf_lab.reproducibility import build_manifest, seed_everything
from qf_lab.risk import (
    cornish_fisher_var_es,
    fit_garch11,
    gaussian_var_es,
    historical_var_es,
    monte_carlo_portfolio_risk,
    scenario_analysis,
)
from qf_lab.strategies import (
    buy_and_hold_weights,
    mean_reversion_weights,
    moving_average_crossover_weights,
)


@dataclass(frozen=True, slots=True)
class ResearchRun:
    """In-memory results and durable artifact location for one research run."""

    run_id: str
    output_directory: Path
    prices: pd.DataFrame
    returns: pd.DataFrame
    portfolio_weights: pd.Series
    descriptive_statistics: pd.DataFrame
    risk_metrics: pd.DataFrame
    model_comparison: pd.DataFrame
    backtests: Mapping[str, BacktestResult]
    report_path: Path


def _dataframe_hash(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    digest.update("|".join(map(str, frame.columns)).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(frame.index).to_numpy().tobytes())
    digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return digest.hexdigest()


def _missing_policy(name: str) -> Literal["raise", "drop", "ffill"]:
    if name == "raise":
        return "raise"
    if name == "drop":
        return "drop"
    if name == "forward_fill":
        return "ffill"
    raise ConfigurationError(f"Unknown missing-value policy: {name}")


def _load_prices(config: LabConfig) -> tuple[pd.DataFrame, Mapping[str, Any]]:
    data = config.data
    if data.source == "synthetic":
        count = len(data.symbols)
        market = generate_regime_switching_market(
            SyntheticMarketConfig(
                symbols=data.symbols,
                periods=data.synthetic_observations,
                start=data.start,
                seed=config.project.seed,
                initial_prices=data.synthetic_start_price,
                annual_drifts=tuple(np.linspace(0.045, 0.095, count)),
                annual_volatilities=tuple(np.linspace(0.14, 0.26, count)),
                correlation=0.42,
            )
        )
        regimes = market.regimes.value_counts().to_dict()
        return market.prices, {
            "source": "deterministic regime-switching simulation",
            "seed": config.project.seed,
            "regime_counts": regimes,
        }
    if data.source == "csv":
        if data.csv_path is None:
            raise ConfigurationError("A CSV source requires data.csv_path")
        return (
            load_csv_prices(
                data.csv_path,
                missing_policy=_missing_policy(data.missing_policy),
            ),
            {"source": str(Path(data.csv_path).resolve())},
        )
    if data.source != "yahoo":
        raise ConfigurationError(f"Unsupported data source: {data.source}")
    if config.project.offline:
        raise ConfigurationError("The configuration is offline but requests the Yahoo data source")
    auto_adjust = data.auto_adjust
    prices = load_yfinance_prices(
        data.symbols,
        start=data.start,
        end=data.end,
        auto_adjust=auto_adjust,
        field=data.price_column,
        missing_policy=_missing_policy(data.missing_policy),
    )
    return prices, {
        "source": "Yahoo Finance adapter",
        "price_field": data.price_column,
        "auto_adjust": auto_adjust,
        "downloaded_at_run_time": True,
    }


def _descriptive_table(returns: pd.DataFrame) -> pd.DataFrame:
    rows = {
        str(column): descriptive_statistics(returns[column].to_numpy())
        for column in returns.columns
    }
    return pd.DataFrame(rows).T


def _cap_long_only(weights: np.ndarray, cap: float) -> np.ndarray:
    base = np.maximum(np.asarray(weights, dtype=float), 0.0)
    if cap * len(base) < 1.0 - 1e-12:
        raise ConfigurationError(
            "portfolio.max_weight is infeasible for the selected number of assets"
        )
    if float(base.sum()) <= 0.0:
        base = np.ones_like(base)
    result = np.zeros_like(base)
    active = np.ones(len(base), dtype=bool)
    remaining = 1.0
    while active.any():
        active_base = base[active]
        denominator = float(active_base.sum())
        shares = (
            np.full(active.sum(), remaining / active.sum())
            if denominator <= 0.0
            else remaining * active_base / denominator
        )
        capped = shares > cap
        active_positions = np.flatnonzero(active)
        if not capped.any():
            result[active_positions] = shares
            break
        capped_positions = active_positions[capped]
        result[capped_positions] = cap
        remaining -= cap * len(capped_positions)
        active[capped_positions] = False
    if not np.isclose(result.sum(), 1.0, atol=1e-12) or np.any(result > cap + 1e-12):
        raise RuntimeError("failed to project portfolio weights onto the capped simplex")
    return result


def _portfolio(
    config: LabConfig,
    returns: pd.DataFrame,
) -> tuple[pd.Series, Mapping[str, Any], np.ndarray, np.ndarray]:
    periods = config.features.periods_per_year
    covariance_estimate = estimate_covariance(
        returns.to_numpy(),
        method=config.portfolio.covariance_method,
        decay=config.risk.ewma_decay,
        ensure_psd=True,
        minimum_eigenvalue=1e-12,
    )
    covariance = covariance_estimate.matrix * periods
    mean_returns = returns.mean().to_numpy(dtype=float) * periods
    method = config.portfolio.method
    optimization_metadata: dict[str, Any] = {
        "method": method,
        "covariance_method": covariance_estimate.method,
        "covariance_repaired": covariance_estimate.repaired,
        "observations": covariance_estimate.n_observations,
    }

    bounds = [
        (0.0, config.portfolio.max_weight)
        if config.portfolio.long_only
        else (-config.portfolio.max_weight, config.portfolio.max_weight)
        for _ in returns.columns
    ]
    if config.portfolio.max_weight * len(bounds) < 1.0 - 1e-12:
        raise ConfigurationError(
            "portfolio.max_weight is infeasible for the selected number of assets"
        )
    if method == "equal_weight":
        weights = np.full(returns.shape[1], 1.0 / returns.shape[1])
    elif method == "inverse_volatility":
        inverse = 1.0 / np.sqrt(np.diag(covariance))
        weights = inverse / inverse.sum()
    elif method == "minimum_variance":
        result = minimum_variance_portfolio(
            covariance,
            mean_returns=mean_returns,
            long_only=config.portfolio.long_only,
            bounds=bounds,
        )
        if not result.success:
            raise OptimizationError(f"minimum-variance optimisation failed: {result.message}")
        weights = result.weights
        optimization_metadata.update(
            success=result.success,
            objective=result.objective_value,
            message=result.message,
        )
    elif method == "maximum_sharpe":
        result = maximum_sharpe_portfolio(
            mean_returns,
            covariance,
            risk_free_rate=config.portfolio.risk_free_rate,
            long_only=config.portfolio.long_only,
            bounds=bounds,
        )
        if not result.success:
            raise OptimizationError(f"maximum-Sharpe optimisation failed: {result.message}")
        weights = result.weights
        optimization_metadata.update(
            success=result.success,
            objective=result.objective_value,
            message=result.message,
        )
    elif method == "risk_parity":
        result = risk_parity_portfolio(covariance)
        if not result.success:
            raise OptimizationError(f"risk-parity optimisation failed: {result.message}")
        weights = result.weights
        optimization_metadata.update(
            success=result.success,
            objective=result.objective_value,
            message=result.message,
        )
    else:
        raise ConfigurationError(f"Unsupported portfolio method: {method}")

    if config.portfolio.long_only or method in {"equal_weight", "inverse_volatility"}:
        weights = _cap_long_only(weights, config.portfolio.max_weight)
    series = pd.Series(weights, index=returns.columns, name="weight")
    optimization_metadata.update(
        expected_annual_return=float(weights @ mean_returns),
        expected_annual_volatility=float(np.sqrt(weights @ covariance @ weights)),
    )
    return series, optimization_metadata, mean_returns, covariance


def _factor_table(returns: pd.DataFrame, config: LabConfig) -> pd.DataFrame:
    market = returns.mean(axis=1)
    periodic_risk_free = (1.0 + config.portfolio.risk_free_rate) ** (
        1.0 / config.features.periods_per_year
    ) - 1.0
    rows: list[dict[str, Any]] = []
    for asset in returns.columns:
        result = fit_capm(
            returns[asset].to_numpy(),
            market.to_numpy(),
            risk_free=periodic_risk_free,
            covariance_type="hac",
            max_lags=5,
        )
        rows.append(
            {
                "asset": asset,
                "alpha_periodic": float(np.asarray(result.alpha).reshape(-1)[0]),
                "beta": float(np.asarray(result.betas).reshape(-1)[0]),
                "r_squared": float(np.asarray(result.r_squared).reshape(-1)[0]),
                "alpha_t_statistic": float(np.asarray(result.t_statistics)[0, 0]),
                "observations": result.n_observations,
            }
        )
    return pd.DataFrame(rows)


def _tail_risk_table(
    config: LabConfig,
    returns: pd.DataFrame,
    weights: pd.Series,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    portfolio_returns = returns @ weights
    portfolio_returns.name = "strategic_portfolio"
    losses = -portfolio_returns.to_numpy(dtype=float)
    rows: list[dict[str, Any]] = []
    simulated = monte_carlo_portfolio_risk(
        weights.to_numpy(),
        returns.mean().to_numpy() * config.risk.monte_carlo_horizon,
        returns.cov().to_numpy() * config.risk.monte_carlo_horizon,
        simulations=config.risk.monte_carlo_paths,
        confidence=config.risk.confidence_levels[0],
        rng=rng,
    )
    for confidence in config.risk.confidence_levels:
        for method in config.risk.var_methods:
            if method == "historical":
                estimate = historical_var_es(losses, confidence=confidence)
            elif method == "gaussian":
                estimate = gaussian_var_es(
                    float(np.mean(losses)),
                    float(np.std(losses, ddof=1)),
                    confidence=confidence,
                )
            elif method == "cornish_fisher":
                estimate = cornish_fisher_var_es(losses, confidence=confidence)
            else:
                raise ConfigurationError(f"Unsupported VaR method: {method}")
            rows.append(
                {
                    "method": estimate.method,
                    "horizon_periods": 1,
                    "confidence": confidence,
                    "value_at_risk": estimate.value_at_risk,
                    "expected_shortfall": estimate.expected_shortfall,
                    "loss_mean": estimate.loss_mean,
                    "loss_volatility": estimate.loss_volatility,
                }
            )
        estimate = historical_var_es(simulated.simulated_losses, confidence=confidence)
        rows.append(
            {
                "method": simulated.risk.method,
                "horizon_periods": config.risk.monte_carlo_horizon,
                "confidence": confidence,
                "value_at_risk": estimate.value_at_risk,
                "expected_shortfall": estimate.expected_shortfall,
                "loss_mean": estimate.loss_mean,
                "loss_volatility": estimate.loss_volatility,
            }
        )

    volatilities = returns.std(ddof=1).to_numpy()
    largest_position = int(np.argmax(np.abs(weights.to_numpy())))
    scenarios = np.vstack(
        [
            np.full(returns.shape[1], -0.10),
            -3.0 * volatilities,
            np.where(np.arange(returns.shape[1]) % 2 == 0, -0.15, 0.08),
            np.where(np.arange(returns.shape[1]) == largest_position, -0.30, -0.03),
        ]
    )
    scenario = scenario_analysis(
        weights.to_numpy(),
        scenarios,
        portfolio_value=config.backtest.initial_capital,
        names=[
            "broad_selloff",
            "three_sigma_joint_shock",
            "cross_asset_rotation",
            "largest_asset_crash",
        ],
    )
    scenario_table = pd.DataFrame(
        {
            "scenario": scenario.names,
            "portfolio_return": scenario.portfolio_returns,
            "profit_and_loss": scenario.profit_and_loss,
            "loss": scenario.losses,
        }
    )
    return pd.DataFrame(rows), scenario_table, portfolio_returns


def _model_study(
    config: LabConfig,
    prices: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    focus = str(prices.columns[0])
    dataset = build_return_prediction_dataset(
        prices[[focus]],
        horizon=config.features.forecast_horizon,
        target_method=("log" if config.features.return_type == "log" else "arithmetic"),
        lags=config.features.lags,
        rolling_windows=config.features.volatility_windows,
        technical_windows=config.features.momentum_windows,
        include_technical=True,
    )
    X = dataset.features
    target = dataset.targets.iloc[:, 0]
    if config.model.task == "classification":
        target = (target > 0.0).astype(int)
    required_rows = (
        config.model.minimum_train_size
        + config.model.gap
        + config.features.forecast_horizon
        + config.model.test_size
    )
    if len(X) < required_rows:
        raise ConfigurationError(
            "The supervised dataset is too short for one complete purged walk-forward fold; "
            f"received {len(X)} rows and require at least {required_rows}"
        )
    splitter = PurgedWalkForwardSplit(
        min_train_size=config.model.minimum_train_size,
        test_size=config.model.test_size,
        step_size=config.model.step_size,
        gap=config.model.gap,
        purge=config.features.forecast_horizon,
        expanding=config.model.expanding,
    )

    comparison_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    usable: dict[str, pd.DataFrame] = {}
    for configured_name in config.model.models:
        if configured_name in {"lstm", "transformer"}:
            comparison_rows.append(
                {
                    "model": configured_name,
                    "status": "optional example; not run by the core pipeline",
                    "n_predictions": 0,
                    "selected_for_backtest": False,
                }
            )
            continue
        model_name = configured_name
        params: dict[str, Any] = {}
        if config.model.task == "classification" and configured_name == "ridge":
            model_name = "logistic"
        if configured_name == "ridge" and config.model.task == "regression":
            params["alpha"] = config.model.ridge_alpha
        if configured_name == "random_forest":
            params.update(
                n_estimators=config.model.random_forest_estimators,
                max_depth=8,
            )
        estimator = make_model(
            model_name,
            task=config.model.task,
            seed=config.project.seed,
            params=params,
        )
        predictions = walk_forward_predictions(
            estimator,
            X,
            target,
            splitter,
            task=config.model.task,
        )
        if predictions.empty:
            continue
        metrics: dict[str, Any]
        if config.model.task == "regression":
            metrics = dict(
                regression_metrics(
                    predictions["actual"].to_numpy(),
                    predictions["prediction"].to_numpy(),
                )
            )
        else:
            metrics = dict(
                classification_metrics(
                    predictions["actual"].to_numpy(),
                    predictions["prediction"].to_numpy(),
                )
            )
        metrics.update(
            model=configured_name,
            status="completed",
            n_predictions=len(predictions),
            n_folds=int(predictions["fold"].nunique()),
            selected_for_backtest=(
                configured_name == config.model.backtest_model
                and config.features.forecast_horizon == 1
            ),
        )
        comparison_rows.append(metrics)
        stored = predictions.copy()
        stored.insert(0, "model", configured_name)
        prediction_frames.append(stored)
        usable[configured_name] = predictions

    comparison = pd.DataFrame(comparison_rows)
    all_predictions = (
        pd.concat(prediction_frames).sort_index(kind="stable")
        if prediction_frames
        else pd.DataFrame()
    )
    if (
        config.features.forecast_horizon == 1
        and config.model.backtest_model is not None
        and config.model.backtest_model not in usable
    ):
        raise ConfigurationError(
            f"The predeclared backtest model {config.model.backtest_model!r} produced no "
            "complete walk-forward predictions"
        )
    if not usable or config.model.backtest_model is None or config.features.forecast_horizon != 1:
        return comparison, all_predictions, None
    selected = usable.get(config.model.backtest_model)
    if selected is None:
        return comparison, all_predictions, None
    selected = selected[["prediction"]].rename(columns={"prediction": f"{focus}__prediction"})
    return comparison, all_predictions, selected


def _prediction_targets(
    returns: pd.DataFrame,
    predictions: pd.DataFrame | None,
    *,
    task: Literal["regression", "classification"] = "regression",
) -> pd.DataFrame | None:
    if predictions is None or predictions.empty:
        return None
    focus = str(returns.columns[0])
    targets = pd.DataFrame(np.nan, index=returns.index, columns=returns.columns)
    prediction_series = predictions.iloc[:, 0]
    common = targets.index.intersection(prediction_series.index)
    for timestamp in common:
        targets.loc[timestamp] = 0.0
        prediction = float(prediction_series.loc[timestamp])
        score = prediction - 0.5 if task == "classification" else prediction
        targets.loc[timestamp, focus] = float(np.sign(score))
    return targets


def _causal_portfolio_targets(config: LabConfig, returns: pd.DataFrame) -> pd.DataFrame:
    """Build expanding-window targets using information available at each decision time."""

    minimum_history = config.portfolio.minimum_history
    if len(returns) < minimum_history:
        raise ConfigurationError(
            "The return history is shorter than portfolio.minimum_history; "
            f"received {len(returns)} rows and require {minimum_history}"
        )
    targets = pd.DataFrame(np.nan, index=returns.index, columns=returns.columns)
    first_decision = minimum_history - 1
    for position in range(
        first_decision,
        len(returns),
        config.backtest.rebalance_frequency,
    ):
        history = returns.iloc[: position + 1]
        weights, _, _, _ = _portfolio(config, history)
        targets.iloc[position] = weights.reindex(returns.columns).to_numpy()
    return targets


def _run_backtests(
    config: LabConfig,
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    predictions: pd.DataFrame | None,
) -> tuple[dict[str, BacktestResult], pd.DataFrame, pd.DataFrame | None]:
    costs = LinearCostModel(
        transaction_cost_bps=config.backtest.transaction_cost_bps,
        slippage_bps=config.backtest.slippage_bps,
    )
    baseline_engine = VectorizedBacktester(
        initial_capital=config.backtest.initial_capital,
        signal_lag=config.backtest.signal_lag,
        cost_model=costs,
        periods_per_year=config.features.periods_per_year,
        max_leverage=config.backtest.max_leverage,
    )
    strategy_engine = VectorizedBacktester(
        initial_capital=config.backtest.initial_capital,
        signal_lag=config.backtest.signal_lag,
        cost_model=costs,
        periods_per_year=config.features.periods_per_year,
        max_leverage=config.backtest.max_leverage,
        target_volatility=config.backtest.target_volatility,
        volatility_lookback=min(63, max(20, len(returns) // 5)),
        volatility_min_periods=min(21, max(5, len(returns) // 10)),
    )

    aligned_prices = prices.reindex(returns.index)
    benchmark = buy_and_hold_weights(aligned_prices)
    trend = moving_average_crossover_weights(
        prices,
        short_window=21,
        long_window=63,
        long_short=False,
    ).reindex(returns.index)
    reversion = mean_reversion_weights(
        prices,
        lookback=21,
        entry_z=1.25,
        long_short=True,
    ).reindex(returns.index)
    strategic = _causal_portfolio_targets(config, returns)

    results = {
        "buy_and_hold": baseline_engine.run(returns, benchmark),
        "strategic_portfolio": strategy_engine.run(returns, strategic),
        "trend": strategy_engine.run(returns, trend),
        "mean_reversion": strategy_engine.run(returns, reversion),
    }
    model_targets = (
        _prediction_targets(returns, predictions, task=config.model.task)
        if config.features.forecast_horizon == 1
        else None
    )
    if model_targets is not None and model_targets.notna().all(axis=1).any():
        results["walk_forward_model"] = strategy_engine.run(returns, model_targets)
    return results, strategic, model_targets


def _frontier_table(
    config: LabConfig,
    mean_returns: np.ndarray,
    covariance: np.ndarray,
    columns: pd.Index,
) -> pd.DataFrame:
    if len(mean_returns) < 2 or np.allclose(mean_returns.min(), mean_returns.max()):
        return pd.DataFrame()
    lower = 0.0 if config.portfolio.long_only else -config.portfolio.max_weight
    bounds = [(lower, config.portfolio.max_weight) for _ in columns]

    def feasible_extreme(maximize: bool) -> float:
        weights = np.full(len(columns), lower, dtype=float)
        remaining = 1.0 - float(weights.sum())
        order = np.argsort(mean_returns)
        if maximize:
            order = order[::-1]
        for position in order:
            addition = min(remaining, config.portfolio.max_weight - lower)
            weights[position] += addition
            remaining -= addition
            if remaining <= 1e-12:
                break
        if remaining > 1e-10:
            raise ConfigurationError(
                "portfolio bounds cannot satisfy the full-investment constraint"
            )
        return float(weights @ mean_returns)

    minimum_return = feasible_extreme(False)
    maximum_return = feasible_extreme(True)
    targets = np.linspace(minimum_return, maximum_return, 15)
    frontier = efficient_frontier(
        mean_returns,
        covariance,
        targets,
        long_only=config.portfolio.long_only,
        bounds=bounds,
    )
    table = pd.DataFrame(
        frontier.weights,
        columns=[f"weight_{column}" for column in columns],
    )
    table.insert(0, "volatility", frontier.volatilities)
    table.insert(0, "target_return", frontier.target_returns)
    return table


def run_research_pipeline(
    config: LabConfig,
    *,
    project_root: str | Path = ".",
) -> ResearchRun:
    """Execute the complete analysis and persist an auditable artifact bundle."""

    root = Path(project_root).resolve()
    rng = seed_everything(config.project.seed)
    prices, source_metadata = _load_prices(config)
    simple_returns = compute_returns(prices, method="arithmetic", drop_missing=True)
    analytical_returns = compute_returns(
        prices,
        method="log" if config.features.return_type == "log" else "arithmetic",
        drop_missing=True,
    )
    data_hash = _dataframe_hash(prices)
    output_root = Path(config.project.output_dir)
    if not output_root.is_absolute():
        output_root = root / output_root
    manifest = build_manifest(
        config=config.to_dict(),
        data_hash=data_hash,
        seed=config.project.seed,
        project_root=root,
        output_root=output_root,
    )
    run_directory = Path(manifest.artifact_directory)
    figure_directory = run_directory / "figures"
    if run_directory.exists():
        if run_directory.is_symlink() or not run_directory.is_dir():
            raise ConfigurationError(
                f"Refusing to replace non-directory artifact path: {run_directory}"
            )
        shutil.rmtree(run_directory)
    run_directory.mkdir(parents=True, exist_ok=True)

    descriptive = _descriptive_table(analytical_returns)
    weights, optimization_metadata, mean_returns, covariance = _portfolio(config, simple_returns)
    factors = _factor_table(simple_returns, config)
    risk_metrics, scenarios, portfolio_returns = _tail_risk_table(
        config, simple_returns, weights, rng
    )
    model_comparison, predictions, selected_predictions = _model_study(config, prices)
    backtests, strategic_targets, model_targets = _run_backtests(
        config,
        prices,
        simple_returns,
        selected_predictions,
    )
    backtest_metrics = {
        name: dict(result.summary(config.portfolio.risk_free_rate))
        for name, result in backtests.items()
    }
    frontier = _frontier_table(config, mean_returns, covariance, simple_returns.columns)

    try:
        garch = fit_garch11(portfolio_returns.to_numpy())
        volatility_diagnostics: Mapping[str, Any] = {
            "garch_omega": garch.omega,
            "garch_alpha": garch.alpha,
            "garch_beta": garch.beta,
            "garch_persistence": garch.alpha + garch.beta,
            "garch_log_likelihood": garch.log_likelihood,
            "garch_converged": garch.converged,
            "garch_message": garch.message,
        }
    except (ValueError, RuntimeError) as exc:
        volatility_diagnostics = {"garch_error": str(exc)}

    prices.to_csv(run_directory / "prices.csv")
    analytical_returns.to_csv(run_directory / "returns.csv")
    descriptive.to_csv(run_directory / "descriptive_statistics.csv", index_label="asset")
    weights.to_csv(run_directory / "portfolio_weights.csv", header=True)
    risk_metrics.to_csv(run_directory / "risk_metrics.csv", index=False)
    scenarios.to_csv(run_directory / "scenario_analysis.csv", index=False)
    factors.to_csv(run_directory / "factor_diagnostics.csv", index=False)
    model_comparison.to_csv(run_directory / "model_comparison.csv", index=False)
    predictions.to_csv(run_directory / "walk_forward_predictions.csv", index_label="date")
    strategic_targets.to_csv(run_directory / "strategic_portfolio_targets.csv", index_label="date")
    if model_targets is not None:
        model_targets.to_csv(run_directory / "model_strategy_targets.csv", index_label="date")
    frontier.to_csv(run_directory / "efficient_frontier.csv", index=False)
    pd.DataFrame({name: result.equity_curve for name, result in backtests.items()}).to_csv(
        run_directory / "equity_curves.csv", index_label="date"
    )
    pd.DataFrame({name: result.net_returns for name, result in backtests.items()}).to_csv(
        run_directory / "strategy_returns.csv", index_label="date"
    )

    write_json(run_directory / "configuration.json", config.to_dict())
    write_json(run_directory / "run_manifest.json", manifest)
    write_json(run_directory / "portfolio_diagnostics.json", optimization_metadata)
    write_json(run_directory / "volatility_diagnostics.json", volatility_diagnostics)
    write_json(run_directory / "backtest_metrics.json", backtest_metrics)

    figures = create_research_figures(
        output_directory=figure_directory,
        prices=prices,
        returns=simple_returns,
        portfolio_returns=portfolio_returns,
        portfolio_weights=weights,
        backtests=backtests,
    )
    data_summary = {
        **source_metadata,
        "symbols": ", ".join(map(str, prices.columns)),
        "first_observation": prices.index.min().date(),
        "last_observation": prices.index.max().date(),
        "price_observations": len(prices),
        "return_observations": len(simple_returns),
        "annualisation": config.features.periods_per_year,
        "data_sha256": data_hash,
        "portfolio_table_scope": "full-sample diagnostic; not used as backtest weights",
        "strategic_backtest_estimation": (
            "expanding window with "
            f"{config.portfolio.minimum_history} observations before first decision"
        ),
        "predeclared_model_backtest": (
            "omitted because forecast_horizon is not one period"
            if config.features.forecast_horizon != 1
            else (config.model.backtest_model or "disabled by configuration")
        ),
    }
    report_path = render_research_report(
        path=run_directory / "report.md",
        title=config.report.title,
        run_id=manifest.run_id,
        data_summary=data_summary,
        descriptive_statistics=descriptive,
        portfolio_weights=weights,
        risk_metrics=risk_metrics,
        model_comparison=model_comparison,
        backtest_metrics=backtest_metrics,
        scenario_results=scenarios,
        factor_results=factors,
        figures=figures,
        backtest_model=config.model.backtest_model,
        model_backtest_enabled=config.features.forecast_horizon == 1,
    )
    artifact_files = sorted(
        str(path.relative_to(run_directory)) for path in run_directory.rglob("*") if path.is_file()
    )
    artifact_files.append("artifact_index.json")
    artifact_files.sort()
    write_json(
        run_directory / "artifact_index.json",
        {"run_id": manifest.run_id, "files": artifact_files},
    )
    return ResearchRun(
        run_id=manifest.run_id,
        output_directory=run_directory,
        prices=prices,
        returns=analytical_returns,
        portfolio_weights=weights,
        descriptive_statistics=descriptive,
        risk_metrics=risk_metrics,
        model_comparison=model_comparison,
        backtests=backtests,
        report_path=report_path,
    )

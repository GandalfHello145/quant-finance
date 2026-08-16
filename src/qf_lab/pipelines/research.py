"""Complete reproducible quantitative-finance research pipeline."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from qf_lab.analytics import descriptive_statistics, estimate_covariance, fit_capm
from qf_lab.backtesting import (
    BacktestResult,
    LinearCostModel,
    VectorizedBacktester,
    performance_metrics,
)
from qf_lab.config import LabConfig
from qf_lab.data import (
    SyntheticMarketConfig,
    generate_regime_switching_market,
    load_csv_prices,
    load_yfinance_prices,
)
from qf_lab.exceptions import ConfigurationError, OptimizationError
from qf_lab.features import build_return_prediction_dataset, compute_returns
from qf_lab.inference import performance_bootstrap_intervals, white_reality_check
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
    risk_contributions,
    risk_parity_portfolio,
)
from qf_lab.reporting import create_research_figures, render_research_report, write_json
from qf_lab.reproducibility import build_manifest, file_sha256, seed_everything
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


def _validate_completed_artifact_directory(
    directory: Path,
    *,
    expected_destination: Path,
) -> Mapping[str, Any]:
    """Validate one indexed bundle and return its stable run provenance."""

    try:
        index = json.loads((directory / "artifact_index.json").read_text(encoding="utf-8"))
        manifest = json.loads((directory / "run_manifest.json").read_text(encoding="utf-8"))
        declared = index["files"]
        checksums = index["checksums"]
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ConfigurationError(
            f"Existing artifact directory is not a completed indexed bundle: {directory}"
        ) from exc
    if (
        index.get("hash_algorithm") != "sha256"
        or not isinstance(declared, list)
        or not all(isinstance(value, str) for value in declared)
        or len(set(declared)) != len(declared)
        or not isinstance(checksums, dict)
    ):
        raise ConfigurationError(f"Existing artifact index is invalid: {directory}")
    discovered_paths = list(directory.rglob("*"))
    if any(path.is_symlink() for path in discovered_paths):
        raise ConfigurationError(f"Existing artifact bundle contains a symbolic link: {directory}")
    actual_paths = [path for path in discovered_paths if path.is_file()]
    actual = {path.relative_to(directory).as_posix() for path in actual_paths}
    declared_set = set(declared)
    hashed = actual.difference({"artifact_index.json"})
    if declared_set != actual or set(checksums) != hashed:
        raise ConfigurationError(f"Existing artifact inventory is incomplete: {directory}")
    for relative in sorted(hashed):
        expected = checksums[relative]
        if (
            not isinstance(expected, str)
            or len(expected) != 64
            or file_sha256(directory / relative) != expected
        ):
            raise ConfigurationError(
                f"Existing artifact checksum does not match for {relative}: {directory}"
            )
    if not isinstance(manifest, dict):
        raise ConfigurationError(f"Existing run manifest is invalid: {directory}")
    run_id = index.get("run_id")
    if (
        not isinstance(run_id, str)
        or run_id != expected_destination.name
        or manifest.get("run_id") != run_id
    ):
        raise ConfigurationError(f"Artifact run identifiers do not match: {directory}")
    artifact_directory = manifest.get("artifact_directory")
    if (
        not isinstance(artifact_directory, str)
        or Path(artifact_directory).resolve() != expected_destination.resolve()
    ):
        raise ConfigurationError(f"Artifact manifest path does not match: {directory}")
    provenance_keys = (
        "run_id",
        "seed",
        "configuration_hash",
        "data_hash",
        "source_hash",
        "python_version",
        "platform",
        "package_versions",
    )
    return {
        "provenance": {key: manifest.get(key) for key in provenance_keys},
        # Creation time changes on an otherwise identical rerun, so compare all
        # substantive payloads while excluding only its containing manifest.
        "payload_checksums": {
            relative: checksums[relative]
            for relative in sorted(hashed.difference({"run_manifest.json"}))
        },
    }


def _publish_staged_directory(staging: Path, destination: Path) -> None:
    """Publish a completed bundle once; preserve an identical valid run immutably."""

    if not staging.is_dir() or staging.is_symlink():
        raise ConfigurationError(f"Artifact staging path is not a directory: {staging}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged_provenance = _validate_completed_artifact_directory(
        staging,
        expected_destination=destination,
    )
    if destination.exists() or destination.is_symlink():
        if destination.is_symlink() or not destination.is_dir():
            raise ConfigurationError(
                f"Refusing to replace non-directory artifact path: {destination}"
            )
        existing_provenance = _validate_completed_artifact_directory(
            destination,
            expected_destination=destination,
        )
        if existing_provenance["provenance"] != staged_provenance["provenance"]:
            raise ConfigurationError(
                f"Existing artifact provenance conflicts with staged run: {destination}"
            )
        if existing_provenance["payload_checksums"] != staged_provenance["payload_checksums"]:
            raise ConfigurationError(
                f"Existing artifact payload conflicts with staged run: {destination}"
            )
        shutil.rmtree(staging)
        return
    os.replace(staging, destination)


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

    uncapped_weights = np.asarray(weights, dtype=float).copy()
    if config.portfolio.long_only or method in {"equal_weight", "inverse_volatility"}:
        weights = _cap_long_only(weights, config.portfolio.max_weight)
    if method == "risk_parity":
        contributions = risk_contributions(weights, covariance)
        contribution_total = float(np.sum(contributions))
        achieved_budgets = contributions / contribution_total
        target_budgets = np.full(len(weights), 1.0 / len(weights))
        cap_changed_solution = not np.allclose(weights, uncapped_weights, atol=1e-10)
        optimization_metadata.update(
            configured_method="risk_parity",
            method=("risk_parity_capped_heuristic" if cap_changed_solution else "risk_parity"),
            max_weight_cap_bound=cap_changed_solution,
            target_risk_budget=target_budgets.tolist(),
            achieved_risk_budget=achieved_budgets.tolist(),
            maximum_absolute_risk_budget_residual=float(
                np.max(np.abs(achieved_budgets - target_budgets))
            ),
            cap_disclosure=(
                "The unconstrained risk-parity solution was projected onto the capped simplex; "
                "the reported portfolio is a capped heuristic, not an exact bounded "
                "risk-budgeting optimum."
                if cap_changed_solution
                else "The max-weight cap did not alter the risk-parity solution."
            ),
        )
    series = pd.Series(weights, index=returns.columns, name="weight")
    optimization_metadata.update(
        expected_annual_return=float(weights @ mean_returns),
        expected_annual_volatility=float(np.sqrt(weights @ covariance @ weights)),
    )
    return series, optimization_metadata, mean_returns, covariance


def _factor_table(returns: pd.DataFrame, config: LabConfig) -> pd.DataFrame:
    periodic_risk_free = (1.0 + config.portfolio.risk_free_rate) ** (
        1.0 / config.features.periods_per_year
    ) - 1.0
    rows: list[dict[str, Any]] = []
    for asset in returns.columns:
        factor_members = [str(column) for column in returns.columns if column != asset]
        if not factor_members:
            rows.append(
                {
                    "asset": asset,
                    "factor_definition": "unavailable_single_asset_universe",
                    "factor_members": "",
                    "alpha_periodic": np.nan,
                    "beta": np.nan,
                    "r_squared": np.nan,
                    "alpha_t_statistic": np.nan,
                    "observations": len(returns),
                }
            )
            continue
        market = returns[factor_members].mean(axis=1)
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
                "factor_definition": "leave_one_out_equal_weight_universe_proxy",
                "factor_members": ",".join(factor_members),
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
    focus = config.model.target_symbol or str(prices.columns[0])
    if focus not in prices.columns:
        raise ConfigurationError(
            f"model.target_symbol {focus!r} is not present in the validated price columns"
        )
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
                    "target_symbol": focus,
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
            label_end_times=dataset.label_end_times,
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
            target_symbol=focus,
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
    target_symbol: str | None = None,
) -> pd.DataFrame | None:
    """Map one-period predictions to explicit next-period portfolio targets.

    Rows without an out-of-sample prediction are explicit cash targets.  They
    must not be all-missing because the backtester interprets an all-missing row
    as an instruction to hold the preceding position.
    """

    if predictions is None or predictions.empty:
        return None
    prediction_column = str(predictions.columns[0])
    inferred = (
        prediction_column.removesuffix("__prediction")
        if prediction_column.endswith("__prediction")
        else str(returns.columns[0])
    )
    focus = target_symbol or inferred
    if focus not in returns.columns:
        raise ConfigurationError(f"Prediction target {focus!r} is not a return column")
    targets = pd.DataFrame(0.0, index=returns.index, columns=returns.columns)
    prediction_series = predictions.iloc[:, 0]
    common = targets.index.intersection(prediction_series.index)
    for timestamp in common:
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
) -> tuple[
    dict[str, BacktestResult],
    pd.DataFrame,
    pd.DataFrame | None,
    Mapping[str, Any],
]:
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
        _prediction_targets(
            returns,
            predictions,
            task=config.model.task,
            target_symbol=config.model.target_symbol,
        )
        if config.features.forecast_horizon == 1
        else None
    )
    if model_targets is not None and model_targets.notna().all(axis=1).any():
        results["walk_forward_model"] = strategy_engine.run(returns, model_targets)

    decision_times: dict[str, Any] = {}
    target_frames = {
        "buy_and_hold": benchmark,
        "strategic_portfolio": strategic,
        "trend": trend,
        "mean_reversion": reversion,
    }
    for name, targets in target_frames.items():
        complete = targets.notna().all(axis=1)
        if complete.any():
            first = int(np.flatnonzero(complete.to_numpy())[0])
            decision_times[name] = complete.index[first]
    if "walk_forward_model" in results and predictions is not None and not predictions.empty:
        decision_times["walk_forward_model"] = predictions.index[0]

    execution_times: dict[str, Any] = {}
    for name in set(results).difference(decision_times):
        # A strategy whose estimator never becomes available is an all-cash
        # comparator on this sample.  It has no later information-driven
        # inception date to impose on the common window.
        execution_times[name] = returns.index[0]
    for name, decision_time in decision_times.items():
        location = int(returns.index.get_indexer([decision_time])[0])
        execution_position = location + config.backtest.signal_lag
        if location < 0 or execution_position >= len(returns):
            raise ConfigurationError(
                f"Strategy {name!r} has no executable observation after its first decision"
            )
        execution_times[name] = returns.index[execution_position]
    return results, strategic, model_targets, execution_times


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


def _backtest_summary_for_window(
    result: BacktestResult,
    *,
    start: Any,
    end: Any,
    annual_risk_free_rate: float,
) -> dict[str, float]:
    """Compute one strategy summary after rebasing it to a declared window."""

    net = result.net_returns.loc[start:end]
    gross = result.gross_returns.loc[start:end]
    if len(net) < 2:
        raise ConfigurationError("The common backtest comparison window is too short")
    metrics = dict(
        performance_metrics(
            net,
            periods_per_year=result.periods_per_year,
            annual_risk_free_rate=annual_risk_free_rate,
        )
    )
    net_values = net.to_numpy(dtype=float)
    gross_values = gross.to_numpy(dtype=float)
    cost_fractions = 1.0 - (1.0 + net_values) / (1.0 + gross_values)
    equity_before = result.initial_capital * np.concatenate(
        (np.array([1.0]), np.cumprod(1.0 + net_values[:-1]))
    )
    rebased_cost = float(np.sum(equity_before * cost_fractions))
    terminal_wealth = result.initial_capital * float(np.prod(1.0 + net_values))
    metrics.update(
        gross_total_return=float(np.prod(1.0 + gross_values) - 1.0),
        total_turnover=float(result.turnover.loc[start:end].sum()),
        total_cost=rebased_cost,
        total_cost_as_fraction_of_initial_capital=rebased_cost / result.initial_capital,
        sum_periodic_cost_fractions=float(np.sum(cost_fractions)),
        terminal_equity=terminal_wealth,
    )
    return metrics


def _backtest_comparison_window(
    backtests: Mapping[str, BacktestResult],
    *,
    strategy_inceptions: Mapping[str, Any],
    annual_risk_free_rate: float,
) -> tuple[dict[str, dict[str, float]], pd.DataFrame, Mapping[str, Any]]:
    """Align strategy summaries to their latest empirical inception date.

    Inception is the first row on which a complete, sufficiently lagged target
    or out-of-sample forecast is executable.  It is supplied by the strategy
    construction layer, so a valid cash decision is not confused with missing
    model coverage.
    """

    if not backtests:
        raise ConfigurationError("At least one backtest is required for comparison")
    if set(strategy_inceptions) != set(backtests):
        raise ConfigurationError("Strategy inception metadata must cover every backtest")
    starts = dict(strategy_inceptions)
    common_end: Any | None = None
    for result in backtests.values():
        strategy_end = result.net_returns.index[-1]
        common_end = strategy_end if common_end is None else min(common_end, strategy_end)
    common_start = max(starts.values())
    if common_end is None or common_start > common_end:
        raise ConfigurationError("Backtest strategies do not share a comparison window")

    common_returns = pd.DataFrame(
        {
            name: result.net_returns.loc[common_start:common_end]
            for name, result in backtests.items()
        }
    ).dropna(how="any")
    if len(common_returns) < 2:
        raise ConfigurationError("The common backtest comparison window has fewer than two rows")
    actual_start = common_returns.index[0]
    actual_end = common_returns.index[-1]
    summaries = {
        name: _backtest_summary_for_window(
            result,
            start=actual_start,
            end=actual_end,
            annual_risk_free_rate=annual_risk_free_rate,
        )
        for name, result in backtests.items()
    }
    metadata: Mapping[str, Any] = {
        "definition": "latest first executable target or out-of-sample forecast",
        "strategy_inception": {name: str(value) for name, value in starts.items()},
        "common_start": str(actual_start),
        "common_end": str(actual_end),
        "common_observations": len(common_returns),
    }
    return summaries, common_returns, metadata


def _strategy_family_inference(
    config: LabConfig,
    common_returns: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, Mapping[str, Any]]:
    """Estimate dependence-aware intervals and White's strategy-family test."""

    if not config.inference.enabled:
        return pd.DataFrame(), pd.DataFrame(), {"enabled": False}
    benchmark = config.inference.benchmark
    if benchmark not in common_returns.columns:
        raise ConfigurationError(
            f"inference.benchmark {benchmark!r} is not a generated backtest strategy"
        )
    seed_sequence = np.random.SeedSequence([config.project.seed, 0x51464C42])
    interval_rng, reality_rng = (np.random.default_rng(seed) for seed in seed_sequence.spawn(2))
    intervals = performance_bootstrap_intervals(
        common_returns,
        periods_per_year=config.features.periods_per_year,
        annual_risk_free_rate=config.portfolio.risk_free_rate,
        bootstrap_samples=config.inference.bootstrap_samples,
        confidence_level=config.inference.confidence_level,
        expected_block_length=config.inference.expected_block_length,
        rng=interval_rng,
    )

    candidates = [name for name in common_returns.columns if name != benchmark]
    if not candidates:
        return (
            intervals,
            pd.DataFrame(),
            {
                "enabled": True,
                "status": "no candidate strategies were available",
                "benchmark": benchmark,
            },
        )
    reality = white_reality_check(
        common_returns[candidates].to_numpy(),
        common_returns[benchmark].to_numpy(),
        bootstrap_samples=config.inference.bootstrap_samples,
        expected_block_length=config.inference.expected_block_length,
        rng=reality_rng,
    )
    differentials = pd.DataFrame(
        {
            "candidate": candidates,
            "benchmark": benchmark,
            "mean_periodic_return_difference": reality.mean_differentials,
            "annualized_arithmetic_mean_difference": (
                reality.mean_differentials * config.features.periods_per_year
            ),
        }
    )
    summary: Mapping[str, Any] = {
        "enabled": True,
        "test": "White Reality Check",
        "null_hypothesis": "no supplied candidate has positive expected return differential",
        "performance_measure": "candidate net return minus benchmark net return",
        "benchmark": benchmark,
        "candidates": candidates,
        "best_candidate": candidates[reality.best_candidate],
        "observed_statistic": reality.observed_statistic,
        "p_value": reality.p_value,
        "bootstrap_samples": reality.bootstrap_samples,
        "expected_block_length": reality.expected_block_length,
        "observations": reality.n_observations,
        "scope_warning": (
            "The family contains only strategies generated in this run; undisclosed earlier "
            "experiments are not corrected."
        ),
    }
    return intervals, differentials, summary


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
    final_run_directory = Path(manifest.artifact_directory)

    descriptive = _descriptive_table(analytical_returns)
    weights, optimization_metadata, mean_returns, covariance = _portfolio(config, simple_returns)
    factors = _factor_table(simple_returns, config)
    risk_metrics, scenarios, portfolio_returns = _tail_risk_table(
        config, simple_returns, weights, rng
    )
    model_comparison, predictions, selected_predictions = _model_study(config, prices)
    backtests, strategic_targets, model_targets, strategy_inceptions = _run_backtests(
        config,
        prices,
        simple_returns,
        selected_predictions,
    )
    backtest_metrics = {
        name: dict(result.summary(config.portfolio.risk_free_rate))
        for name, result in backtests.items()
    }
    common_backtest_metrics, common_strategy_returns, comparison_window = (
        _backtest_comparison_window(
            backtests,
            strategy_inceptions=strategy_inceptions,
            annual_risk_free_rate=config.portfolio.risk_free_rate,
        )
    )
    performance_inference, strategy_differentials, reality_check = _strategy_family_inference(
        config, common_strategy_returns
    )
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

    output_root.mkdir(parents=True, exist_ok=True)
    run_directory = Path(
        tempfile.mkdtemp(
            prefix=f".{manifest.run_id}.staging-",
            dir=output_root,
        )
    )
    figure_directory = run_directory / "figures"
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
    common_strategy_returns.to_csv(
        run_directory / "strategy_returns_common.csv", index_label="date"
    )
    if not performance_inference.empty:
        performance_inference.to_csv(run_directory / "performance_inference.csv", index=False)
    if not strategy_differentials.empty:
        strategy_differentials.to_csv(
            run_directory / "strategy_return_differentials.csv", index=False
        )

    write_json(run_directory / "configuration.json", config.to_dict())
    write_json(run_directory / "run_manifest.json", manifest)
    write_json(run_directory / "portfolio_diagnostics.json", optimization_metadata)
    write_json(run_directory / "volatility_diagnostics.json", volatility_diagnostics)
    write_json(run_directory / "backtest_metrics.json", backtest_metrics)
    write_json(run_directory / "backtest_common_metrics.json", common_backtest_metrics)
    write_json(run_directory / "comparison_window.json", comparison_window)
    write_json(run_directory / "reality_check.json", reality_check)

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
        "model_target_symbol": config.model.target_symbol or str(prices.columns[0]),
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
        common_backtest_metrics=common_backtest_metrics,
        comparison_window=comparison_window,
        performance_inference=performance_inference,
        reality_check=reality_check,
        scenario_results=scenarios,
        factor_results=factors,
        figures=figures,
        backtest_model=config.model.backtest_model,
        model_backtest_enabled=config.features.forecast_horizon == 1,
    )
    indexed_payload_files = sorted(
        path.relative_to(run_directory).as_posix()
        for path in run_directory.rglob("*")
        if path.is_file()
    )
    checksums = {
        relative: file_sha256(run_directory / relative) for relative in indexed_payload_files
    }
    artifact_files = sorted([*indexed_payload_files, "artifact_index.json"])
    write_json(
        run_directory / "artifact_index.json",
        {
            "run_id": manifest.run_id,
            "hash_algorithm": "sha256",
            "files": artifact_files,
            "checksums": checksums,
        },
    )
    _publish_staged_directory(run_directory, final_run_directory)
    return ResearchRun(
        run_id=manifest.run_id,
        output_directory=final_run_directory,
        prices=prices,
        returns=analytical_returns,
        portfolio_weights=weights,
        descriptive_statistics=descriptive,
        risk_metrics=risk_metrics,
        model_comparison=model_comparison,
        backtests=backtests,
        report_path=final_run_directory / report_path.name,
    )

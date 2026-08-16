"""Typed configuration and validation for reproducible research runs."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from qf_lab.exceptions import ConfigurationError


def _positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigurationError(f"{name} must be a positive integer; received {value!r}")


def _nonnegative_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigurationError(f"{name} must be a nonnegative integer; received {value!r}")


def _finite_number(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ConfigurationError(f"{name} must be a finite number; received {value!r}")
    return float(value)


def _probability(name: str, value: float) -> None:
    numeric = _finite_number(name, value)
    if not 0.0 < numeric < 1.0:
        raise ConfigurationError(f"{name} must lie strictly between 0 and 1")


def _choice(name: str, value: str, allowed: set[str]) -> None:
    if value not in allowed:
        options = ", ".join(sorted(allowed))
        raise ConfigurationError(f"{name} must be one of: {options}; received {value!r}")


@dataclass(frozen=True, slots=True)
class ProjectConfig:
    name: str = "quant-finance-demo"
    seed: int = 20260714
    offline: bool = True
    output_dir: str = "artifacts"

    def __post_init__(self) -> None:
        _nonnegative_int("project.seed", self.seed)
        if not isinstance(self.offline, bool):
            raise ConfigurationError("project.offline must be true or false")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ConfigurationError("project.name must be a non-empty string")
        if not isinstance(self.output_dir, str) or not self.output_dir.strip():
            raise ConfigurationError("project.output_dir must be a non-empty string")


@dataclass(frozen=True, slots=True)
class DataConfig:
    source: Literal["synthetic", "csv", "yahoo"] = "synthetic"
    symbols: tuple[str, ...] = ("ALPHA", "BETA", "GAMMA", "DELTA")
    start: str = "2021-01-04"
    end: str = "2025-12-31"
    csv_path: str | None = None
    price_column: str = "Adj Close"
    auto_adjust: bool = False
    missing_policy: Literal["raise", "drop", "forward_fill"] = "drop"
    synthetic_observations: int = 1260
    synthetic_start_price: float = 100.0

    def __post_init__(self) -> None:
        _choice("data.source", self.source, {"synthetic", "csv", "yahoo"})
        _choice(
            "data.missing_policy",
            self.missing_policy,
            {"raise", "drop", "forward_fill"},
        )
        if not isinstance(self.symbols, tuple) or not self.symbols:
            raise ConfigurationError("data.symbols must contain at least one symbol")
        if any(not isinstance(symbol, str) or not symbol.strip() for symbol in self.symbols):
            raise ConfigurationError("data.symbols must contain non-empty strings")
        if not isinstance(self.auto_adjust, bool):
            raise ConfigurationError("data.auto_adjust must be true or false")
        if self.auto_adjust and self.price_column != "Close":
            raise ConfigurationError(
                "data.price_column must be 'Close' when data.auto_adjust is true"
            )
        if len(set(self.symbols)) != len(self.symbols):
            raise ConfigurationError("data.symbols must be unique")
        _positive_int("data.synthetic_observations", self.synthetic_observations)
        if _finite_number("data.synthetic_start_price", self.synthetic_start_price) <= 0.0:
            raise ConfigurationError("data.synthetic_start_price must be positive")
        if self.source == "csv" and not self.csv_path:
            raise ConfigurationError("data.csv_path is required for source='csv'")


@dataclass(frozen=True, slots=True)
class FeatureConfig:
    return_type: Literal["log", "simple"] = "log"
    lags: tuple[int, ...] = (1, 2, 5, 10, 21)
    volatility_windows: tuple[int, ...] = (21, 63)
    momentum_windows: tuple[int, ...] = (5, 21, 63)
    periods_per_year: int = 252
    forecast_horizon: int = 1

    def __post_init__(self) -> None:
        _choice("features.return_type", self.return_type, {"log", "simple"})
        _positive_int("features.periods_per_year", self.periods_per_year)
        _positive_int("features.forecast_horizon", self.forecast_horizon)
        for name, values in (
            ("lags", self.lags),
            ("volatility_windows", self.volatility_windows),
            ("momentum_windows", self.momentum_windows),
        ):
            if not isinstance(values, tuple) or not values:
                raise ConfigurationError(f"features.{name} must contain positive integers")
            for value in values:
                _positive_int(f"features.{name}", value)


@dataclass(frozen=True, slots=True)
class RiskConfig:
    confidence_levels: tuple[float, ...] = (0.95, 0.99)
    var_methods: tuple[str, ...] = ("historical", "gaussian", "cornish_fisher")
    ewma_decay: float = 0.94
    monte_carlo_paths: int = 25_000
    monte_carlo_horizon: int = 21

    def __post_init__(self) -> None:
        if not isinstance(self.confidence_levels, tuple) or not self.confidence_levels:
            raise ConfigurationError("risk.confidence_levels cannot be empty")
        if not isinstance(self.var_methods, tuple) or not self.var_methods:
            raise ConfigurationError("risk.var_methods cannot be empty")
        for method in self.var_methods:
            _choice(
                "risk.var_methods",
                method,
                {"historical", "gaussian", "cornish_fisher"},
            )
        for confidence in self.confidence_levels:
            _probability("risk.confidence_levels", confidence)
        _probability("risk.ewma_decay", self.ewma_decay)
        _positive_int("risk.monte_carlo_paths", self.monte_carlo_paths)
        _positive_int("risk.monte_carlo_horizon", self.monte_carlo_horizon)


@dataclass(frozen=True, slots=True)
class PortfolioConfig:
    method: Literal[
        "equal_weight", "inverse_volatility", "minimum_variance", "maximum_sharpe", "risk_parity"
    ] = "risk_parity"
    long_only: bool = True
    risk_free_rate: float = 0.02
    max_weight: float = 0.60
    covariance_method: Literal["sample", "ewma", "ledoit_wolf", "oas"] = "ledoit_wolf"
    minimum_history: int = 252

    def __post_init__(self) -> None:
        _choice(
            "portfolio.method",
            self.method,
            {
                "equal_weight",
                "inverse_volatility",
                "minimum_variance",
                "maximum_sharpe",
                "risk_parity",
            },
        )
        _choice(
            "portfolio.covariance_method",
            self.covariance_method,
            {"sample", "ewma", "ledoit_wolf", "oas"},
        )
        if self.method == "risk_parity" and not self.long_only:
            raise ConfigurationError("portfolio.method='risk_parity' requires long_only=true")
        if not isinstance(self.long_only, bool):
            raise ConfigurationError("portfolio.long_only must be true or false")
        risk_free = _finite_number("portfolio.risk_free_rate", self.risk_free_rate)
        if risk_free <= -1.0:
            raise ConfigurationError("portfolio.risk_free_rate must be greater than -1")
        max_weight = _finite_number("portfolio.max_weight", self.max_weight)
        if not 0.0 < max_weight <= 1.0:
            raise ConfigurationError("portfolio.max_weight must lie in (0, 1]")
        _positive_int("portfolio.minimum_history", self.minimum_history)


@dataclass(frozen=True, slots=True)
class ModelConfig:
    task: Literal["regression", "classification"] = "regression"
    target_symbol: str | None = None
    models: tuple[str, ...] = ("naive", "ridge", "random_forest")
    backtest_model: str | None = "ridge"
    minimum_train_size: int = 252
    test_size: int = 21
    step_size: int = 21
    expanding: bool = True
    gap: int = 1
    ridge_alpha: float = 1.0
    random_forest_estimators: int = 200

    def __post_init__(self) -> None:
        _choice("model.task", self.task, {"regression", "classification"})
        if self.target_symbol is not None and (
            not isinstance(self.target_symbol, str) or not self.target_symbol.strip()
        ):
            raise ConfigurationError("model.target_symbol must be null or a non-empty string")
        if not isinstance(self.models, tuple) or not self.models:
            raise ConfigurationError("model.models must contain at least one model")
        for model in self.models:
            _choice(
                "model.models",
                model,
                {"naive", "ridge", "random_forest", "lstm", "transformer"},
            )
        if self.backtest_model is not None and self.backtest_model not in self.models:
            raise ConfigurationError("model.backtest_model must be present in model.models")
        if self.backtest_model in {"lstm", "transformer"}:
            raise ConfigurationError(
                "Optional sequence models are not run by the core pipeline and cannot be "
                "model.backtest_model"
            )
        if not isinstance(self.expanding, bool):
            raise ConfigurationError("model.expanding must be true or false")
        for name, value in (
            ("minimum_train_size", self.minimum_train_size),
            ("test_size", self.test_size),
            ("step_size", self.step_size),
        ):
            _positive_int(f"model.{name}", value)
        _nonnegative_int("model.gap", self.gap)
        if _finite_number("model.ridge_alpha", self.ridge_alpha) < 0.0:
            raise ConfigurationError("model.ridge_alpha cannot be negative")
        _positive_int("model.random_forest_estimators", self.random_forest_estimators)


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    initial_capital: float = 100_000.0
    transaction_cost_bps: float = 5.0
    slippage_bps: float = 1.0
    signal_lag: int = 1
    target_volatility: float | None = 0.15
    max_leverage: float = 1.5
    rebalance_frequency: int = 21

    def __post_init__(self) -> None:
        if _finite_number("backtest.initial_capital", self.initial_capital) <= 0.0:
            raise ConfigurationError("backtest.initial_capital must be positive")
        transaction_cost = _finite_number(
            "backtest.transaction_cost_bps", self.transaction_cost_bps
        )
        slippage = _finite_number("backtest.slippage_bps", self.slippage_bps)
        if transaction_cost < 0.0 or slippage < 0.0:
            raise ConfigurationError("backtest costs cannot be negative")
        _positive_int("backtest.signal_lag", self.signal_lag)
        if _finite_number("backtest.max_leverage", self.max_leverage) <= 0.0:
            raise ConfigurationError("backtest.max_leverage must be positive")
        if (
            self.target_volatility is not None
            and _finite_number("backtest.target_volatility", self.target_volatility) <= 0.0
        ):
            raise ConfigurationError("backtest.target_volatility must be positive")
        _positive_int("backtest.rebalance_frequency", self.rebalance_frequency)


@dataclass(frozen=True, slots=True)
class InferenceConfig:
    """Dependence-aware uncertainty and strategy-family test settings."""

    enabled: bool = True
    bootstrap_samples: int = 1_000
    confidence_level: float = 0.95
    expected_block_length: float = 10.0
    benchmark: str = "buy_and_hold"

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ConfigurationError("inference.enabled must be true or false")
        _positive_int("inference.bootstrap_samples", self.bootstrap_samples)
        if self.bootstrap_samples < 100:
            raise ConfigurationError("inference.bootstrap_samples must be at least 100")
        _probability("inference.confidence_level", self.confidence_level)
        block_length = _finite_number("inference.expected_block_length", self.expected_block_length)
        if block_length < 1.0:
            raise ConfigurationError(
                "inference.expected_block_length must be at least one observation"
            )
        if not isinstance(self.benchmark, str) or not self.benchmark.strip():
            raise ConfigurationError("inference.benchmark must be a non-empty strategy name")


@dataclass(frozen=True, slots=True)
class ReportConfig:
    title: str = "Quantitative Finance Research Report"

    def __post_init__(self) -> None:
        if not isinstance(self.title, str) or not self.title.strip():
            raise ConfigurationError("report.title must be a non-empty string")


@dataclass(frozen=True, slots=True)
class LabConfig:
    project: ProjectConfig = field(default_factory=ProjectConfig)
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    report: ReportConfig = field(default_factory=ReportConfig)

    def __post_init__(self) -> None:
        if (
            self.features.forecast_horizon == 1
            and self.model.backtest_model is not None
            and self.backtest.signal_lag != 1
        ):
            raise ConfigurationError(
                "A one-period model forecast can only be economically backtested with "
                "backtest.signal_lag=1; disable model.backtest_model or align the lag"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable configuration dictionary."""

        return asdict(self)


def _section(mapping: Mapping[str, Any], name: str) -> dict[str, Any]:
    value = mapping.get(name, {})
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ConfigurationError(f"Configuration section {name!r} must be a mapping")
    return dict(value)


def _as_tuple(mapping: dict[str, Any], *keys: str) -> dict[str, Any]:
    for key in keys:
        if key in mapping and isinstance(mapping[key], list):
            mapping[key] = tuple(mapping[key])
    return mapping


def config_from_mapping(raw: Mapping[str, Any]) -> LabConfig:
    """Construct and validate a :class:`LabConfig` from a plain mapping."""

    allowed_sections = {
        "project",
        "data",
        "features",
        "risk",
        "portfolio",
        "model",
        "backtest",
        "inference",
        "report",
    }
    unknown_sections = sorted(set(raw).difference(allowed_sections))
    if unknown_sections:
        raise ConfigurationError(f"Unknown configuration sections: {unknown_sections}")

    try:
        data = _as_tuple(_section(raw, "data"), "symbols")
        features = _as_tuple(
            _section(raw, "features"), "lags", "volatility_windows", "momentum_windows"
        )
        risk = _as_tuple(_section(raw, "risk"), "confidence_levels", "var_methods")
        model = _as_tuple(_section(raw, "model"), "models")
        report = _section(raw, "report")
        return LabConfig(
            project=ProjectConfig(**_section(raw, "project")),
            data=DataConfig(**data),
            features=FeatureConfig(**features),
            risk=RiskConfig(**risk),
            portfolio=PortfolioConfig(**_section(raw, "portfolio")),
            model=ModelConfig(**model),
            backtest=BacktestConfig(**_section(raw, "backtest")),
            inference=InferenceConfig(**_section(raw, "inference")),
            report=ReportConfig(**report),
        )
    except TypeError as exc:
        raise ConfigurationError(f"Unknown or missing configuration field: {exc}") from exc


def load_config(path: str | Path) -> LabConfig:
    """Load YAML configuration from *path* and validate all sections."""

    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigurationError(f"Configuration file does not exist: {config_path}")
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid YAML in {config_path}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ConfigurationError("The root configuration value must be a mapping")
    return config_from_mapping(raw)

"""Project-specific exception hierarchy."""


class QFLabError(Exception):
    """Base class for all expected Quant Finance Lab errors."""


class ConfigurationError(QFLabError):
    """Raised when a research configuration is missing or inconsistent."""


class DataValidationError(QFLabError):
    """Raised when market data violate the package data contract."""


class InsufficientDataError(QFLabError):
    """Raised when an estimator cannot be fitted with the available history."""


class OptimizationError(QFLabError):
    """Raised when a portfolio optimisation problem is infeasible or fails."""


class OptionalDependencyError(QFLabError):
    """Raised when a requested optional feature is not installed."""

"""Statistical and performance analytics for financial return series.

The public functions in this package deliberately distinguish arithmetic returns,
log returns, and losses.  No annualisation convention is inferred silently.
"""

from qf_lab.analytics.covariance import (
    CovarianceEstimate,
    estimate_covariance,
    ewma_covariance,
    nearest_positive_semidefinite,
    sample_covariance,
    shrink_covariance,
)
from qf_lab.analytics.descriptive import descriptive_statistics
from qf_lab.analytics.factors import (
    FactorModelResult,
    capm_expected_return,
    fit_capm,
    fit_factor_model,
)
from qf_lab.analytics.performance import (
    PerformanceSummary,
    annualized_return,
    annualized_volatility,
    calmar_ratio,
    drawdown_series,
    information_ratio,
    maximum_drawdown,
    performance_summary,
    sharpe_ratio,
    sortino_ratio,
    tracking_error,
    wealth_index,
)

__all__ = [
    "CovarianceEstimate",
    "FactorModelResult",
    "PerformanceSummary",
    "annualized_return",
    "annualized_volatility",
    "calmar_ratio",
    "capm_expected_return",
    "descriptive_statistics",
    "drawdown_series",
    "estimate_covariance",
    "ewma_covariance",
    "fit_capm",
    "fit_factor_model",
    "information_ratio",
    "maximum_drawdown",
    "nearest_positive_semidefinite",
    "performance_summary",
    "sample_covariance",
    "sharpe_ratio",
    "shrink_covariance",
    "sortino_ratio",
    "tracking_error",
    "wealth_index",
]

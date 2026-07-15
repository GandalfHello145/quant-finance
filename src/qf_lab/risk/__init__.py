"""Market-risk, volatility, simulation, and model-validation tools."""

from qf_lab.risk.backtests import (
    CoverageTestResult,
    VaRBacktestResult,
    christoffersen_independence_test,
    kupiec_coverage_test,
    var_backtest,
)
from qf_lab.risk.simulation import (
    MonteCarloResult,
    ScenarioResult,
    monte_carlo_portfolio_risk,
    scenario_analysis,
)
from qf_lab.risk.var import (
    RiskEstimate,
    cornish_fisher_var_es,
    gaussian_var_es,
    historical_expected_shortfall,
    historical_var,
    historical_var_es,
    portfolio_gaussian_var_es,
)
from qf_lab.risk.volatility import (
    GARCH11Result,
    ewma_variance_path,
    fit_garch11,
    garch11_filter,
    garch11_forecast,
)

__all__ = [
    "CoverageTestResult",
    "GARCH11Result",
    "MonteCarloResult",
    "RiskEstimate",
    "ScenarioResult",
    "VaRBacktestResult",
    "christoffersen_independence_test",
    "cornish_fisher_var_es",
    "ewma_variance_path",
    "fit_garch11",
    "garch11_filter",
    "garch11_forecast",
    "gaussian_var_es",
    "historical_expected_shortfall",
    "historical_var",
    "historical_var_es",
    "kupiec_coverage_test",
    "monte_carlo_portfolio_risk",
    "portfolio_gaussian_var_es",
    "scenario_analysis",
    "var_backtest",
]

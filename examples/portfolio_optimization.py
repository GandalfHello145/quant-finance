"""Compare constrained portfolio construction methods."""

import numpy as np
import pandas as pd
from qf_lab.analytics import estimate_covariance
from qf_lab.data import generate_synthetic_prices
from qf_lab.features import arithmetic_returns
from qf_lab.optimization import (
    efficient_frontier,
    maximum_sharpe_portfolio,
    minimum_variance_portfolio,
    risk_contributions,
    risk_parity_portfolio,
)

prices = generate_synthetic_prices(
    symbols=("ALPHA", "BETA", "GAMMA", "DELTA"),
    periods=1000,
    seed=31,
)
returns = arithmetic_returns(prices)
mean = returns.mean().to_numpy() * 252
covariance = (
    estimate_covariance(
        returns.to_numpy(),
        method="ledoit_wolf",
    ).matrix
    * 252
)

methods = {
    "minimum_variance": minimum_variance_portfolio(covariance),
    "maximum_sharpe": maximum_sharpe_portfolio(mean, covariance, risk_free_rate=0.02),
    "risk_parity": risk_parity_portfolio(covariance),
}
table = pd.DataFrame(
    {name: result.weights for name, result in methods.items()},
    index=returns.columns,
)
print(table.round(5))
for name, result in methods.items():
    contributions = risk_contributions(result.weights, covariance)
    print(
        f"{name:18s} return={result.expected_return:.4f} "
        f"volatility={result.volatility:.4f} "
        f"risk contributions={np.round(contributions, 5)}"
    )

targets = np.linspace(float(mean.min()), float(mean.max()), 20)
frontier = efficient_frontier(mean, covariance, targets)
print(f"\nEfficient frontier points: {len(frontier.target_returns)}")

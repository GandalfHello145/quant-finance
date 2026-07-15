"""Compare analytical, historical, and simulated portfolio tail risk."""

import numpy as np
from qf_lab.data import generate_synthetic_prices
from qf_lab.features import arithmetic_returns
from qf_lab.risk import (
    cornish_fisher_var_es,
    fit_garch11,
    gaussian_var_es,
    historical_var_es,
    monte_carlo_portfolio_risk,
)

prices = generate_synthetic_prices(periods=1000, seed=11)
returns = arithmetic_returns(prices)
weights = np.full(returns.shape[1], 1.0 / returns.shape[1])
portfolio_returns = returns.to_numpy() @ weights
losses = -portfolio_returns

for confidence in (0.95, 0.99):
    estimates = [
        historical_var_es(losses, confidence=confidence),
        gaussian_var_es(
            float(losses.mean()),
            float(losses.std(ddof=1)),
            confidence=confidence,
        ),
        cornish_fisher_var_es(losses, confidence=confidence),
    ]
    print(f"\nConfidence {confidence:.0%}")
    for estimate in estimates:
        print(
            f"{estimate.method:20s} "
            f"VaR={estimate.value_at_risk:.6f} "
            f"ES={estimate.expected_shortfall:.6f}"
        )

simulation = monte_carlo_portfolio_risk(
    weights,
    returns.mean().to_numpy(),
    returns.cov().to_numpy(),
    simulations=100_000,
    confidence=0.99,
    rng=np.random.default_rng(11),
)
print(f"\nMonte Carlo 99% VaR={simulation.risk.value_at_risk:.6f}")

garch = fit_garch11(portfolio_returns)
print(
    "GARCH(1,1): "
    f"omega={garch.omega:.8g}, alpha={garch.alpha:.5f}, "
    f"beta={garch.beta:.5f}, persistence={garch.alpha + garch.beta:.5f}"
)

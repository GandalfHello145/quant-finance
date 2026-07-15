"""Compute returns, descriptive statistics, and CAPM diagnostics."""

import numpy as np
import pandas as pd
from qf_lab.analytics import descriptive_statistics, fit_capm
from qf_lab.data import generate_synthetic_prices
from qf_lab.features import log_returns

prices = generate_synthetic_prices(
    symbols=("ALPHA", "BETA", "GAMMA", "DELTA"),
    periods=756,
    seed=42,
)
returns = log_returns(prices)
statistics = pd.DataFrame(
    {asset: descriptive_statistics(returns[asset].to_numpy()) for asset in returns.columns}
).T
print("Descriptive statistics")
print(statistics.round(6))

market = returns.mean(axis=1)
capm = fit_capm(
    returns["ALPHA"].to_numpy(),
    market.to_numpy(),
    covariance_type="hac",
    max_lags=5,
)
print("\nCAPM for ALPHA against the equal-weight market")
print(f"alpha={float(np.asarray(capm.alpha).reshape(-1)[0]):.8f}")
print(f"beta={float(np.asarray(capm.betas).reshape(-1)[0]):.6f}")
print(f"R^2={float(np.asarray(capm.r_squared).reshape(-1)[0]):.6f}")

"""Discrete, self-financing hedging on supplied spot and variance paths.

The writer receives an explicit option premium at time zero, finances stock
purchases through cash, accrues cash at a constant risk-free rate, and pays
proportional stock-trading costs at initiation, rebalancing and liquidation.
All hedge decisions depend only on the current state and time to expiry.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .risk import risk_summary

if TYPE_CHECKING:
    from .models import HestonParams


DeltaStrategy = Callable[
    [NDArray[np.float64], NDArray[np.float64], float], ArrayLike
]


@dataclass(frozen=True)
class HedgeResult:
    """Terminal outcomes and total undiscounted trading activity per path.

    ``terminal_wealth`` is cash after stock liquidation, before settling
    the short call. ``turnover`` is sum(S * abs(change_in_shares)), including
    initiation and liquidation. ``transaction_costs`` is the sum of actual
    cash fees, not their terminal financed value; P&L includes financing.
    Optional ``hedge_deltas`` columns correspond to ``hedge_indices``.
    """

    pnl: NDArray[np.float64]
    terminal_wealth: NDArray[np.float64]
    transaction_costs: NDArray[np.float64]
    turnover: NDArray[np.float64]
    initial_premium: NDArray[np.float64]
    hedge_indices: NDArray[np.int64]
    hedge_deltas: NDArray[np.float64] | None
    strategy: str
    hedge_every: int
    cost_rate: float

    def summary(self, confidence: float = 0.95) -> dict[str, float | int | str]:
        result: dict[str, float | int | str] = dict(risk_summary(self.pnl, confidence))
        result.update({
            "strategy": self.strategy,
            "hedge_every": self.hedge_every,
            "cost_rate": self.cost_rate,
            "mean_initial_premium": float(np.mean(self.initial_premium)),
            "mean_transaction_costs": float(np.mean(self.transaction_costs)),
            "mean_turnover": float(np.mean(self.turnover)),
        })
        return result


def _path_vector(value: ArrayLike, n_paths: int, name: str) -> NDArray[np.float64]:
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        array = np.full(n_paths, float(array))
    elif array.shape != (n_paths,):
        raise ValueError(f"{name} must be scalar or have shape (n_paths,)")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array.copy()


def _heston_delta(
    spot: NDArray[np.float64],
    variance: NDArray[np.float64],
    remaining: float,
    strike: float,
    rate: float,
    params: HestonParams,
    relative_bump: float,
) -> NDArray[np.float64]:
    """Central spot difference with current variance held fixed.

    This is the partial derivative C_s, not a variance hedge or a
    minimum-variance hedge. Fourier pricing is deliberately opt-in.
    """
    from .pricing import heston_call

    result = np.empty_like(spot)
    for index, (current_spot, current_variance) in enumerate(zip(spot, variance)):
        local_params = replace(params, v0=float(current_variance))
        bump = relative_bump * float(current_spot)
        high = heston_call(float(current_spot + bump), strike, remaining, rate, local_params)
        low = heston_call(float(current_spot - bump), strike, remaining, rate, local_params)
        result[index] = (high - low) / (2.0 * bump)
    return result


def simulate_hedge(
    spot_paths: ArrayLike,
    variance_paths: ArrayLike,
    *,
    strike: float,
    maturity: float,
    initial_premium: ArrayLike,
    rate: float = 0.0,
    strategy: str | DeltaStrategy = "bs",
    hedge_vol: float | None = None,
    hedge_every: int = 1,
    cost_rate: float = 0.0,
    heston_params: HestonParams | None = None,
    heston_relative_bump: float = 1.0e-3,
    max_heston_evaluations: int = 20_000,
    store_history: bool = False,
) -> HedgeResult:
    """Hedge a short European call on a uniform supplied simulation grid.

    Parameters
    ----------
    spot_paths, variance_paths:
        Arrays of shape ``(n_paths, n_steps + 1)``, including time zero.
        Spot must be strictly positive and variance nonnegative.
    initial_premium:
        Explicit scalar or per-path premium received before the initial
        stock purchase. Its choice is never inferred from the strategy.
    strategy:
        ``'bs'`` uses a fixed ``hedge_vol``. ``'instantaneous_vol'`` inserts
        sqrt(current variance) into a BS delta; it is a heuristic and does
        not calculate a calibrated local-volatility surface. ``'heston'``
        uses central finite differences of the Heston Fourier price.
        A callable receives copies of (current spot, current variance,
        time remaining) and returns current share positions.
    hedge_every:
        Rebalance every this many grid intervals, starting at time zero.
        Any final partial interval is accrued before terminal liquidation.
    cost_rate:
        Cash fee divided by stock notional traded, charged on both buys
        and sells. The option premium itself has no additional fee.
    store_history:
        Retain share positions at hedge dates for diagnostics. No new
        hedge is bought at maturity; the preceding position is liquidated.

    Notes
    -----
    This engine fixes the dividend yield at zero and borrows/lends at the
    same continuously compounded constant rate. Negative cash is allowed.
    It draws no random numbers, enabling paired comparisons on shared
    paths. Heston parameters are held constant except for current v0.
    """
    spots = np.asarray(spot_paths, dtype=float)
    variances = np.asarray(variance_paths, dtype=float)
    if spots.ndim != 2 or spots.shape[0] < 1 or spots.shape[1] < 2:
        raise ValueError("spot_paths must have shape (n_paths, n_steps + 1) with positive sizes")
    if variances.shape != spots.shape:
        raise ValueError("variance_paths must have the same shape as spot_paths")
    if not np.all(np.isfinite(spots)) or np.any(spots <= 0.0):
        raise ValueError("spot_paths must contain finite, strictly positive spots")
    if not np.all(np.isfinite(variances)) or np.any(variances < 0.0):
        raise ValueError("variance_paths must contain finite, nonnegative variances")
    if not np.isfinite(strike) or strike <= 0.0:
        raise ValueError("strike must be finite and strictly positive")
    if not np.isfinite(maturity) or maturity <= 0.0:
        raise ValueError("maturity must be finite and strictly positive")
    if not np.isfinite(rate):
        raise ValueError("rate must be finite")
    if isinstance(hedge_every, (bool, np.bool_)) or not isinstance(hedge_every, (int, np.integer)) or hedge_every < 1:
        raise ValueError("hedge_every must be a positive integer")
    if not np.isfinite(cost_rate) or cost_rate < 0.0:
        raise ValueError("cost_rate must be finite and nonnegative")

    n_paths, grid_points = spots.shape
    n_steps = grid_points - 1
    dt = maturity / n_steps
    hedge_indices = np.arange(0, n_steps, hedge_every, dtype=np.int64)
    premium = _path_vector(initial_premium, n_paths, "initial_premium")
    if np.any(premium < 0.0):
        raise ValueError("initial_premium must be nonnegative for a call")

    if callable(strategy):
        strategy_name = getattr(strategy, "__name__", "custom")
    elif strategy in ("bs", "instantaneous_vol", "heston"):
        strategy_name = strategy
    else:
        raise ValueError("strategy must be 'bs', 'instantaneous_vol', 'heston', or a callable")

    if strategy_name == "bs" and not callable(strategy):
        if hedge_vol is None or not np.isfinite(hedge_vol) or hedge_vol < 0.0:
            raise ValueError("the bs strategy requires a finite nonnegative hedge_vol")
    if strategy_name == "heston" and not callable(strategy):
        if heston_params is None:
            raise ValueError("the heston strategy requires heston_params")
        if not np.isfinite(heston_relative_bump) or not 0.0 < heston_relative_bump < 1.0:
            raise ValueError("heston_relative_bump must be strictly between zero and one")
        if isinstance(max_heston_evaluations, (bool, np.bool_)) or not isinstance(max_heston_evaluations, (int, np.integer)) or max_heston_evaluations < 1:
            raise ValueError("max_heston_evaluations must be a positive integer")
        required = 2 * n_paths * hedge_indices.size
        if required > max_heston_evaluations:
            raise ValueError(
                f"heston delta needs {required} Fourier price evaluations; "
                "use fewer paths/hedge dates or explicitly raise max_heston_evaluations"
            )

    def position(index: int) -> NDArray[np.float64]:
        remaining = (n_steps - index) * dt
        if callable(strategy):
            delta = strategy(spots[:, index].copy(), variances[:, index].copy(), remaining)
        elif strategy == "heston":
            delta = _heston_delta(
                spots[:, index], variances[:, index], remaining, strike,
                rate, heston_params, heston_relative_bump,
            )
        else:
            from .pricing import black_scholes_delta

            volatility = hedge_vol if strategy == "bs" else np.sqrt(variances[:, index])
            delta = black_scholes_delta(spots[:, index], strike, remaining, rate, volatility)
        return _path_vector(delta, n_paths, "strategy delta")

    shares = position(0)
    turnover = np.abs(shares) * spots[:, 0]
    costs = cost_rate * turnover
    cash = premium - shares * spots[:, 0] - costs
    history = np.empty((n_paths, hedge_indices.size)) if store_history else None
    if history is not None:
        history[:, 0] = shares

    previous_index = 0
    for column, index in enumerate(hedge_indices[1:], start=1):
        cash *= np.exp(rate * (index - previous_index) * dt)
        next_shares = position(int(index))
        trade = next_shares - shares
        notional = np.abs(trade) * spots[:, index]
        fee = cost_rate * notional
        cash -= trade * spots[:, index] + fee
        turnover += notional
        costs += fee
        shares = next_shares
        previous_index = int(index)
        if history is not None:
            history[:, column] = shares

    cash *= np.exp(rate * (n_steps - previous_index) * dt)
    terminal_notional = np.abs(shares) * spots[:, -1]
    terminal_fee = cost_rate * terminal_notional
    cash += shares * spots[:, -1] - terminal_fee
    turnover += terminal_notional
    costs += terminal_fee
    payoff = np.maximum(spots[:, -1] - strike, 0.0)
    pnl = cash - payoff
    if not np.all(np.isfinite(pnl)):
        raise ValueError("hedge accounting overflowed; check rate, maturity, and path magnitudes")

    return HedgeResult(
        pnl=pnl,
        terminal_wealth=cash,
        transaction_costs=costs,
        turnover=turnover,
        initial_premium=premium,
        hedge_indices=hedge_indices,
        hedge_deltas=history,
        strategy=strategy_name,
        hedge_every=int(hedge_every),
        cost_rate=float(cost_rate),
    )

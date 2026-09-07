"""Bounded, reproducible price calibration with explicit identifiability checks.

No market data are embedded here. ``synthetic_quotes`` labels the computational
experiment through its API and makes zero claim about live predictive accuracy.
Weights are objective weights: residual_i=sqrt(weight_i)*(model_i-price_i).
"""

from dataclasses import dataclass, asdict
import math

import numpy as np
from scipy.optimize import least_squares

from .models import HestonParams
from .pricing import PricingNumericalError, heston_call


PARAMETER_NAMES = ("kappa", "theta", "xi", "rho", "v0")
DEFAULT_BOUNDS = ((0.05, 0.001, 0.0, -0.999, 0.001),
                  (15.0, 1.0, 5.0, 0.999, 1.0))


@dataclass(frozen=True)
class CallQuote:
    """One European call quote. Prices are currency units; time is in years."""

    spot: float
    strike: float
    maturity: float
    rate: float
    price: float
    dividend: float = 0.0
    weight: float = 1.0

    def __post_init__(self):
        if not all(math.isfinite(x) for x in asdict(self).values()):
            raise ValueError("quote fields must be finite")
        if min(self.spot, self.strike, self.maturity, self.weight) <= 0:
            raise ValueError("spot, strike, maturity, and weight must be positive")
        a = self.spot*math.exp(-self.dividend*self.maturity)
        b = self.strike*math.exp(-self.rate*self.maturity)
        lower, upper = max(a-b, 0.0), a
        tolerance = 1e-10*max(1.0, upper)
        if self.price < lower-tolerance or self.price > upper+tolerance:
            raise ValueError("call quote violates the European no-arbitrage bounds")


@dataclass(frozen=True)
class CalibrationResult:
    params: HestonParams
    success: bool
    message: str
    cost: float
    rmse: float
    weighted_rmse: float
    max_abs_error: float
    nfev: int
    total_nfev: int
    fitted_prices: np.ndarray
    residuals: np.ndarray
    jacobian_singular_values: np.ndarray
    condition_number: float
    numerical_rank: int
    active_bounds: np.ndarray
    start_costs: tuple
    holdout_rmse: float | None
    holdout_max_abs_error: float | None
    holdout_fitted_prices: np.ndarray
    training_count: int
    holdout_count: int
    numerical_failure_count: int
    failed_starts: int

    def to_dict(self):
        """JSON-ready diagnostics; infinity is represented as null."""
        data = asdict(self)
        for key, value in data.items():
            if isinstance(value, np.ndarray):
                data[key] = value.tolist()
            elif isinstance(value, tuple):
                data[key] = list(value)
            elif isinstance(value, float) and not math.isfinite(value):
                data[key] = None
        return data


def _parameters_to_array(params):
    return np.array([getattr(params, name) for name in PARAMETER_NAMES], dtype=float)


def _quotes_and_groups(quotes, label):
    quotes = tuple(quotes)
    if any(not isinstance(q, CallQuote) for q in quotes):
        raise TypeError(f"{label} must contain CallQuote instances")
    groups = {}
    for i, quote in enumerate(quotes):
        key = (quote.spot, quote.maturity, quote.rate, quote.dividend)
        groups.setdefault(key, []).append(i)
    return quotes, groups


def _price_quotes(params, quotes, groups, quadrature_order):
    prices = np.empty(len(quotes), dtype=float)
    for (spot, maturity, rate, dividend), indices in groups.items():
        strikes = np.array([quotes[i].strike for i in indices])
        prices[indices] = heston_call(spot, strikes, maturity, rate, params,
                                     dividend, quadrature_order=quadrature_order)
    return prices


def calibrate_heston(quotes, initial=None, n_starts=3, seed=2026, bounds=None,
                      max_nfev=300, quadrature_order=256, holdout_quotes=None):
    """Fit five Heston parameters using bounded multi-start least squares.

    At least five training quotes are required, but count alone does not ensure
    identification. Singular values refer to the raw-coordinate, weighted price
    Jacobian, so their condition number is parameter-unit dependent. Finite-difference
    noise can falsely suggest full rank near xi=0; rank five is not an identification
    certificate. No Feller
    constraint is imposed. The training objective never includes holdout quotes.

    The first start is ``initial`` (or a moderate default). Other starts are seeded
    perturbations on natural parameter scales. Reported success is SciPy's local
    stopping status, not a global optimality or parameter-identification certificate.
    Numerically unresolved trial prices receive a penalty larger than every valid
    bounded call-price residual. Failed starts are discarded, and the selected result
    must reprice successfully. If every start fails, PricingNumericalError is raised.
    """
    quotes, groups = _quotes_and_groups(quotes, "quotes")
    if len(quotes) < 5:
        raise ValueError("at least five training quotes are needed to fit five parameters")
    if not isinstance(n_starts, (int, np.integer)) or n_starts < 1:
        raise ValueError("n_starts must be a positive integer")
    if not isinstance(max_nfev, (int, np.integer)) or max_nfev < 1:
        raise ValueError("max_nfev must be a positive integer")
    if not isinstance(quadrature_order, (int, np.integer)) or quadrature_order < 16:
        raise ValueError("quadrature_order must be at least 16")
    holdout, holdout_groups = _quotes_and_groups(
        () if holdout_quotes is None else holdout_quotes, "holdout_quotes")
    lower, upper = (np.asarray(x, dtype=float) for x in
                    (DEFAULT_BOUNDS if bounds is None else bounds))
    if (lower.shape != (5,) or upper.shape != (5,) or
            not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)) or
            np.any(lower >= upper)):
        raise ValueError("bounds must be two finite ordered vectors of length five")
    if (lower[0] <= 0 or lower[1] <= 0 or lower[2] < 0 or lower[4] < 0 or
            lower[3] < -1 or upper[3] > 1):
        raise ValueError("bounds must lie in the admissible Heston parameter domain")
    initial = HestonParams(1.5, 0.05, 0.4, -0.5, 0.05) if initial is None else initial
    if not isinstance(initial, HestonParams):
        raise TypeError("initial must be HestonParams")
    x0 = _parameters_to_array(initial)
    if np.any(x0 < lower) or np.any(x0 > upper):
        raise ValueError("initial parameters must lie inside the supplied bounds")
    observed = np.array([q.price for q in quotes])
    root_weights = np.sqrt([q.weight for q in quotes])
    penalty = 10*max(1.0, max(q.spot*math.exp(-q.dividend*q.maturity) for q in quotes))
    numerical_failure_count = 0

    def residuals(x):
        nonlocal numerical_failure_count
        p = HestonParams(*map(float, x))
        try:
            model = _price_quotes(p, quotes, groups, quadrature_order)
        except PricingNumericalError:
            numerical_failure_count += 1
            return root_weights*np.full(len(quotes), penalty)
        return root_weights*(model-observed)

    rng = np.random.default_rng(seed)
    starts = [x0]
    for _ in range(n_starts-1):
        candidate = x0.copy()
        for j in (0, 1, 2, 4):
            candidate[j] = max(x0[j], 0.05 if j == 2 else 0.01)*math.exp(rng.normal(0, 0.65))
        candidate[3] = x0[3]+rng.normal(0, 0.3)
        starts.append(np.clip(candidate, lower+1e-9*(upper-lower), upper-1e-9*(upper-lower)))
    solutions = []
    attempted_costs = []
    total_nfev = 0
    failed_starts = 0
    for start in starts:
        solution = least_squares(
            residuals, start, bounds=(lower, upper), method="trf", jac="3-point",
            x_scale="jac", ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=max_nfev)
        total_nfev += int(solution.nfev)
        attempted_costs.append(float(solution.cost))
        try:
            _price_quotes(HestonParams(*map(float, solution.x)), quotes, groups, quadrature_order)
        except PricingNumericalError:
            numerical_failure_count += 1
            failed_starts += 1
            continue
        solutions.append(solution)
    if not solutions:
        raise PricingNumericalError(
            "all calibration starts ended at numerically unresolved Fourier prices; "
            "increase quadrature_order, narrow parameter bounds, or change initial parameters")
    best = min(solutions, key=lambda result: result.cost)
    params = HestonParams(*map(float, best.x))
    fitted = _price_quotes(params, quotes, groups, quadrature_order)
    errors = fitted-observed
    singular = np.linalg.svd(best.jac, compute_uv=False)
    rank_tolerance = max(best.jac.shape)*np.finfo(float).eps*singular[0]
    rank = int(np.sum(singular > rank_tolerance))
    condition = float(singular[0]/singular[-1]) if rank == 5 else math.inf
    holdout_prices = _price_quotes(params, holdout, holdout_groups, quadrature_order)
    holdout_errors = holdout_prices-np.array([q.price for q in holdout])
    # Arrays in a frozen dataclass also need their own write-protection.
    active = best.active_mask.copy()
    for array in (fitted, errors, singular, active, holdout_prices):
        array.setflags(write=False)
    return CalibrationResult(
        params=params, success=bool(best.success), message=str(best.message),
        cost=float(best.cost), rmse=float(np.sqrt(np.mean(errors**2))),
        weighted_rmse=float(np.sqrt(np.mean((root_weights*errors)**2))),
        max_abs_error=float(np.max(np.abs(errors))), nfev=int(best.nfev),
        total_nfev=total_nfev,
        fitted_prices=fitted, residuals=errors, jacobian_singular_values=singular,
        condition_number=condition, numerical_rank=rank, active_bounds=active,
        start_costs=tuple(attempted_costs),
        holdout_rmse=float(np.sqrt(np.mean(holdout_errors**2))) if holdout else None,
        holdout_max_abs_error=float(np.max(np.abs(holdout_errors))) if holdout else None,
        holdout_fitted_prices=holdout_prices, training_count=len(quotes),
        holdout_count=len(holdout), numerical_failure_count=numerical_failure_count,
        failed_starts=failed_starts)


def synthetic_quotes(params, spot=100.0, strikes=(80, 90, 100, 110, 120),
                      maturities=(0.25, 0.5, 1.0, 2.0), rate=0.02,
                      dividend=0.0, quadrature_order=512):
    """Generate noise-free model calls, ordered by maturity then strike.

    Generation defaults to twice the fitting quadrature order to help reveal
    discretization error. This is synthetic validation, not empirical calibration.
    """
    strikes, maturities = tuple(strikes), tuple(maturities)
    if not strikes or not maturities:
        raise ValueError("strikes and maturities must be nonempty")
    quotes = []
    for maturity in maturities:
        prices = heston_call(spot, np.array(strikes), maturity, rate, params,
                             dividend, quadrature_order=quadrature_order)
        quotes.extend(CallQuote(float(spot), float(k), float(maturity), float(rate),
                                float(price), float(dividend))
                      for k, price in zip(strikes, prices))
    return quotes

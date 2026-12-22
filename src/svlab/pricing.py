"""European option benchmarks and branch-stable Heston Fourier inversion.

References: Heston (1993), doi:10.1093/rfs/6.2.327; Lewis (2001),
https://papers.ssrn.com/sol3/papers.cfm?abstract_id=282110; Albrecher et al.
(2007), *The Little Heston Trap*, Wilmott, January, 83–92.

The characteristic function describes log(S_T/S_0), including (r-q)T.
The inversion contour has imaginary part -1/2, inside the moment strip.
"""

from functools import lru_cache
import math
import warnings

import numpy as np
from scipy.integrate import IntegrationWarning, quad
from scipy.optimize import brentq
from scipy.special import ndtr, roots_legendre

from .models import HestonParams


class PricingNumericalError(ArithmeticError):
    """A valid model lies outside the successfully resolved numerical domain."""


def _validate_numerical_xi(params):
    if 0 < params.xi < math.sqrt(np.finfo(float).tiny):
        raise PricingNumericalError(
            "xi**2 is below the normal floating-point range; use xi=0 for the "
            "deterministic-variance limit, or a higher-precision implementation")


def _checked_call_prices(prices, spot, strike, maturity, rate, dividend, method):
    """Reject material numerical bound violations; clip only rounding-scale ones."""
    prices = np.asarray(prices, dtype=float)
    upper = spot*np.exp(-dividend*maturity)
    lower = np.maximum(upper-np.asarray(strike)*np.exp(-rate*maturity), 0.0)
    tolerance = 1e-10*max(1.0, float(upper))
    if (not np.all(np.isfinite(prices)) or not np.all(np.isfinite(lower))
            or not math.isfinite(upper)):
        raise PricingNumericalError(f"{method} produced nonfinite prices or discounted bounds")
    if np.any(prices < lower-tolerance) or np.any(prices > upper+tolerance):
        raise PricingNumericalError(
            f"{method} violates European call no-arbitrage bounds; increase "
            "quadrature_order, compare integration limits, or use heston_call_adaptive. "
            "Extreme correlations and short-maturity wings require convergence checks")
    return _scalar_or_array(np.clip(prices, lower, upper))


def _scalar_or_array(value):
    a = np.asarray(value)
    return a.item() if a.ndim == 0 else a


def _complex_log1p(z):
    """Complex log(1+z) without loss of tiny real parts in NumPy log1p."""
    z = np.asarray(z, dtype=complex)
    small = abs(z) < 1e-4
    # Six Taylor terms have absolute error below 2e-29 on this disk.
    # Mask large g near the edge of the strip before evaluating the polynomial.
    x = np.where(small, z, 0j)
    series = x*(1+x*(-0.5+x*(1/3+x*(-0.25+x*(0.2-x/6)))))
    return np.where(small, series, np.log1p(z))


def _bs_inputs(spot, strike, maturity, rate, vol, dividend):
    values = np.broadcast_arrays(*[np.asarray(x, dtype=float) for x in
                                  (spot, strike, maturity, rate, vol, dividend)])
    if not all(np.all(np.isfinite(x)) for x in values):
        raise ValueError("option inputs must be finite")
    s, k, t, r, sigma, q = values
    if np.any(s <= 0) or np.any(k <= 0):
        raise ValueError("spot and strike must be strictly positive")
    if np.any(t < 0) or np.any(sigma < 0):
        raise ValueError("maturity and volatility must be nonnegative")
    return s, k, t, r, sigma, q


def _bs_terms(spot, strike, maturity, rate, vol, dividend):
    s, k, t, r, sigma, q = _bs_inputs(spot, strike, maturity, rate, vol, dividend)
    a, b = s * np.exp(-q*t), k * np.exp(-r*t)
    width = sigma*np.sqrt(t)
    safe_width = np.where(width > 0, width, 1.0)
    d1 = (np.log(s/k) + (r-q)*t)/safe_width + 0.5*width
    return s, k, t, r, sigma, q, a, b, width, d1, d1-width


def black_scholes_call(spot, strike, maturity, rate, vol, dividend=0.0):
    """Call price; all inputs broadcast. At zero variance use discounted payoff."""
    *_, a, b, width, d1, d2 = _bs_terms(spot, strike, maturity, rate, vol, dividend)
    # Evaluate the out-of-the-money side, then use parity for the ITM side.
    otm_call = a*ndtr(d1) - b*ndtr(d2)
    otm_put = b*ndtr(-d2) - a*ndtr(-d1)
    result = np.where(a <= b, otm_call, otm_put+a-b)
    return _scalar_or_array(np.where(width > 0, result, np.maximum(a-b, 0.0)))


def black_scholes_put(spot, strike, maturity, rate, vol, dividend=0.0):
    """Put price using the same broadcast and zero-variance conventions."""
    *_, a, b, width, d1, d2 = _bs_terms(spot, strike, maturity, rate, vol, dividend)
    otm_call = a*ndtr(d1) - b*ndtr(d2)
    otm_put = b*ndtr(-d2) - a*ndtr(-d1)
    result = np.where(a >= b, otm_put, otm_call+b-a)
    return _scalar_or_array(np.where(width > 0, result, np.maximum(b-a, 0.0)))


def black_scholes_delta(spot, strike, maturity, rate, vol, dividend=0.0):
    """Call spot delta. At a zero-variance payoff kink use midpoint convention.

    That midpoint is a convention, not a claim of differentiability at the kink.
    """
    s, k, t, r, sigma, q, a, b, width, d1, _ = _bs_terms(
        spot, strike, maturity, rate, vol, dividend)
    limiting = np.where(a > b, 1.0, np.where(a < b, 0.0, 0.5))
    return _scalar_or_array(np.exp(-q*t)*np.where(width > 0, ndtr(d1), limiting))


def black_scholes_vega(spot, strike, maturity, rate, vol, dividend=0.0):
    """Derivative with respect to volatility 1.0, not one percentage point.

    At sigma=0 the right derivative is positive only at forward-at-the-money.
    """
    s, k, t, r, sigma, q, a, b, width, d1, _ = _bs_terms(
        spot, strike, maturity, rate, vol, dividend)
    density = np.exp(-0.5*d1*d1)/math.sqrt(2*math.pi)
    limiting = np.where(a == b, 1/math.sqrt(2*math.pi), 0.0)
    return _scalar_or_array(a*np.sqrt(t)*np.where(width > 0, density, limiting))


def implied_volatility(price, spot, strike, maturity, rate, dividend=0.0,
                       option="call", price_tolerance=1e-11):
    """Scalar Black–Scholes implied volatility via a bracketed root.

    Returns 0 at the zero-volatility price and infinity at the infinite-volatility
    upper bound. Expiry has no identifiable implied volatility and is rejected.
    Quotes beyond no-arbitrage bounds, beyond numerical tolerance, are rejected.
    """
    _bs_inputs(spot, strike, maturity, rate, 0.0, dividend)
    if not np.isscalar(price) or not math.isfinite(price):
        raise ValueError("price must be a finite scalar")
    if maturity <= 0:
        raise ValueError("implied volatility is not identifiable at expiry")
    if option not in ("call", "put"):
        raise ValueError("option must be 'call' or 'put'")
    if not math.isfinite(price_tolerance) or price_tolerance <= 0:
        raise ValueError("price_tolerance must be finite and positive")
    a, b = spot*math.exp(-dividend*maturity), strike*math.exp(-rate*maturity)
    lower = max(a-b, 0.0) if option == "call" else max(b-a, 0.0)
    upper = a if option == "call" else b
    tolerance = price_tolerance*max(1.0, upper)
    if price < lower-tolerance or price > upper+tolerance:
        raise ValueError(f"price lies outside no-arbitrage bounds [{lower}, {upper}]")
    if price <= lower+tolerance:
        return 0.0
    if price >= upper-tolerance:
        return math.inf
    pricer = black_scholes_call if option == "call" else black_scholes_put
    objective = lambda sigma: pricer(spot, strike, maturity, rate, sigma, dividend)-price
    high = 0.5
    while objective(high) < 0:
        high *= 2
        if high > 1e8:
            raise ArithmeticError("could not bracket implied volatility")
    return float(brentq(objective, 0.0, high, xtol=1e-13, rtol=1e-13))


def heston_characteristic(u, maturity, rate, params, dividend=0.0):
    """E[exp(i*u*log(S_T/S_0))], for real u or -1 <= Im(u) <= 0.

    Uses the decaying exponential / little-trap representation. Rationalizing
    a-d or a+d avoids cancellation for small xi or near -i. ``log1p`` preserves
    the deterministic-variance limit. Both normalization values are exact.
    """
    if not isinstance(params, HestonParams):
        raise TypeError("params must be HestonParams")
    if not all(math.isfinite(x) for x in (maturity, rate, dividend)) or maturity < 0:
        raise ValueError("maturity must be nonnegative and rates finite")
    z = np.asarray(u, dtype=complex)
    if not np.all(np.isfinite(z)):
        raise ValueError("u must be finite")
    if np.any(z.imag < -1) or np.any(z.imag > 0):
        raise ValueError("this implementation supports -1 <= Im(u) <= 0")
    if maturity == 0:
        return _scalar_or_array(np.ones_like(z))
    _validate_numerical_xi(params)
    iu = 1j*z
    drift = iu*(rate-dividend)*maturity
    if params.xi == 0:
        integrated = params.integrated_variance(maturity)
        return _scalar_or_array(np.exp(drift-0.5*(z*z+iu)*integrated))
    # Mask the removable singularities before evaluating the general formula.
    special = (z == 0) | (z == -1j)
    w = np.where(special, 0.5+0j, z)
    iw = 1j*w
    a = params.kappa - params.rho*params.xi*iw
    # (a-d)(a+d) = -f. With Re(d) >= 0, form the sum directly for
    # Re(a) >= 0, but form the difference directly for Re(a) < 0.
    # In the latter case a+d can vanish near -i even for ordinary xi.
    negative = a.real < 0
    f = params.xi**2 * np.where(negative, w*(w+1j), w*w+iw)
    d = np.sqrt(a*a + f)
    d = np.where(d.real < 0, -d, d)
    direct = np.where(negative, a-d, a+d)
    rationalized = -f/direct
    difference = np.where(negative, direct, rationalized)
    g = difference/np.where(negative, rationalized, direct)
    decay = np.exp(-d*maturity)
    log_ratio = _complex_log1p(-g*decay) - _complex_log1p(-g)
    c = params.kappa*params.theta * (
        difference/params.xi**2*maturity - 2*(log_ratio/params.xi**2))
    coefficient = difference/params.xi**2 * (-np.expm1(-d*maturity))/(1-g*decay)
    answer = np.exp(drift+c+coefficient*params.v0)
    answer = np.where(z == 0, 1.0+0j, answer)
    answer = np.where(z == -1j, np.exp((rate-dividend)*maturity)+0j, answer)
    if not np.all(np.isfinite(answer)):
        raise PricingNumericalError(
            "Heston characteristic function is nonfinite at the requested arguments; "
            "use a less extreme parameter regime or a higher-precision implementation")
    return _scalar_or_array(answer)


@lru_cache(maxsize=16)
def _quadrature_nodes(order):
    nodes, weights = roots_legendre(order)
    return (nodes+1)/2, weights/2


def heston_call(spot, strike, maturity, rate, params, dividend=0.0,
                quadrature_order=256, integration_limit=None):
    """Lewis Fourier call price, with a Black–Scholes control variate.

    ``strike`` may be an array; other market inputs are scalar. Default quadrature
    maps [0,1] to the entire positive real line by u=scale*x/(1-x), where
    scale=1/sqrt(expected integrated variance). Increasing
    ``quadrature_order`` checks discretization. A finite ``integration_limit``
    instead uses Gauss–Legendre on [0, limit], allowing independent tail checks.
    The control volatility matches expected integrated variance, not option IV.

    This is a numerical reference, not an error-certified exact price. For difficult
    extreme-strike/boundary cases use ``heston_call_adaptive`` and convergence checks.
    Material no-arbitrage violations raise PricingNumericalError; rounding-scale
    violations are clipped. Passing bounds alone does not certify numerical accuracy.
    """
    _bs_inputs(spot, strike, maturity, rate, 0.0, dividend)
    if not all(np.isscalar(x) for x in (spot, maturity, rate, dividend)):
        raise ValueError("only strike may be an array for Heston inversion")
    if not isinstance(params, HestonParams):
        raise TypeError("params must be HestonParams")
    if not isinstance(quadrature_order, (int, np.integer)) or quadrature_order < 16:
        raise ValueError("quadrature_order must be an integer at least 16")
    if integration_limit is not None and (
            not math.isfinite(integration_limit) or integration_limit <= 0):
        raise ValueError("integration_limit must be finite and positive")
    strikes = np.asarray(strike, dtype=float)
    if maturity == 0:
        return _scalar_or_array(np.maximum(spot-strikes, 0.0))
    _validate_numerical_xi(params)
    integrated = max(params.integrated_variance(maturity), 0.0)
    effective_vol = math.sqrt(integrated/maturity)
    baseline = black_scholes_call(spot, strikes, maturity, rate, effective_vol, dividend)
    if params.xi == 0:
        return _checked_call_prices(baseline, spot, strikes, maturity, rate, dividend,
                                    "deterministic-variance pricing")
    x, weights = _quadrature_nodes(quadrature_order)
    if integration_limit is None:
        scale = 1/math.sqrt(max(integrated, 1e-12))
        u = scale*x/(1-x)
        weights = scale*weights/(1-x)**2
    else:
        u = integration_limit*x
        weights = integration_limit*weights
    shifted = u-0.5j
    phi = heston_characteristic(shifted, maturity, rate, params, dividend)
    gaussian = np.exp(1j*shifted*(rate-dividend)*maturity
                      - 0.5*(shifted*shifted+1j*shifted)*integrated)
    oscillation = np.exp(1j*np.log(spot/strikes)[..., None]*u)
    integral = np.sum(np.real(oscillation*(gaussian-phi)) * weights/(u*u+0.25), axis=-1)
    answer = baseline + np.sqrt(spot*strikes)*math.exp(-rate*maturity)/math.pi*integral
    return _checked_call_prices(answer, spot, strikes, maturity, rate, dividend,
                                "fixed-grid Heston Fourier inversion")


def heston_call_adaptive(spot, strike, maturity, rate, params, dividend=0.0,
                         absolute_tolerance=1e-9, integration_limit=np.inf):
    """Independent scalar adaptive quadrature for verification of Fourier grids.

    Returns (price, quadrature_error_estimate). The latter excludes model and
    floating-point error and, with a finite limit, excludes tail truncation error.
    Integration warnings, unresolved error estimates, nonfinite prices, and material
    arbitrage-bound violations raise PricingNumericalError. Admissible Heston
    parameters do not imply that every extreme numerical case is supported.
    """
    _bs_inputs(spot, strike, maturity, rate, 0.0, dividend)
    if absolute_tolerance <= 0 or not math.isfinite(absolute_tolerance):
        raise ValueError("absolute_tolerance must be finite and positive")
    if integration_limit <= 0 or math.isnan(integration_limit):
        raise ValueError("integration_limit must be positive")
    if maturity == 0:
        return max(spot-strike, 0.0), 0.0
    _validate_numerical_xi(params)
    integrated = max(params.integrated_variance(maturity), 0.0)
    baseline = black_scholes_call(spot, strike, maturity, rate,
                                 math.sqrt(integrated/maturity), dividend)
    if params.xi == 0:
        price = _checked_call_prices(baseline, spot, strike, maturity, rate, dividend,
                                     "deterministic-variance pricing")
        return float(price), 0.0
    factor = math.sqrt(spot*strike)*math.exp(-rate*maturity)/math.pi

    log_moneyness = math.log(spot/strike)

    def transformed_difference(u):
        z = u-0.5j
        gaussian = np.exp(1j*z*(rate-dividend)*maturity
                          - 0.5*(z*z+1j*z)*integrated)
        phi = heston_characteristic(z, maturity, rate, params, dividend)
        return (gaussian-phi)/(u*u+0.25)

    with warnings.catch_warnings(record=True) as integration_warnings:
        warnings.simplefilter("always", IntegrationWarning)
        if abs(log_moneyness) < 1e-12:
            integral, error = quad(lambda u: float(np.real(transformed_difference(u))),
                                   0.0, integration_limit, epsabs=absolute_tolerance/factor,
                                   epsrel=absolute_tolerance/max(1.0, abs(baseline)), limit=500)
        else:
            # QUADPACK's oscillatory rule resolves far-wing cancellation without
            # spending its entire subdivision budget resolving every sine period.
            real, real_error = quad(lambda u: float(np.real(transformed_difference(u))),
                                    0.0, integration_limit, weight="cos", wvar=log_moneyness,
                                    epsabs=absolute_tolerance/(2*factor), limit=500, limlst=200)
            imaginary, imaginary_error = quad(lambda u: float(np.imag(transformed_difference(u))),
                                              0.0, integration_limit, weight="sin", wvar=log_moneyness,
                                              epsabs=absolute_tolerance/(2*factor), limit=500, limlst=200)
            integral, error = real-imaginary, real_error+imaginary_error
    failed = [str(item.message) for item in integration_warnings
              if issubclass(item.category, IntegrationWarning)]
    if failed:
        raise PricingNumericalError("adaptive Heston quadrature did not converge: "+failed[0])
    price_error = float(factor*error)
    if not math.isfinite(price_error) or price_error > 10*absolute_tolerance:
        raise PricingNumericalError(
            f"adaptive quadrature error estimate {price_error} exceeds the requested "
            "numerical tolerance; refine the integration strategy or parameter domain")
    price = _checked_call_prices(baseline+factor*integral, spot, strike, maturity,
                                 rate, dividend, "adaptive Heston Fourier inversion")
    return float(price), price_error


def heston_put(spot, strike, maturity, rate, params, dividend=0.0, **kwargs):
    """European put by exact put–call parity."""
    call = heston_call(spot, strike, maturity, rate, params, dividend, **kwargs)
    result = call-spot*np.exp(-dividend*maturity)+np.asarray(strike)*np.exp(-rate*maturity)
    return _scalar_or_array(result)

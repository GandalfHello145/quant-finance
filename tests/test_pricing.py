"""Deterministic numerical checks with independent ODE/quadrature references."""

import math
import unittest

import numpy as np
from scipy.integrate import solve_ivp

from svlab.models import HestonParams
from svlab.pricing import (
    black_scholes_call, black_scholes_put, black_scholes_delta,
    black_scholes_vega, implied_volatility, heston_characteristic,
    heston_call, heston_put, heston_call_adaptive,
    PricingNumericalError,
)


class BlackScholesTests(unittest.TestCase):
    def test_known_benchmark_and_parity(self):
        call = black_scholes_call(100, 100, 1, 0.05, 0.2)
        put = black_scholes_put(100, 100, 1, 0.05, 0.2)
        self.assertAlmostEqual(call, 10.450583572185565, places=12)
        self.assertAlmostEqual(put, 5.573526022256971, places=12)
        self.assertAlmostEqual(call-put, 100-100*math.exp(-0.05), places=12)

    def test_dividend_parity_vectorization_and_homogeneity(self):
        strikes = np.array([70., 100., 130.])
        call = black_scholes_call(100, strikes, 2, -0.01, 0.3, 0.025)
        put = black_scholes_put(100, strikes, 2, -0.01, 0.3, 0.025)
        np.testing.assert_allclose(call-put, 100*np.exp(-0.05)-strikes*np.exp(0.02), atol=1e-12)
        np.testing.assert_allclose(
            black_scholes_call(700, 7*strikes, 2, -0.01, 0.3, 0.025), 7*call, atol=1e-12)

    def test_greeks_agree_with_symmetric_differences(self):
        s, k, t, r, vol, q = 104., 101., 1.3, 0.02, 0.27, 0.01
        step = 1e-3
        delta_fd = (black_scholes_call(s+step, k, t, r, vol, q)
                    - black_scholes_call(s-step, k, t, r, vol, q))/(2*step)
        vol_step = 1e-5
        vega_fd = (black_scholes_call(s, k, t, r, vol+vol_step, q)
                   - black_scholes_call(s, k, t, r, vol-vol_step, q))/(2*vol_step)
        self.assertAlmostEqual(black_scholes_delta(s, k, t, r, vol, q), delta_fd, places=9)
        self.assertAlmostEqual(black_scholes_vega(s, k, t, r, vol, q), vega_fd, places=7)

    def test_expiry_and_deterministic_limits(self):
        np.testing.assert_equal(black_scholes_call([90, 100, 110], 100, 0, 0.02, 0.3), [0, 0, 10])
        np.testing.assert_equal(black_scholes_delta([90, 100, 110], 100, 0, 0.02, 0.3), [0, 0.5, 1])
        self.assertAlmostEqual(black_scholes_call(100, 100, 1, 0.02, 0), 100-100*math.exp(-0.02))
        self.assertAlmostEqual(black_scholes_vega(100, 100, 1, 0, 0), 100/math.sqrt(2*math.pi))

    def test_implied_volatility_roundtrip(self):
        for option, pricer in (("call", black_scholes_call), ("put", black_scholes_put)):
            for strike in (80., 100., 120.):
                for vol in (0.12, 0.4, 1.8):
                    price = pricer(100, strike, 1.5, -0.01, vol, 0.03)
                    answer = implied_volatility(price, 100, strike, 1.5, -0.01, 0.03, option=option)
                    self.assertAlmostEqual(answer, vol, places=9)

    def test_implied_volatility_boundaries(self):
        self.assertEqual(implied_volatility(0, 100, 100, 1, 0), 0)
        self.assertEqual(implied_volatility(100, 100, 100, 1, 0), math.inf)
        for price in (-0.1, 100.1):
            with self.assertRaises(ValueError):
                implied_volatility(price, 100, 100, 1, 0)
        with self.assertRaises(ValueError):
            implied_volatility(1, 100, 100, 0, 0)

    def test_invalid_inputs_rejected(self):
        for args in ((0, 100, 1, 0, 0.2), (100, -1, 1, 0, 0.2),
                     (100, 100, -1, 0, 0.2), (100, 100, 1, math.nan, 0.2),
                     (100, 100, 1, 0, -0.2)):
            with self.assertRaises(ValueError):
                black_scholes_call(*args)


class HestonTests(unittest.TestCase):
    def setUp(self):
        self.params = HestonParams(2., 0.04, 0.3, -0.7, 0.04)

    def test_parameter_validation_and_feller_boundary(self):
        for values in ((0, .04, .3, -.7, .04), (2, .04, -.3, -.7, .04),
                       (2, .04, .3, 1.1, .04), (2, .04, .3, -.7, -.04),
                       (2, math.nan, .3, -.7, .04)):
            with self.assertRaises(ValueError):
                HestonParams(*values)
        self.assertFalse(HestonParams(1, .04, 1, -.7, 0).satisfies_feller)
        self.assertEqual(HestonParams(1, .04, 0, -.7, 0).feller_ratio, math.inf)
        # Starting at zero still accumulates positive variance under mean reversion.
        p = HestonParams(2, .04, 0, -.7, 0)
        t = 1e-10
        self.assertAlmostEqual(p.integrated_variance(t)/(p.theta*p.kappa*t*t/2), 1., places=9)

    def test_characteristic_normalization_conjugacy_and_martingale(self):
        u = np.array([0.1, 1., 2., 10.])
        p, t, r, q = self.params, 3., 0.03, 0.01
        self.assertEqual(heston_characteristic(0, t, r, p, q), 1)
        self.assertAlmostEqual(heston_characteristic(-1j, t, r, p, q).real, math.exp((r-q)*t))
        np.testing.assert_allclose(heston_characteristic(-u, t, r, p, q),
                                   np.conj(heston_characteristic(u, t, r, p, q)), atol=1e-14)
        self.assertTrue(np.all(abs(heston_characteristic(u, t, r, p, q)) <= 1+1e-14))

    def test_characteristic_matches_independent_riccati_ode(self):
        for p in (self.params, HestonParams(.3, .06, 1.2, .9, .02),
                  HestonParams(.4, .03, .8, -1., .0)):
            for u in (0.2, 1.5, 3-0.5j):
                t, r, q = 4., .03, .01

                def rhs(time, y):
                    c, d = y
                    return [p.kappa*p.theta*d,
                            .5*p.xi*p.xi*d*d+(p.rho*p.xi*1j*u-p.kappa)*d
                            -.5*(u*u+1j*u)]

                solution = solve_ivp(rhs, (0, t), np.array([0j, 0j]),
                                     method="DOP853", rtol=1e-11, atol=1e-12)
                self.assertTrue(solution.success)
                c, d = solution.y[:, -1]
                independent = np.exp(1j*u*(r-q)*t+c+d*p.v0)
                np.testing.assert_allclose(heston_characteristic(u, t, r, p, q),
                                           independent, rtol=2e-10, atol=2e-11)

    def test_fractional_moment_near_upper_endpoint(self):
        # When rho*xi > kappa, a+d tends to zero as u tends to -i.
        p = HestonParams(.2, .04, 1., .8, .04)
        powers = np.array([0., .5, 1-1e-10, 1-1e-12, 1-1e-15, 1.])
        values = heston_characteristic(-1j*powers, 1., .02, p)
        np.testing.assert_allclose(values.imag, 0., rtol=0., atol=1e-15)
        # Jensen: E[(S_T/S_0)^b] <= E[S_T/S_0]^b, 0 <= b <= 1.
        self.assertTrue(np.all(values.real <= np.exp(.02*powers) + 2e-15))
        self.assertEqual(values[0], 1)
        np.testing.assert_allclose(values[-2:], math.exp(.02), rtol=0., atol=2e-15)
        # A horizontal approach creates a large g. Unused Taylor terms
        # must not overflow during vectorized log1p evaluation.
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            edge = heston_characteristic(1e-100-1j, 1., .02, p)
        self.assertAlmostEqual(edge, math.exp(.02), places=13)

    def test_transform_across_rationalization_switch(self):
        # Re(a) changes sign at the pricing contour Im(u) = -1/2.
        p = HestonParams(.4, .04, 1., .8, .04)
        u = np.array([.7-1j*b for b in (0., .5-1e-9, .5, .5+1e-9, 1.)]
                     + [0j, -.5j, -1j, 1e-12-1j])
        t, r, q = 2., .03, .01

        def rhs(time, state):
            d = state[u.size:]
            return np.concatenate([p.kappa*p.theta*d,
                                   .5*p.xi**2*d*d+(p.rho*p.xi*1j*u-p.kappa)*d
                                   -.5*u*(u+1j)])

        solution = solve_ivp(rhs, (0, t), np.zeros(2*u.size, dtype=complex),
                             method="DOP853", rtol=1e-12, atol=1e-14)
        self.assertTrue(solution.success)
        c, d = np.split(solution.y[:, -1], 2)
        expected = np.exp(1j*u*(r-q)*t+c+d*p.v0)
        actual = heston_characteristic(u, t, r, p, q)
        np.testing.assert_allclose(actual, expected, rtol=0., atol=5e-13)
        np.testing.assert_allclose(heston_characteristic(-u.conj(), t, r, p, q),
                                   actual.conj(), rtol=0., atol=5e-14)

    def test_deterministic_variance_and_small_xi_limit(self):
        p = HestonParams(2, .04, 0, -.7, .09)
        t = 1.7
        integrated = .04*t+(.09-.04)*(1-math.exp(-2*t))/2
        expected = black_scholes_call(100, 105, t, .03, math.sqrt(integrated/t), .01)
        self.assertAlmostEqual(heston_call(100, 105, t, .03, p, .01), expected, places=12)
        almost = HestonParams(2, .04, 1e-10, -.7, .09)
        self.assertAlmostEqual(heston_call(100, 105, t, .03, almost, .01), expected, places=8)

    def test_subnormal_xi_is_an_explicit_numerical_domain_error(self):
        tiny = HestonParams(1, .04, 1e-170, -.7, .04)
        with self.assertRaisesRegex(PricingNumericalError, "xi=0"):
            heston_characteristic(1, 1, .03, tiny)
        with self.assertRaisesRegex(PricingNumericalError, "xi=0"):
            heston_call(100, 100, 1, .03, tiny)
        with self.assertRaisesRegex(PricingNumericalError, "xi=0"):
            heston_call_adaptive(100, 100, 1, .03, tiny)
        deterministic = HestonParams(1, .04, 0, -.7, .04)
        self.assertAlmostEqual(heston_call(100, 100, 1, .03, deterministic),
                               black_scholes_call(100, 100, 1, .03, .2), places=12)

    def test_unresolved_extreme_wing_is_not_returned_as_a_negative_price(self):
        boundary = HestonParams(.1, .04, 2, -1, .001)
        with self.assertRaisesRegex(PricingNumericalError, "no-arbitrage"):
            heston_call(100, 200, 1, .03, boundary, .01, quadrature_order=256)
        reference, error = heston_call_adaptive(100, 200, 1, .03, boundary, .01)
        self.assertGreaterEqual(reference, 0)
        self.assertLess(reference, 1e-8)
        self.assertLess(error, 1e-8)

    def test_impossible_adaptive_accuracy_raises_instead_of_hiding_warning(self):
        with self.assertRaisesRegex(PricingNumericalError, "did not converge|error estimate"):
            heston_call_adaptive(100, 100, 1, .02, self.params, absolute_tolerance=1e-22)

    def test_fourier_reference_benchmark(self):
        # Also verified below against independent adaptive integration.
        self.assertAlmostEqual(heston_call(100, 100, 1, .02, self.params),
                               8.686015398797025, places=10)

    def test_fixed_grid_matches_adaptive_integration(self):
        for t, strike in ((.01, 80), (.25, 120), (1, 100), (5, 60), (20, 150)):
            fixed = heston_call(100, strike, t, .02, self.params, .01)
            adaptive, error = heston_call_adaptive(100, strike, t, .02, self.params, .01)
            self.assertLess(abs(fixed-adaptive), 2e-7)
            self.assertLess(error, 2e-8)

    def test_price_bounds_strike_monotonicity_and_convexity(self):
        strikes = np.linspace(60, 150, 19)
        calls = heston_call(100, strikes, 1, .02, self.params, .01, quadrature_order=512)
        lower = np.maximum(100*math.exp(-.01)-strikes*math.exp(-.02), 0)
        self.assertTrue(np.all(calls >= lower-1e-8))
        self.assertTrue(np.all(calls <= 100*math.exp(-.01)+1e-8))
        self.assertTrue(np.all(np.diff(calls) <= 0))
        self.assertTrue(np.all(np.diff(calls, n=2) >= -1e-8))

    def test_put_parity_and_finite_interval_convergence(self):
        call = heston_call(100, 100, 1, .02, self.params)
        put = heston_put(100, 100, 1, .02, self.params)
        self.assertAlmostEqual(call-put, 100-100*math.exp(-.02), places=12)
        finite = heston_call(100, 100, 1, .02, self.params,
                             quadrature_order=512, integration_limit=300)
        self.assertAlmostEqual(call, finite, places=9)


if __name__ == "__main__":
    unittest.main()

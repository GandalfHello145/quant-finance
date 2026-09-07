import unittest

import numpy as np

from svlab.models import HestonParams
from svlab.simulation import simulate_heston


class SimulationTests(unittest.TestCase):
    def setUp(self):
        self.params = HestonParams(2.0, 0.04, 0.5, -0.7, 0.04)

    def test_reproducibility_and_terminal_path_agreement(self):
        a = simulate_heston(100, 1, 0.03, self.params, 80, 24, np.random.default_rng(17))
        b = simulate_heston(100, 1, 0.03, self.params, 80, 24, np.random.default_rng(17), return_paths=True)
        np.testing.assert_array_equal(a.terminal_spot, b.terminal_spot)
        np.testing.assert_array_equal(b.terminal_spot, b.spot_paths[:, -1])
        np.testing.assert_array_equal(b.terminal_variance, b.variance_paths[:, -1])
        np.testing.assert_array_equal(b.spot_paths[:, 0], np.full(80, 100))
        self.assertIsNone(a.spot_paths)
        self.assertEqual(b.spot_paths.shape, (80, 25))
        self.assertTrue(np.all(b.spot_paths > 0))

    def test_constant_variance_exact_log_solution_and_moments(self):
        params = HestonParams(2, 0.04, 0, -0.6, 0.04)
        n, steps, maturity, rate, dividend = 20000, 8, 0.75, 0.03, 0.01
        normals = np.random.default_rng(441).standard_normal((n, steps, 2))
        result = simulate_heston(100, maturity, rate, params, n, steps,
                                  np.random.default_rng(1), dividend, normals=normals)
        z_stock = params.rho * normals[:, :, 0] + np.sqrt(1 - params.rho**2) * normals[:, :, 1]
        integrated_variance = params.v0 * maturity
        exact = 100 * np.exp((rate - dividend) * maturity - integrated_variance / 2
                             + np.sqrt(params.v0 * maturity / steps) * z_stock.sum(axis=1))
        np.testing.assert_allclose(result.terminal_spot, exact, rtol=3e-14)
        expected_mean = 100 * np.exp((rate - dividend) * maturity)
        expected_variance = expected_mean**2 * np.expm1(integrated_variance)
        self.assertLess(abs(result.terminal_spot.mean() - expected_mean),
                        5 * np.sqrt(expected_variance / n))
        # For lognormal S, mu4/Var(S)^2=e^(4a)+2e^(3a)+3e^(2a)-3.
        fourth_ratio = (np.exp(4 * integrated_variance) + 2 * np.exp(3 * integrated_variance)
                        + 3 * np.exp(2 * integrated_variance) - 3)
        variance_se = expected_variance * np.sqrt((fourth_ratio - 1) / n)
        self.assertLess(abs(result.terminal_spot.var(ddof=1) - expected_variance), 5 * variance_se)

    def test_nonconstant_deterministic_variance_matches_euler_recursion(self):
        params = HestonParams(1.2, 0.03, 0, 0.2, 0.09)
        steps, dt = 10, 0.1
        normals = np.zeros((2, steps, 2))
        result = simulate_heston(100, steps * dt, 0.02, params, 2, steps,
                                  np.random.default_rng(3), return_paths=True, normals=normals)
        expected_v = params.theta + (params.v0 - params.theta) * (1 - params.kappa * dt) ** np.arange(steps + 1)
        np.testing.assert_allclose(result.variance_paths, np.tile(expected_v, (2, 1)))
        integrated_euler_variance = dt * expected_v[:-1].sum()
        np.testing.assert_allclose(result.terminal_spot, 100 * np.exp(0.02 - 0.5 * integrated_euler_variance))

    def test_full_truncation_retains_negative_raw_state(self):
        params = HestonParams(1, 0.04, 1, 0, 0.04)
        normals = np.array([[[-10.0, 0.0], [0.0, 0.0]]])
        result = simulate_heston(100, 1, 0, params, 1, 2, np.random.default_rng(9),
                                  return_paths=True, normals=normals)
        first_raw = 0.04 - 10 * np.sqrt(0.04 * 0.5)
        np.testing.assert_allclose(result.variance_paths[0], [0.04, first_raw, first_raw + 0.02])
        self.assertLess(result.terminal_variance[0], 0)
        np.testing.assert_allclose(result.spot_paths[0, 1:], 100 * np.exp(-0.5 * 0.04 * 0.5))

    def test_antithetic_pairs_reverse_both_brownian_drivers(self):
        params = HestonParams(2, 0.04, 0, -0.5, 0.04)
        result = simulate_heston(100, 1.5, 0.03, params, 20, 16,
                                  np.random.default_rng(2), dividend=0.01, antithetic=True)
        pair_log_sums = np.log(result.terminal_spot).reshape(-1, 2).sum(axis=1)
        expected = 2 * (np.log(100) + (0.03 - 0.01 - 0.04 / 2) * 1.5)
        np.testing.assert_allclose(pair_log_sums, expected, atol=2e-14)

    def test_invalid_inputs(self):
        for change in ({"spot": np.nan}, {"maturity": np.inf}, {"rate": np.nan},
                       {"dividend": np.inf}, {"n_paths": 2.5}, {"n_steps": 0},
                       {"n_steps": True}, {"spot": 0}, {"spot": True},
                       {"rate": 0.03 + 0.1j}, {"maturity": -1},
                       {"antithetic": True, "n_paths": 3}):
            kwargs = dict(spot=100, maturity=1, rate=0, params=self.params,
                          n_paths=2, n_steps=2, rng=np.random.default_rng(1))
            kwargs.update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                simulate_heston(**kwargs)
        with self.assertRaises(TypeError):
            simulate_heston(100, 1, 0, self.params, 2, 2, 1)


if __name__ == "__main__":
    unittest.main()

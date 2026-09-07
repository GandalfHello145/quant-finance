import unittest

import numpy as np
from scipy.stats import t

from svlab.estimators import (price_european_call_control_variate,
                              price_european_call_mc, price_european_call_sobol)
from svlab.models import HestonParams
from svlab.simulation import simulate_heston


class EstimatorTests(unittest.TestCase):
    def setUp(self):
        self.params = HestonParams(2, 0.04, 0.3, -0.7, 0.04)

    def test_plain_mc_equals_manual_discounted_samples(self):
        terminal = simulate_heston(100, 1, 0.03, self.params, 100, 12,
                                   np.random.default_rng(25), dividend=0.01).terminal_spot
        samples = np.exp(-0.03) * np.maximum(terminal - 100, 0)
        result = price_european_call_mc(100, 100, 1, 0.03, self.params, 100, 12,
                                        np.random.default_rng(25), dividend=0.01)
        self.assertAlmostEqual(result.estimate, samples.mean(), places=13)
        self.assertAlmostEqual(result.standard_error, samples.std(ddof=1) / 10, places=13)
        self.assertEqual(result.n_independent, 100)

    def test_antithetic_error_uses_pair_means(self):
        terminal = simulate_heston(100, 1, 0.03, self.params, 100, 12,
                                   np.random.default_rng(5), antithetic=True).terminal_spot
        paired = (np.exp(-0.03) * np.maximum(terminal - 100, 0)).reshape(-1, 2).mean(axis=1)
        result = price_european_call_mc(100, 100, 1, 0.03, self.params, 100, 12,
                                        np.random.default_rng(5), antithetic=True)
        self.assertAlmostEqual(result.estimate, paired.mean(), places=13)
        self.assertAlmostEqual(result.standard_error, paired.std(ddof=1) / np.sqrt(50), places=13)
        self.assertEqual(result.n_independent, 50)

    def test_control_pilot_and_production_are_disjoint_and_centered_correctly(self):
        rng, discount = np.random.default_rng(53), np.exp(-0.03)
        # Matching non-divisible block sizes exercises streaming covariance.
        pilot = np.concatenate([simulate_heston(100, 1, 0.03, self.params, n, 8, rng,
                                                dividend=0.02).terminal_spot for n in (32, 32, 6)])
        terminal = np.concatenate([simulate_heston(100, 1, 0.03, self.params, n, 8, rng,
                                                   dividend=0.02).terminal_spot for n in (32, 32, 32, 4)])
        pilot_x, pilot_y = discount * pilot, discount * np.maximum(pilot - 100, 0)
        beta = np.cov(pilot_x, pilot_y, ddof=1)[0, 1] / pilot_x.var(ddof=1)
        adjusted = discount * np.maximum(terminal - 100, 0) - beta * (discount * terminal - 100 * np.exp(-0.02))
        result = price_european_call_control_variate(100, 100, 1, 0.03, self.params, 100, 8,
                                                     np.random.default_rng(53), dividend=0.02,
                                                     pilot_paths=70, block_size=32)
        self.assertAlmostEqual(result.diagnostics["control_coefficient"], beta, places=13)
        self.assertAlmostEqual(result.estimate, adjusted.mean(), places=12)
        self.assertAlmostEqual(result.standard_error, adjusted.std(ddof=1) / 10, places=13)
        self.assertEqual(result.diagnostics["total_simulated_paths"], 170)

    def test_sobol_uncertainty_is_between_independent_scrambles(self):
        result = price_european_call_sobol(100, 100, 1, 0.02, self.params, 64, 8,
                                           np.random.default_rng(8), n_scrambles=5)
        replicate = np.array(result.diagnostics["replicate_estimates"])
        expected_se = replicate.std(ddof=1) / np.sqrt(5)
        self.assertAlmostEqual(result.estimate, replicate.mean(), places=13)
        self.assertAlmostEqual(result.standard_error, expected_se, places=13)
        self.assertAlmostEqual(result.confidence_interval[1] - result.estimate,
                               t.ppf(0.975, 4) * expected_se, places=13)
        self.assertEqual(result.n_paths, 320)
        self.assertEqual(result.n_independent, 5)
        again = price_european_call_sobol(100, 100, 1, 0.02, self.params, 64, 8,
                                          np.random.default_rng(8), n_scrambles=5)
        self.assertEqual(result, again)

    def test_expiry_and_validation(self):
        result = price_european_call_control_variate(110, 100, 0, 0.03, self.params, 16, 2,
                                                     np.random.default_rng(2), pilot_paths=8)
        self.assertAlmostEqual(result.estimate, 10, places=12)
        self.assertEqual(result.standard_error, 0)
        for function in (price_european_call_mc, price_european_call_control_variate,
                         price_european_call_sobol):
            with self.subTest(function=function.__name__), self.assertRaises(ValueError):
                function(100, float("nan"), 1, 0, self.params, 16, 4, np.random.default_rng(1))
        with self.assertRaises(ValueError):
            price_european_call_sobol(100, 100, 1, 0, self.params, 100, 4, np.random.default_rng(1))
        with self.assertRaises(ValueError):
            price_european_call_mc(100, 100, 1, 0, self.params, 2, 4,
                                    np.random.default_rng(1), antithetic=True)


if __name__ == "__main__":
    unittest.main()

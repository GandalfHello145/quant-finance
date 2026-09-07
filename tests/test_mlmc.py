import unittest

import numpy as np

from svlab.estimators import price_european_call_mc
from svlab.mlmc import price_european_call_mlmc, simulate_coupled_heston
from svlab.models import HestonParams
from svlab.simulation import simulate_heston


class MLMCTests(unittest.TestCase):
    def setUp(self):
        self.params = HestonParams(2, 0.04, 0.5, -0.7, 0.04)

    def test_coarse_and_fine_match_explicit_brownian_coupling(self):
        fine_normals = np.random.default_rng(151).standard_normal((40, 12, 2))
        coarse_normals = fine_normals.reshape(40, 6, 2, 2).sum(axis=2) / np.sqrt(2)
        coupled = simulate_coupled_heston(100, 1, 0.03, self.params, 40, 6,
                                          np.random.default_rng(2), dividend=0.01,
                                          fine_normals=fine_normals)
        fine = simulate_heston(100, 1, 0.03, self.params, 40, 12,
                                np.random.default_rng(2), dividend=0.01, normals=fine_normals)
        coarse = simulate_heston(100, 1, 0.03, self.params, 40, 6,
                                  np.random.default_rng(2), dividend=0.01, normals=coarse_normals)
        np.testing.assert_array_equal(coupled.fine_terminal_spot, fine.terminal_spot)
        np.testing.assert_array_equal(coupled.fine_terminal_variance, fine.terminal_variance)
        np.testing.assert_array_equal(coupled.coarse_terminal_spot, coarse.terminal_spot)
        np.testing.assert_array_equal(coupled.coarse_terminal_variance, coarse.terminal_variance)

    def test_constant_variance_has_zero_level_corrections_up_to_roundoff(self):
        params = HestonParams(2, 0.04, 0, -0.4, 0.04)
        coupled = simulate_coupled_heston(100, 1, 0.03, params, 100, 10, np.random.default_rng(64))
        np.testing.assert_allclose(coupled.fine_terminal_spot, coupled.coarse_terminal_spot,
                                   rtol=2e-14, atol=1e-12)
        result = price_european_call_mlmc(100, 100, 1, 0.03, params, [300, 100, 80],
                                          np.random.default_rng(4))
        for level in result.levels[1:]:
            self.assertLess(abs(level.estimate), 1e-11)
            self.assertLess(level.sample_variance, 1e-20)

    def test_single_level_matches_plain_mc(self):
        mlmc = price_european_call_mlmc(100, 100, 1, 0.03, self.params, [100],
                                        np.random.default_rng(9), base_steps=8, block_size=32)
        plain = price_european_call_mc(100, 100, 1, 0.03, self.params, 100, 8,
                                       np.random.default_rng(9), block_size=32)
        self.assertEqual(mlmc.estimate, plain.estimate)
        self.assertEqual(mlmc.standard_error, plain.standard_error)
        self.assertEqual(mlmc.confidence_interval, plain.confidence_interval)

    def test_telescoping_aggregation_error_and_cost(self):
        result = price_european_call_mlmc(100, 100, 1, 0.03, self.params, [120, 80, 40],
                                          np.random.default_rng(5), base_steps=4, block_size=31)
        self.assertEqual(result.estimate, sum(level.estimate for level in result.levels))
        self.assertAlmostEqual(result.standard_error**2,
                               sum(level.sample_variance / level.n_paths for level in result.levels), places=14)
        self.assertEqual(result.total_cost, 120 * 4 + 80 * (8 + 4) + 40 * (16 + 8))
        self.assertEqual(result.finest_steps, 16)
        again = price_european_call_mlmc(100, 100, 1, 0.03, self.params, [120, 80, 40],
                                         np.random.default_rng(5), base_steps=4, block_size=31)
        self.assertEqual(result, again)

    def test_invalid_allocations_and_inputs(self):
        for counts in ([], [1], [2, 3.5], [True, 2], None):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                price_european_call_mlmc(100, 100, 1, 0.03, self.params, counts,
                                          np.random.default_rng(1))
        with self.assertRaises(ValueError):
            simulate_coupled_heston(100, float("inf"), 0, self.params, 2, 4, np.random.default_rng(1))


if __name__ == "__main__":
    unittest.main()

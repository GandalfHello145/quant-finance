import unittest

import numpy as np
import pandas as pd
from qf_lab.inference import (
    performance_bootstrap_intervals,
    stationary_bootstrap_indices,
    stationary_bootstrap_interval,
    white_reality_check,
)


class StationaryBootstrapTests(unittest.TestCase):
    def test_performance_table_reports_declared_uncertainty_contract(self) -> None:
        returns = pd.DataFrame(
            {
                "baseline": np.tile([0.01, -0.005, 0.002], 20),
                "candidate": np.tile([0.012, -0.004, 0.003], 20),
            }
        )
        table = performance_bootstrap_intervals(
            returns,
            periods_per_year=252,
            annual_risk_free_rate=0.0,
            bootstrap_samples=100,
            confidence_level=0.90,
            expected_block_length=3.0,
            rng=np.random.default_rng(13),
        )
        self.assertEqual(len(table), 8)
        self.assertEqual(set(table["strategy"]), {"baseline", "candidate"})
        self.assertTrue((table["valid_bootstrap_samples"] == 100).all())
        self.assertTrue((table["ci_lower"] <= table["ci_upper"]).all())

    def test_indices_are_bounded_and_reproducible(self) -> None:
        first = stationary_bootstrap_indices(
            20,
            8,
            expected_block_length=5.0,
            rng=np.random.default_rng(17),
        )
        second = stationary_bootstrap_indices(
            20,
            8,
            expected_block_length=5.0,
            rng=np.random.default_rng(17),
        )
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (8, 20))
        self.assertGreaterEqual(int(first.min()), 0)
        self.assertLess(int(first.max()), 20)

    def test_continuations_advance_circularly(self) -> None:
        indices = stationary_bootstrap_indices(
            12,
            3,
            expected_block_length=1e12,
            rng=np.random.default_rng(3),
        )
        np.testing.assert_array_equal(indices[:, 1:], (indices[:, :-1] + 1) % 12)

    def test_constant_statistic_has_degenerate_interval(self) -> None:
        interval = stationary_bootstrap_interval(
            np.ones(30),
            np.mean,
            bootstrap_samples=100,
            confidence_level=0.95,
            expected_block_length=4.0,
            rng=np.random.default_rng(9),
        )
        self.assertEqual(interval.estimate, 1.0)
        self.assertEqual(interval.standard_error, 0.0)
        self.assertEqual(interval.lower, 1.0)
        self.assertEqual(interval.upper, 1.0)

    def test_invalid_block_length_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            stationary_bootstrap_indices(10, 5, expected_block_length=0.5)


class RealityCheckTests(unittest.TestCase):
    def test_constant_positive_edge_has_minimum_monte_carlo_p_value(self) -> None:
        benchmark = np.zeros(50)
        candidates = np.column_stack((np.full(50, 0.01), np.full(50, 0.005)))
        result = white_reality_check(
            candidates,
            benchmark,
            bootstrap_samples=199,
            expected_block_length=5.0,
            rng=np.random.default_rng(2),
        )
        self.assertEqual(result.best_candidate, 0)
        self.assertAlmostEqual(result.p_value, 1.0 / 200.0)
        np.testing.assert_allclose(result.mean_differentials, [0.01, 0.005])

    def test_nonpositive_family_is_not_rejected(self) -> None:
        benchmark = np.zeros(40)
        candidates = np.column_stack((np.full(40, -0.01), np.full(40, -0.02)))
        result = white_reality_check(
            candidates,
            benchmark,
            bootstrap_samples=99,
            expected_block_length=3.0,
            rng=np.random.default_rng(1),
        )
        self.assertEqual(result.p_value, 1.0)

    def test_alignment_is_required(self) -> None:
        with self.assertRaisesRegex(ValueError, "equal observation counts"):
            white_reality_check(
                np.zeros((9, 2)),
                np.zeros(10),
                bootstrap_samples=10,
                expected_block_length=2.0,
            )


if __name__ == "__main__":
    unittest.main()

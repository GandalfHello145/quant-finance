"""Verify two-date records against the summary bounds and the original budget."""

import unittest

import numpy as np
from scipy.optimize import linprog

from scripts.aggregation import identified_bounds
from scripts.compression import extremal_records
from scripts.fee_geometry import asymmetric_support


class CompressionTests(unittest.TestCase):
    def check_summaries(self, pair, A, B, tv):
        shares = []
        for records, totals in zip(pair, (A, B)):
            self.assertEqual(records.shape, (len(A), 2 * A.shape[1]))
            self.assertTrue((records >= 0).all())
            dates = records.reshape(*A.shape, 2)
            np.testing.assert_allclose(dates.sum(axis=2), totals, rtol=5e-16, atol=0.0)
            shares.append(
                np.divide(
                    dates, totals[..., None], out=np.zeros_like(dates), where=totals[..., None] > 0
                )
            )
        observed = np.abs(shares[0] - shares[1]).sum(axis=2) / 2
        observed[(A == 0) | (B == 0)] = 0.0
        np.testing.assert_allclose(observed, tv, rtol=0.0, atol=5e-16)

    def check_endpoints(self, A, B, tv, down=1.0, up=1.0, atol=1e-13):
        pairs = extremal_records(A, B, tv, down, up)
        bounds = identified_bounds(A, B, tv, down, up)
        self.assertEqual(len(pairs), 2)
        for pair, bound in zip(pairs, bounds):
            self.check_summaries(pair, A, B, tv)
            value = asymmetric_support(*pair, down, up)
            np.testing.assert_allclose(value, bound, rtol=2e-13, atol=atol)
        return pairs

    def test_batch_endpoints_and_interpolation(self):
        rng = np.random.default_rng(433)
        for k in (1, 4, 17, 64):
            A, B = rng.exponential(size=(2, 48, k))
            tv = rng.random(size=A.shape)
            tv[::2] = rng.choice([0.0, 0.25, 0.75, 1.0], size=tv[::2].shape)
            A[A < 0.15] = B[B < 0.15] = 0.0
            tv[(A == 0) | (B == 0)] = 0.0
            for down, up in ((1.0, 1.0), (0.2, 2.0), (3.0, 0.4)):
                with self.subTest(k=k, down=down, up=up):
                    low, high = self.check_endpoints(A, B, tv, down, up)
                    for t in (0.25, 0.5, 0.75):
                        pair = tuple((1 - t) * x + t * y for x, y in zip(low, high))
                        self.check_summaries(pair, A, B, tv)

    def test_equal_scores_require_splitting_an_overlap(self):
        A = B = np.ones((1, 3))
        tv = np.full_like(A, 0.5)
        low, high = self.check_endpoints(A, B, tv)
        # Six mass units, three required to the left of the median. The
        # unmatched A contributes 1.5. Split a unit central atom in half.
        np.testing.assert_array_equal(high[0], [[1.0, 0.0, 0.75, 0.25, 0.5, 0.5]])
        np.testing.assert_array_equal(high[1], [[0.5, 0.5, 0.25, 0.75, 0.0, 1.0]])
        np.testing.assert_allclose(asymmetric_support(*low, 1.0, 1.0), [2.0])
        np.testing.assert_allclose(asymmetric_support(*high, 1.0, 1.0), [3.0])
        for limits in ((5.0, 3.0), (3.0, 5.0)):
            _, high = self.check_endpoints(A, B, tv, *limits)
            np.testing.assert_allclose(asymmetric_support(*high, *limits), [12.0])

    def test_empty_one_sided_disjoint_and_deterministic_ties(self):
        A = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [2.0, 0.0, 0.0],
                [1.0, 2.0, 1.0],
                [1.0, 1.0, 3.0],
            ]
        )
        B = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [0.0, 0.0, 7.0],
                [1.0, 2.0, 1.0],
                [2.0, 2.0, 6.0],
            ]
        )
        tv = np.zeros_like(A)
        tv[-2] = [1.0, 0.0, 0.75]
        for down, up in ((1.0, 1.0), (1.0, 100.0), (20.0, 1.0)):
            self.check_endpoints(A, B, tv, down, up)

    def test_original_primal_program_has_the_claimed_optima(self):
        # Includes quantiles on the leftmost and rightmost possible scores.
        A = np.array([[1.0, 2.0, 1.0], [7.0, 4.0, 1.0], [0.0, 1.0, 2.0]])
        B = np.array([[3.0, 1.0, 5.0], [1.0, 8.0, 1.0], [4.0, 2.0, 4.0]])
        tv = np.array([[0.25, 0.5, 0.75], [0.75, 0.0, 0.25], [0.0, 0.4, 1.0]])
        for down, up in ((0.1, 2.0), (2.0, 0.1), (2.0, 3.0)):
            pairs = self.check_endpoints(A, B, tv, down, up)
            bounds = identified_bounds(A, B, tv, down, up)
            for (a, b), bound in zip(pairs, bounds):
                for x, y, expected in zip(a, b, bound):
                    result = linprog(
                        x - y, A_eq=[x + y], b_eq=[0.0], bounds=(-down, up), method="highs"
                    )
                    self.assertTrue(result.success, result.message)
                    self.assertAlmostEqual(-result.fun, expected, places=11)

    def test_small_exposures_near_unit_scores(self):
        A = np.array([[1e-24], [1.0], [1e-24], [1.0]])
        B = A[::-1]
        tv = np.array([[0.25], [0.25], [1.0], [1.0]])
        for down, up in ((1.0, 1.0), (1.0, 2.0), (3.0, 0.1)):
            self.check_endpoints(A, B, tv, down, up, atol=0.0)

    def test_bad_summaries_and_limits(self):
        for args in (
            ([[0]], [[1]], [[0.1]]),
            ([[1]], [[1]], [[1.1]]),
            ([[1]], [[1, 2]], [[0.5]]),
            ([[1]], [[1]], [0.5]),
            ([[-1]], [[1]], [[0]]),
            ([[1]], [[np.inf]], [[0]]),
            ([[1]], [[1]], [[0]], 0.0, 1.0),
            ([[1]], [[1]], [[0]], 1.0, np.nan),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                extremal_records(*args)

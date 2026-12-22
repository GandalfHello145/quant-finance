"""Check the block bounds by constructing portfolios on individual dates."""

import unittest
from itertools import product

import numpy as np

from scripts.aggregation import identified_bounds, summaries
from scripts.fee_geometry import asymmetric_support, tv_bounds
from scripts.timing import DATES

LIMITS = ((1.0, 1.0), (0.25, 2.0), (3.0, 0.4))


def enumerated_bounds(A, B, tv, down, up):
    """Use one budget across all dates of each candidate allocation."""

    def dates(*columns):
        return np.stack(columns, axis=2).reshape(len(A), -1)

    candidates = []
    for orientation in product((False, True), repeat=A.shape[1]):
        # Either A alone uses the first date, or B alone uses the second.
        a0 = np.where(orientation, A * tv, A)
        b1 = np.where(orientation, B, B * tv)
        a = dates(a0, A - a0)
        b = dates(B - b1, b1)
        candidates.append(asymmetric_support(a, b, down, up))

    # Three dates per block separate the unmatched masses from the overlap.
    zero = np.zeros_like(A)
    a = dates(A * tv, A * (1 - tv), zero)
    b = dates(zero, B * (1 - tv), B * tv)
    return np.min(candidates, axis=0), asymmetric_support(a, b, down, up)


class AggregationTests(unittest.TestCase):
    def test_all_orientations_against_sweep(self):
        rng = np.random.default_rng(815)
        A, B = rng.integers(1, 10, size=(2, 32, 6)).astype(float)
        tv = rng.uniform(size=A.shape)
        # Include coincident knots, disjoint supports and missing exposures.
        tv[::2] = rng.choice([0.0, 0.25, 0.5, 1.0], size=tv[::2].shape)
        A[::3, 0] = B[::3, 1] = A[::3, 2] = B[::3, 2] = 0.0
        tv[::3, :3] = 0.0
        for down, up in LIMITS:
            with self.subTest(down=down, up=up):
                actual = identified_bounds(A, B, tv, down, up)
                expected = enumerated_bounds(A, B, tv, down, up)
                np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=1e-13)

    def test_small_fee_exposure(self):
        for endpoint in identified_bounds([[1e-24]], [[1.0]], [[1.0]]):
            np.testing.assert_allclose(endpoint, [2e-24], atol=0.0, rtol=1e-14)

    def test_very_unequal_totals_across_two_blocks(self):
        for endpoint in identified_bounds([[1e-24, 0]], [[0, 1.0]], [[0, 0]]):
            np.testing.assert_allclose(endpoint, [2e-24], atol=0.0, rtol=1e-14)

    def test_one_block_closed_form(self):
        A, B, tv = np.array(
            list(product([0.5, 1.0, 5.0], [0.25, 1.0, 8.0], [0.0, 0.05, 0.5, 0.99, 1.0]))
        ).T
        for down, up in LIMITS:
            actual = identified_bounds(A[:, None], B[:, None], tv[:, None], down, up)
            expected = tv_bounds(A, B, tv, down, up)
            np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=1e-14)

    def test_single_budget_can_transfer_fees_across_one_sided_blocks(self):
        # Separately every block has zero support. Under the joint budget,
        # each unit moved from A to B increases the difference by two.
        A = np.array([[2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 2.0, 0.0]])
        B = np.array([[0.0, 3.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        for down, up in LIMITS:
            lo, hi = identified_bounds(A, B, np.zeros_like(A), down, up)
            expected = [2 * min(2 * down, 3 * up), 0.0, 0.0]
            for bound in (lo, hi):
                np.testing.assert_allclose(bound, expected, atol=1e-14)

    def test_bounds_contain_observed_calendar(self):
        rng = np.random.default_rng(314)
        a, b = rng.exponential(size=(2, 20, DATES + 1))
        a[a < 1.0] = b[b < 1.0] = 0.0
        for down, up in LIMITS:
            observed = asymmetric_support(a, b, down, up)
            for size in (4, 16, 64, DATES):
                with self.subTest(size=size, down=down, up=up):
                    A, B, tv = summaries(a, b, size)
                    coarse = asymmetric_support(A, B, down, up)
                    lo, hi = identified_bounds(A, B, tv, down, up)
                    values = np.stack((coarse, lo, observed, hi))
                    self.assertGreaterEqual(np.diff(values, axis=0).min(), -1e-11)

    def test_closing_sale_belongs_to_last_block(self):
        a, b = np.zeros((2, 1, DATES + 1))
        a[0, -2:] = [3.0, 1.0]
        b[0, -1] = 2.0
        A, B, tv = summaries(a, b, DATES // 2)
        np.testing.assert_array_equal(A, [[0.0, 4.0]])
        np.testing.assert_array_equal(B, [[0.0, 2.0]])
        np.testing.assert_array_equal(tv, [[0.0, 0.75]])

    def test_inconsistent_summaries(self):
        for A, B, tv in (
            ([[1.0]], [[1.0]], [[-0.1]]),
            ([[1.0]], [[1.0]], [[1.1]]),
            ([[0.0]], [[2.0]], [[0.1]]),
            ([[0.0]], [[0.0]], [[1.0]]),
            ([[1.0]], [[1.0, 1.0]], [[0.0]]),
            ([[1.0]], [[1.0]], [0.0]),
        ):
            with self.subTest(A=A, B=B, tv=tv), self.assertRaises(ValueError):
                identified_bounds(A, B, tv)

"""Independent checks for the pathwise fee-redistribution calculation."""

import unittest
from itertools import product

import numpy as np
from scipy.optimize import linprog

from scripts.fee_geometry import (
    asymmetric_support,
    exposure_support,
    gap_envelope,
    group_dates,
    tv_bounds,
)


def vertices(w):
    """Enumerate box/hyperplane vertices, without ratios or a median."""
    if not w.any():
        yield from map(np.asarray, product((-1.0, 1.0), repeat=len(w)))
        return
    for free in np.flatnonzero(w):
        fixed = np.arange(len(w)) != free
        for signs in product((-1.0, 1.0), repeat=len(w) - 1):
            u = np.zeros(len(w))
            u[fixed] = signs
            u[free] = -(w @ u) / w[free]
            if abs(u[free]) <= 1:
                yield u


class FeeGeometryTests(unittest.TestCase):
    def test_primal_lp_against_dual_and_witness(self):
        rng = np.random.default_rng(413)
        a, b = rng.exponential(size=(2, 32, 13))
        a[a < 0.6] = 0.0
        b[b < 0.6] = 0.0
        gamma, u = exposure_support(a, b, witness=True)
        for i, (x, y) in enumerate(zip(a, b)):
            # An independent primal LP, solved as minimization of (a-b) @ u.
            result = linprog(x - y, A_eq=[x + y], b_eq=[0.0], bounds=(-1.0, 1.0), method="highs")
            self.assertTrue(result.success, result.message)
            self.assertAlmostEqual(gamma[i], -result.fun, places=10)
            self.assertAlmostEqual((y - x) @ u[i], gamma[i], places=11)
            self.assertAlmostEqual((y + x) @ u[i], 0.0, places=11)
            self.assertTrue((abs(u[i]) <= 1).all())

    def test_all_three_date_integer_pairs(self):
        samples = np.array(list(product(range(3), repeat=6)), dtype=float)
        a, b = np.split(samples, 2, axis=1)
        gamma, u = exposure_support(a, b, witness=True)
        reference = [max((y - x) @ v for v in vertices(x + y)) for x, y in zip(a, b)]
        np.testing.assert_allclose(gamma, reference, rtol=2e-15, atol=0)
        np.testing.assert_allclose(((a + b) * u).sum(1), 0.0, atol=2e-15)
        np.testing.assert_allclose(((b - a) * u).sum(1), gamma, atol=2e-15)
        np.testing.assert_array_equal(exposure_support(a, b), gamma)

    def test_fractional_ties_and_zero_weight(self):
        a = [[1, 1, 1, 0, 0]]
        b = [[0, 1, 1, 3, 0]]
        gamma, u = exposure_support(a, b, witness=True)
        np.testing.assert_array_equal(gamma, [4.0])
        np.testing.assert_array_equal(u, [[-1.0, -0.5, -0.5, 1.0, 0.0]])

    def test_zero_and_proportional_rows(self):
        a = np.array([[0, 0, 0], [1, 0, 2], [1, 2, 7], [0, 0, 0]])
        b = np.array([[0, 0, 0], [0, 0, 0], [3, 6, 21], [5, 6, 7]])
        gamma, u = exposure_support(a, b, witness=True)
        np.testing.assert_array_equal(gamma, np.zeros(4))
        np.testing.assert_array_equal(u, np.zeros_like(a))
        np.testing.assert_array_equal(exposure_support([[0.35]], [[0.14]]), [0.0])

    def test_permutation_exchange_and_scaling(self):
        rng = np.random.default_rng(901)
        a, b = rng.uniform(size=(2, 20, 17))
        gamma = exposure_support(a, b)
        p = rng.permutation(a.shape[1])
        np.testing.assert_allclose(exposure_support(b[:, p], a[:, p]), gamma)
        for scale in [1e-100, 1e-17, 1e30]:
            np.testing.assert_allclose(
                exposure_support(scale * a, scale * b), scale * gamma, rtol=5e-15, atol=0.0
            )

    def test_tiny_support_even_near_unit_ratios(self):
        # The small first-date charge disappears in floating-point 1 + x.
        # The equality constraint gives u_2 = -(1+x)*u_1, so Gamma=2x/(1+x).
        x = 1e-24
        a, b = [[x, 0.0]], [[1.0, 1.0]]
        for x1, x2 in [(a, b), (b, a)]:
            np.testing.assert_allclose(
                exposure_support(x1, x2), [2 * x / (1 + x)], rtol=2e-15, atol=0.0
            )
        # Distinguish adjacent representable numbers near an interior tie.
        eps = np.spacing(1.0)
        np.testing.assert_allclose(
            exposure_support([[1.0, 1.0]], [[1.0, 1.0 + eps]]), [eps], rtol=2e-15, atol=0.0
        )

    def test_grouping_is_a_restriction_of_the_feasible_set(self):
        a = np.array([[3.0, 0.0, 0.0, 2.0], [1.0, 2.0, 1.0, 2.0]])
        b = np.array([[0.0, 3.0, 1.0, 1.0], [0.0, 2.0, 4.0, 1.0]])
        labels = [-2, -2, 6, 6]
        ca, cb = group_dates(a, labels), group_dates(b, labels)
        np.testing.assert_array_equal(ca, [[3.0, 2.0], [3.0, 3.0]])
        coarse, witness = exposure_support(ca, cb, witness=True)
        fine = exposure_support(a, b)
        self.assertTrue((coarse <= fine).all())
        self.assertGreater(fine[0], coarse[0])
        lifted = witness[:, [0, 0, 1, 1]]
        np.testing.assert_allclose(((a + b) * lifted).sum(1), 0.0, atol=1e-14)
        np.testing.assert_allclose(((b - a) * lifted).sum(1), coarse, atol=1e-14)
        np.testing.assert_array_equal(group_dates(a, np.arange(4)), a)
        for x in [a, b]:
            np.testing.assert_array_equal(group_dates(x, [0] * 4), x.sum(1, keepdims=True))
        np.testing.assert_array_equal(
            exposure_support(a.sum(1, keepdims=True), b.sum(1, keepdims=True)), [0.0, 0.0]
        )

    def test_sharp_envelope_from_direct_squares(self):
        a = np.array([[1.0, 1.0, 0.0], [2.0, 0.0, 1.0], [3.0, 0.0, 1.0]])
        b = np.array([[0.0, 1.0, 4.0], [1.0, 1.0, 5.0], [1.0, 5.0, 6.0]])
        A, B = np.array([-1.0, 1.0, 3.0]), np.array([-3.0, 5.0, -2.0])
        gamma, u = exposure_support(a, b, witness=True)
        gap, penalty, radius = gap_envelope(A, B, gamma)
        for i, (x, y) in enumerate(zip(a, b)):
            for h in [0.0, 0.2, radius[i], radius[i] + 0.5]:

                def loss_difference(v):
                    return (B[i] - h * (y @ v)) ** 2 - (A[i] - h * (x @ v)) ** 2

                minimum = min(map(loss_difference, vertices(x + y)))
                self.assertAlmostEqual(minimum, gap[i] - h * penalty[i])
                adverse = np.sign(A[i] + B[i]) * u[i]
                self.assertAlmostEqual(minimum, loss_difference(adverse))
                if h == radius[i] and h > 0:
                    self.assertAlmostEqual(minimum, 0.0)
                else:
                    self.assertEqual(minimum > 0, h < radius[i])

    def test_radius_handles_ties_zero_penalty_and_signs(self):
        gap, penalty, radius = gap_envelope(
            [2.0, 1.0, -1.0, 1.0, 2.0, -2.0],
            [1.0, 1.0, 1.0, -3.0, 4.0, -3.0],
            [0.0, 2.0, 2.0, 2.0, 0.0, 1e-24],
        )
        np.testing.assert_allclose(gap, [-3.0, 0.0, 0.0, 8.0, 12.0, 5.0])
        np.testing.assert_allclose(penalty, [0.0, 4.0, 0.0, 4.0, 0.0, 5e-24], atol=0.0)
        np.testing.assert_allclose(radius, [0.0, 0.0, 0.0, 2.0, np.inf, 1e24])

    def test_invalid_inputs(self):
        for bad in (
            [],
            [[]],
            [1.0],
            [[-1.0]],
            [[np.inf]],
            [[np.nan]],
            [[1j]],
            [["1"]],
            [[1.0, 2.0]],
            [[1.0], [2.0]],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                exposure_support([[1.0]], bad)
        for labels in ([0], [0, 1, 0], [2, 1, 0], [0.0, 1.0, 2.0], [[0, 0, 1]]):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                group_dates([[1.0, 2.0, 3.0]], labels)
        for args in (
            ([], [], []),
            ([1.0], [1.0, 2.0], [1.0]),
            ([np.nan], [1.0], [1.0]),
            ([1.0], [1.0], [-1.0]),
            ([1.0], [1.0], [np.inf]),
            ([1.0], [1.0], [[1.0]]),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                gap_envelope(*args)


class AsymmetricFeeTests(unittest.TestCase):
    def test_asymmetric_primal_lp_and_tv_bounds(self):
        rng = np.random.default_rng(945)
        a, b = rng.exponential(size=(2, 24, 9))
        a[:, :3] = 0.0
        b[:, -3:] = 0.0
        A, B = a.sum(axis=1), b.sum(axis=1)
        tv = 0.5 * np.abs(a / A[:, None] - b / B[:, None]).sum(axis=1)
        for down, up in [(0.17, 3.0), (2.5, 0.5), (1.0, 1.0)]:
            gamma = asymmetric_support(a, b, down, up)
            low, high = tv_bounds(A, B, tv, down, up)
            np.testing.assert_allclose(gamma, asymmetric_support(b, a, up, down))
            for i, (x, y) in enumerate(zip(a, b)):
                solution = linprog(
                    x - y, A_eq=[x + y], b_eq=[0.0], bounds=(-down, up), method="highs"
                )
                self.assertTrue(solution.success, solution.message)
                self.assertAlmostEqual(gamma[i], -solution.fun, places=10)
                self.assertLessEqual(low[i], gamma[i] + 1e-12)
                self.assertLessEqual(gamma[i], high[i] + 1e-12)
        np.testing.assert_array_equal(asymmetric_support(a, b, 1.0, 1.0), exposure_support(a, b))

    def test_tv_bounds_are_attained(self):
        # The two orientations of the lower example need not be equivalent.
        A, B, t = np.array(
            list(
                product([0.5, 1.0, 8.0], [0.2, 1.0, 10.0], [0.0, 0.05, 0.25, 0.6, 0.9, 0.999, 1.0])
            )
        ).T
        zero = np.zeros_like(A)
        for down, up in [(1.0, 1.0), (1.0, 3.0), (4.0, 0.25)]:
            lower, upper = tv_bounds(A, B, t, down, up)
            pair1 = asymmetric_support(np.c_[A * t, A * (1 - t)], np.c_[zero, B], down, up)
            pair2 = asymmetric_support(np.c_[A, zero], np.c_[B * (1 - t), B * t], down, up)
            three = asymmetric_support(
                np.c_[A * t, A * (1 - t), zero], np.c_[zero, B * (1 - t), B * t], down, up
            )
            self.assertTrue((pair1 < pair2).any())
            self.assertTrue((pair2 < pair1).any())
            np.testing.assert_allclose(np.minimum(pair1, pair2), lower, rtol=2e-14)
            np.testing.assert_allclose(three, upper, rtol=2e-14)
            W = A + B
            direct = 2 * A * B * t * np.minimum(down / (W - A * t), up / (W - B * t))
            np.testing.assert_allclose(lower, direct, rtol=2e-14)
            direct = np.minimum(
                2 * A * B * t * (down + up) / W, np.minimum(2 * A * down, 2 * B * up)
            )
            np.testing.assert_allclose(upper, direct, rtol=2e-14)

    def test_endpoint_and_scale_cases(self):
        a = [[0.0, 0.0], [1.0, 2.0], [0.0, 5.0], [1.0, 0.0]]
        b = [[0.0, 0.0], [3.0, 6.0], [0.0, 0.0], [0.0, 3.0]]
        np.testing.assert_array_equal(asymmetric_support(a, b, 1.0, 3.0), [0.0, 0.0, 0.0, 2.0])
        np.testing.assert_array_equal(asymmetric_support(a, b, 3.0, 1.0), [0.0, 0.0, 0.0, 6.0])
        self.assertEqual(tv_bounds(5.0, 8.0, 0.0), (0.0, 0.0))
        self.assertEqual(tv_bounds(1.0, 3.0, 1.0, 1.0, 3.0), (2.0, 2.0))
        self.assertEqual(tv_bounds(1e-24, 1.0, 1.0), (2e-24, 2e-24))
        self.assertEqual(tv_bounds(0.1, 0.2, 0.0, 1e308, 1e308), (0.0, 0.0))
        for scale in [1e-200, 1e200]:
            np.testing.assert_allclose(
                tv_bounds(scale, scale, 0.5), [scale / 1.5, scale], rtol=2e-15, atol=0.0
            )
        # A tiny tail can decide which asymmetric limit is binding.
        np.testing.assert_allclose(
            asymmetric_support([[1.0, 0.0]], [[0.0, 1e-24]], 1.0, 1e25), [2.0], rtol=2e-15
        )
        np.testing.assert_allclose(
            asymmetric_support([[1e-24, 0.0]], [[1.0, 1.0]], 0.25, 2.0), [5e-25], atol=0.0
        )

    def test_bad_fee_limits_and_tv(self):
        for bad in [0.0, -1.0, [1.0], np.inf, np.nan, True]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                asymmetric_support([[1.0]], [[2.0]], 1.0, bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tv_bounds(1.0, 2.0, 0.5, bad, 1.0)
        for args in [
            (0.0, 1.0, 0.3),
            (1.0, -2.0, 0.2),
            (1.0, 2.0, 1.01),
            (1.0, 2.0, -0.01),
            (1.0, np.nan, 0.5),
            (1.0, 2.0, np.inf),
            ([1.0, 2.0], [2.0, 3.0, 4.0], [0.0, 0.1]),
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                tv_bounds(*args)

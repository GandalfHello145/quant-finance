import unittest

import numpy as np

from svlab.risk import empirical_var_es, risk_summary


class EmpiricalRiskTests(unittest.TestCase):
    def test_partial_boundary_atom_exact_tail_mass(self):
        # At 62.5% confidence, the tail has 1.5 observations: all of
        # loss 10 and half of loss 2. ES=(10 + .5*2)/1.5=22/3.
        var, es = empirical_var_es([0.0, 1.0, 2.0, 10.0], confidence=0.625)
        self.assertEqual(var, 2.0)
        self.assertAlmostEqual(es, 22.0 / 3.0)

    def test_tied_var_does_not_overweight_boundary_atom(self):
        # Taking mean(loss >= VaR) would include four observations and
        # return 4; only 1.5 observations of probability mass belong here.
        var, es = empirical_var_es([0.0, 1.0, 1.0, 1.0, 13.0], confidence=0.7)
        self.assertEqual(var, 1.0)
        self.assertAlmostEqual(es, 9.0)

    def test_integer_tail_and_high_confidence_small_sample(self):
        losses = np.arange(1.0, 11.0)
        var, es = empirical_var_es(losses, confidence=0.8)
        self.assertEqual(var, 8.0)
        self.assertEqual(es, 9.5)
        var, es = empirical_var_es(losses, confidence=0.99)
        self.assertEqual(var, 10.0)
        self.assertEqual(es, 10.0)

    def test_decimal_quantile_does_not_jump_at_roundoff(self):
        losses = np.arange(1.0, 101.0)
        for alpha, expected in ((0.07, 7.0), (0.14, 14.0), (0.28, 28.0)):
            with self.subTest(alpha=alpha):
                self.assertEqual(empirical_var_es(losses, alpha)[0], expected)

    def test_loss_sign_and_no_artificial_zero_floor(self):
        summary = risk_summary([2.0, 3.0, 4.0, 5.0], confidence=0.75)
        self.assertEqual(summary["value_at_risk"], -3.0)
        self.assertEqual(summary["expected_shortfall"], -2.0)
        self.assertEqual(summary["loss_probability"], 0.0)
        self.assertEqual(summary["mean"], 3.5)
        self.assertAlmostEqual(summary["rmse"], np.sqrt(13.5))

    def test_translation_and_positive_homogeneity(self):
        losses = np.array([-5.0, -1.0, 0.0, 1.0, 8.0])
        base = np.array(empirical_var_es(losses, 0.7))
        np.testing.assert_allclose(empirical_var_es(losses + 3.0, 0.7), base + 3.0)
        np.testing.assert_allclose(empirical_var_es(losses * 2.5, 0.7), base * 2.5)

    def test_singleton_and_invalid_inputs(self):
        self.assertEqual(empirical_var_es([4.0], 0.95), (4.0, 4.0))
        self.assertEqual(risk_summary([-4.0])["std"], 0.0)
        for values in ([], [1.0, np.nan], [[1.0, 2.0]]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                empirical_var_es(values)
        for alpha in (0.0, 1.0, -0.1, np.nan):
            with self.subTest(alpha=alpha), self.assertRaises(ValueError):
                empirical_var_es([1.0], alpha)


if __name__ == "__main__":
    unittest.main()

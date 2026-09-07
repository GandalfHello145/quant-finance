"""Synthetic recovery, holdout isolation, and degeneracy diagnostics."""

from dataclasses import replace
import json
import math
import unittest

import numpy as np

from svlab.models import HestonParams
from svlab.pricing import PricingNumericalError
from svlab.calibration import CallQuote, calibrate_heston, synthetic_quotes


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.truth = HestonParams(1.8, .045, .4, -.65, .035)
        cls.training = synthetic_quotes(cls.truth)
        cls.holdout = synthetic_quotes(cls.truth, strikes=(85, 95, 105, 115),
                                       maturities=(.75, 1.5))
        cls.fit = calibrate_heston(cls.training, n_starts=2, seed=51,
                                   holdout_quotes=cls.holdout)

    def test_synthetic_recovery_and_true_holdout(self):
        self.assertTrue(self.fit.success)
        self.assertLess(self.fit.rmse, 1e-7)
        self.assertLess(self.fit.holdout_rmse, 1e-7)
        np.testing.assert_allclose(list(self.fit.params.to_dict().values()),
                                   list(self.truth.to_dict().values()), rtol=1e-5, atol=1e-7)
        self.assertEqual(self.fit.training_count, 20)
        self.assertEqual(self.fit.holdout_count, 8)
        self.assertEqual(len(self.fit.start_costs), 2)
        self.assertEqual(self.fit.failed_starts, 0)

    def test_holdout_never_enters_fitting_objective(self):
        changed = [replace(q, price=q.price+0.01) for q in self.holdout]
        altered = calibrate_heston(self.training, n_starts=2, seed=51, holdout_quotes=changed)
        np.testing.assert_array_equal(altered.fitted_prices, self.fit.fitted_prices)
        self.assertAlmostEqual(altered.holdout_rmse, .01, places=8)

    def test_weighted_objective_and_diagnostics(self):
        perturbed = [replace(q, price=q.price+0.015*math.sin(i), weight=1+i%3)
                     for i, q in enumerate(self.training)]
        fit = calibrate_heston(perturbed, n_starts=1)
        weights = np.array([q.weight for q in perturbed])
        self.assertAlmostEqual(fit.cost, .5*np.dot(weights, fit.residuals**2), places=11)
        self.assertEqual(fit.jacobian_singular_values.shape, (5,))
        self.assertEqual(fit.numerical_rank, 5)
        self.assertTrue(math.isfinite(fit.condition_number))
        self.assertTrue(np.all(np.diff(fit.jacobian_singular_values) <= 0))
        json.dumps(fit.to_dict(), allow_nan=False)

    def test_duplicate_quotes_expose_nonidentification(self):
        repeated = [self.training[2]]*5
        fit = calibrate_heston(repeated, initial=self.truth, n_starts=1)
        self.assertLess(fit.numerical_rank, 5)
        self.assertEqual(fit.condition_number, math.inf)
        self.assertIsNone(fit.to_dict()["condition_number"])

    def test_unpriceable_calibration_start_is_not_reported_as_a_success(self):
        unresolved = HestonParams(.1, .04, 2, -.999, .001)
        with self.assertRaisesRegex(PricingNumericalError, "all calibration starts"):
            calibrate_heston(self.training, initial=unresolved, n_starts=1,
                              quadrature_order=256, max_nfev=10)

    def test_quote_and_fit_validation(self):
        for args in ((100, 100, 1, 0, -1), (100, 100, 1, 0, 101),
                     (100, 100, 0, 0, 5), (100, 100, 1, 0, math.nan)):
            with self.assertRaises(ValueError):
                CallQuote(*args)
        with self.assertRaises(ValueError):
            calibrate_heston(self.training[:4])
        with self.assertRaises(ValueError):
            calibrate_heston(self.training, n_starts=0)
        with self.assertRaises(ValueError):
            calibrate_heston(self.training, initial=HestonParams(30, .04, .3, -.7, .04))


if __name__ == "__main__":
    unittest.main()

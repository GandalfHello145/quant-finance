"""Tests for mean-variance, maximum-Sharpe, and risk-budgeting portfolios."""

from __future__ import annotations

import unittest

import numpy as np
from qf_lab.optimization import (
    efficient_frontier,
    global_minimum_variance_closed_form,
    max_sharpe,
    mean_variance,
    minimum_variance,
    portfolio_volatility,
    risk_contributions,
    risk_parity,
)


class MeanVarianceTests(unittest.TestCase):
    def test_closed_form_global_minimum_variance(self) -> None:
        covariance = np.diag([1.0, 4.0])
        weights = global_minimum_variance_closed_form(covariance)
        np.testing.assert_allclose(weights, [0.8, 0.2], atol=1e-12)
        self.assertAlmostEqual(np.sum(weights), 1.0)

    def test_constrained_minimum_variance(self) -> None:
        covariance = np.diag([1.0, 4.0])
        result = minimum_variance(covariance)
        self.assertTrue(result.success, result.message)
        np.testing.assert_allclose(result.weights, [0.8, 0.2], atol=1e-6)
        self.assertAlmostEqual(np.sum(result.weights), 1.0)

    def test_maximum_sharpe_matches_tangency_direction(self) -> None:
        means = np.array([0.10, 0.12])
        covariance = np.diag([0.04, 0.09])
        risk_free = 0.02
        direction = np.linalg.solve(covariance, means - risk_free)
        expected = direction / np.sum(direction)
        result = max_sharpe(means, covariance, risk_free_rate=risk_free)
        self.assertTrue(result.success, result.message)
        np.testing.assert_allclose(result.weights, expected, atol=1e-5)

    def test_mean_variance_respects_simplex(self) -> None:
        result = mean_variance(
            [0.05, 0.10, 0.08],
            [[0.04, 0.01, 0.00], [0.01, 0.09, 0.01], [0.00, 0.01, 0.06]],
            risk_aversion=3.0,
        )
        self.assertTrue(result.success, result.message)
        self.assertAlmostEqual(np.sum(result.weights), 1.0, places=8)
        self.assertTrue(np.all(result.weights >= -1e-10))


class RiskParityTests(unittest.TestCase):
    def test_euler_risk_contributions_sum_to_volatility(self) -> None:
        covariance = np.array([[0.04, 0.006], [0.006, 0.09]])
        weights = np.array([0.6, 0.4])
        self.assertAlmostEqual(
            np.sum(risk_contributions(weights, covariance)),
            portfolio_volatility(weights, covariance),
        )

    def test_diagonal_equal_risk_portfolio_is_inverse_volatility(self) -> None:
        covariance = np.diag([0.04, 0.16])
        result = risk_parity(covariance)
        self.assertTrue(result.success, result.message)
        np.testing.assert_allclose(result.weights, [2.0 / 3.0, 1.0 / 3.0], atol=1e-5)
        contributions = risk_contributions(result.weights, covariance)
        self.assertAlmostEqual(contributions[0], contributions[1], places=7)


class FrontierTests(unittest.TestCase):
    def test_frontier_hits_requested_returns(self) -> None:
        means = np.array([0.05, 0.15])
        covariance = np.array([[0.04, 0.01], [0.01, 0.09]])
        targets = np.array([0.07, 0.10, 0.13])
        frontier = efficient_frontier(means, covariance, targets)
        np.testing.assert_allclose(frontier.weights @ means, targets, atol=1e-8)
        np.testing.assert_allclose(np.sum(frontier.weights, axis=1), 1.0, atol=1e-8)
        self.assertTrue(np.all(frontier.volatilities > 0.0))

    def test_incompatible_bounds_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            minimum_variance(np.eye(2), bounds=[(0.6, 1.0), (0.6, 1.0)])

    def test_long_only_applies_when_custom_lower_bound_is_none(self) -> None:
        result = minimum_variance([[1.0, 0.0], [0.0, 4.0]], bounds=[(None, 1.0), (None, 1.0)])
        self.assertTrue(np.all(result.weights >= -1e-12))


if __name__ == "__main__":
    unittest.main()

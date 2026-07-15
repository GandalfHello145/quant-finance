"""Tests for loss-based risk, volatility models, scenarios, and validation."""

from __future__ import annotations

import unittest

import numpy as np
from qf_lab.risk import (
    ewma_variance_path,
    garch11_filter,
    gaussian_var_es,
    historical_expected_shortfall,
    historical_var,
    monte_carlo_portfolio_risk,
    portfolio_gaussian_var_es,
    scenario_analysis,
    var_backtest,
)
from scipy import stats


class TailRiskTests(unittest.TestCase):
    def test_historical_es_uses_fractional_quantile_mass(self) -> None:
        losses = np.array([0.0, 1.0, 2.0, 3.0])
        self.assertEqual(historical_var(losses, confidence=0.5), 1.0)
        self.assertEqual(historical_expected_shortfall(losses, confidence=0.5), 2.5)
        # At q=0.625 the upper tail has mass 1.5/4: max plus half of second max.
        self.assertAlmostEqual(
            historical_expected_shortfall(losses, confidence=0.625),
            (3.0 + 0.5 * 2.0) / 1.5,
        )

    def test_gaussian_formulas(self) -> None:
        confidence = 0.975
        result = gaussian_var_es(0.1, 2.0, confidence=confidence)
        z = stats.norm.ppf(confidence)
        self.assertAlmostEqual(result.var, 0.1 + 2.0 * z)
        self.assertAlmostEqual(result.es, 0.1 + 2.0 * stats.norm.pdf(z) / (1.0 - confidence))
        self.assertGreater(result.es, result.var)

    def test_portfolio_loss_sign_convention(self) -> None:
        result = portfolio_gaussian_var_es(
            [1.0], [0.02], [[0.01]], confidence=0.95, portfolio_value=100.0
        )
        self.assertAlmostEqual(result.loss_mean, -2.0)
        self.assertAlmostEqual(result.loss_volatility, 10.0)


class VolatilityTests(unittest.TestCase):
    def test_ewma_path_is_causal_and_matches_recursion(self) -> None:
        path = ewma_variance_path([1.0, 2.0, 3.0], decay=0.5, initial_variance=4.0)
        np.testing.assert_allclose(path, [4.0, 2.5, 3.25])

    def test_garch_filter_matches_hand_recursion(self) -> None:
        variance = garch11_filter(
            [0.10, -0.20, 0.05],
            omega=0.01,
            alpha=0.10,
            beta=0.80,
            initial_variance=0.04,
        )
        expected_one = 0.01 + 0.10 * 0.10**2 + 0.80 * 0.04
        expected_two = 0.01 + 0.10 * (-0.20) ** 2 + 0.80 * expected_one
        np.testing.assert_allclose(variance, [0.04, expected_one, expected_two])

    def test_nonstationary_garch_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            garch11_filter([0.0, 0.1], omega=0.01, alpha=0.4, beta=0.6)


class BacktestAndSimulationTests(unittest.TestCase):
    def test_var_backtest_counts_strict_violations(self) -> None:
        result = var_backtest([0.0, 1.0, 2.0, 3.0], [1.0, 1.0, 2.0, 2.0], confidence=0.75)
        self.assertEqual(result.violations, 1)
        self.assertEqual(result.expected_violations, 1.0)
        self.assertAlmostEqual(result.violation_rate, 0.25)
        self.assertAlmostEqual(result.kupiec.statistic, 0.0)

    def test_scenario_loss_is_negative_profit_and_loss(self) -> None:
        result = scenario_analysis(
            [0.6, 0.4], [[-0.10, -0.20], [0.05, -0.01]], portfolio_value=100.0
        )
        np.testing.assert_allclose(result.portfolio_returns, [-0.14, 0.026])
        np.testing.assert_allclose(result.losses, [14.0, -2.6])

    def test_monte_carlo_converges_to_gaussian_result(self) -> None:
        analytic = portfolio_gaussian_var_es(
            [0.5, 0.5], [0.0, 0.0], [[0.04, 0.0], [0.0, 0.04]], confidence=0.95
        )
        simulation = monte_carlo_portfolio_risk(
            [0.5, 0.5],
            [0.0, 0.0],
            [[0.04, 0.0], [0.0, 0.04]],
            simulations=50_000,
            confidence=0.95,
            rng=np.random.default_rng(12345),
        )
        self.assertAlmostEqual(simulation.risk.var, analytic.var, delta=0.01)
        self.assertAlmostEqual(simulation.risk.es, analytic.es, delta=0.01)

    def test_student_t_monte_carlo_is_reproducible_and_heavy_tailed(self) -> None:
        normal = monte_carlo_portfolio_risk(
            [1.0],
            [0.0],
            [[0.01]],
            simulations=30_000,
            confidence=0.99,
            rng=np.random.default_rng(91),
        )
        student = monte_carlo_portfolio_risk(
            [1.0],
            [0.0],
            [[0.01]],
            simulations=30_000,
            confidence=0.99,
            distribution="student_t",
            degrees_of_freedom=5.0,
            rng=np.random.default_rng(91),
        )
        repeated = monte_carlo_portfolio_risk(
            [1.0],
            [0.0],
            [[0.01]],
            simulations=30_000,
            confidence=0.99,
            distribution="student_t",
            degrees_of_freedom=5.0,
            rng=np.random.default_rng(91),
        )
        np.testing.assert_array_equal(student.simulated_returns, repeated.simulated_returns)
        self.assertGreater(student.risk.expected_shortfall, normal.risk.expected_shortfall)


if __name__ == "__main__":
    unittest.main()

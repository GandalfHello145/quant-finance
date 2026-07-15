"""Deterministic tests for descriptive, factor, and covariance analytics."""

from __future__ import annotations

import unittest

import numpy as np
from qf_lab.analytics import (
    annualized_return,
    annualized_volatility,
    calmar_ratio,
    descriptive_statistics,
    drawdown_series,
    estimate_covariance,
    fit_capm,
    fit_factor_model,
    information_ratio,
    maximum_drawdown,
    nearest_positive_semidefinite,
    performance_summary,
    sample_covariance,
    sharpe_ratio,
    shrink_covariance,
    sortino_ratio,
    tracking_error,
    wealth_index,
)


class PerformanceAnalyticsTests(unittest.TestCase):
    def test_wealth_and_drawdown_are_hand_computable(self) -> None:
        returns = np.array([0.10, -0.20, 0.25])
        np.testing.assert_allclose(wealth_index(returns), [1.10, 0.88, 1.10])
        np.testing.assert_allclose(drawdown_series(returns), [0.0, -0.20, 0.0])
        self.assertAlmostEqual(maximum_drawdown(returns), -0.20)

    def test_geometric_annualisation(self) -> None:
        returns = np.array([0.10, 0.10])
        self.assertAlmostEqual(annualized_return(returns, periods_per_year=2), 0.21)
        expected_volatility = np.std(returns, ddof=1) * np.sqrt(2)
        self.assertAlmostEqual(
            annualized_volatility(returns, periods_per_year=2), expected_volatility
        )

    def test_sharpe_uses_periodic_excess_returns(self) -> None:
        returns = np.array([0.01, 0.03, 0.02, 0.04])
        excess = returns - 0.005
        expected = np.sqrt(12) * np.mean(excess) / np.std(excess, ddof=1)
        self.assertAlmostEqual(
            sharpe_ratio(returns, risk_free=0.005, periods_per_year=12), expected
        )

    def test_descriptive_statistics_declares_excess_kurtosis(self) -> None:
        summary = descriptive_statistics(np.arange(1.0, 6.0))
        self.assertEqual(summary["count"], 5)
        self.assertEqual(summary["mean"], 3.0)
        self.assertIn("excess_kurtosis", summary)

    def test_summary_and_relative_performance_metrics(self) -> None:
        returns = np.array([0.02, -0.01, 0.03, -0.005, 0.015])
        benchmark = np.array([0.01, -0.005, 0.02, 0.0, 0.01])
        summary = performance_summary(returns, periods_per_year=12)
        self.assertAlmostEqual(summary.maximum_drawdown, maximum_drawdown(returns))
        self.assertAlmostEqual(summary.calmar_ratio, calmar_ratio(returns, periods_per_year=12))
        self.assertAlmostEqual(summary.sortino_ratio, sortino_ratio(returns, periods_per_year=12))
        expected_tracking_error = np.std(returns - benchmark, ddof=1) * np.sqrt(12)
        self.assertAlmostEqual(
            tracking_error(returns, benchmark, periods_per_year=12),
            expected_tracking_error,
        )
        expected_information_ratio = (
            np.mean(returns - benchmark) / np.std(returns - benchmark, ddof=1) * np.sqrt(12)
        )
        self.assertAlmostEqual(
            information_ratio(returns, benchmark, periods_per_year=12),
            expected_information_ratio,
        )


class FactorModelTests(unittest.TestCase):
    def test_capm_recovers_noise_free_alpha_and_beta(self) -> None:
        market = np.array([-0.03, -0.01, 0.00, 0.02, 0.04, 0.01, -0.02])
        risk_free = 0.001
        alpha = 0.002
        beta = 1.5
        asset = risk_free + alpha + beta * (market - risk_free)
        result = fit_capm(asset, market, risk_free=risk_free)
        self.assertAlmostEqual(result.alpha[0], alpha, places=12)
        self.assertAlmostEqual(result.betas[0, 0], beta, places=12)
        np.testing.assert_allclose(result.residuals, 0.0, atol=1e-14)

    def test_multifactor_ols_recovers_coefficients(self) -> None:
        factor_one = np.linspace(-0.04, 0.05, 12)
        factor_two = np.array([1, -1] * 6, dtype=float) * 0.02
        factors = np.column_stack((factor_one, factor_two))
        asset_one = 0.001 + factors @ np.array([0.7, -0.3])
        asset_two = -0.002 + factors @ np.array([1.2, 0.8])
        result = fit_factor_model(np.column_stack((asset_one, asset_two)), factors)
        np.testing.assert_allclose(result.alpha, [0.001, -0.002], atol=1e-12)
        np.testing.assert_allclose(result.betas, [[0.7, 1.2], [-0.3, 0.8]], atol=1e-12)

    def test_rank_deficient_factor_design_is_rejected(self) -> None:
        factor = np.arange(10.0)
        with self.assertRaises(ValueError):
            fit_factor_model(factor, np.column_stack((factor, 2.0 * factor)))


class CovarianceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.returns = np.array([[0.01, 0.03], [0.02, -0.01], [-0.01, 0.02], [0.04, 0.01]])

    def test_sample_covariance_matches_numpy(self) -> None:
        np.testing.assert_allclose(
            sample_covariance(self.returns), np.cov(self.returns, rowvar=False, ddof=1)
        )

    def test_shrinkage_endpoints(self) -> None:
        sample = sample_covariance(self.returns)
        np.testing.assert_allclose(shrink_covariance(self.returns, shrinkage=0.0), sample)
        diagonal = shrink_covariance(self.returns, shrinkage=1.0)
        np.testing.assert_allclose(diagonal, np.diag(np.diag(sample)))

    def test_ledoit_wolf_is_symmetric_psd(self) -> None:
        estimate = estimate_covariance(self.returns, method="ledoit_wolf")
        np.testing.assert_allclose(estimate.matrix, estimate.matrix.T)
        self.assertGreaterEqual(np.min(np.linalg.eigvalsh(estimate.matrix)), -1e-12)
        self.assertTrue(estimate.is_positive_semidefinite)

    def test_all_covariance_estimators_and_psd_repair(self) -> None:
        for method in ("sample", "ewma", "ledoit_wolf", "oas"):
            estimate = estimate_covariance(self.returns, method=method)
            self.assertEqual(estimate.matrix.shape, (2, 2))
            self.assertTrue(estimate.is_positive_semidefinite)
        for method in ("diagonal_shrinkage", "constant_correlation"):
            estimate = estimate_covariance(self.returns, method=method, shrinkage=0.35)
            self.assertAlmostEqual(estimate.shrinkage or 0.0, 0.35)
        indefinite = np.array([[1.0, 2.0], [2.0, 1.0]])
        repaired = nearest_positive_semidefinite(indefinite, minimum_eigenvalue=1e-8)
        self.assertGreaterEqual(np.linalg.eigvalsh(repaired).min(), 1e-8 - 1e-12)

    def test_requested_eigenvalue_floor_repairs_constant_asset(self) -> None:
        values = np.column_stack((np.linspace(-0.02, 0.03, 20), np.zeros(20)))
        estimate = estimate_covariance(
            values,
            method="sample",
            minimum_eigenvalue=1e-12,
        )
        self.assertTrue(estimate.repaired)
        self.assertGreaterEqual(np.linalg.eigvalsh(estimate.matrix).min(), 1e-12 - 1e-15)


if __name__ == "__main__":
    unittest.main()

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from qf_lab.config import config_from_mapping
from qf_lab.pipelines import run_research_pipeline
from qf_lab.pipelines.research import (
    _cap_long_only,
    _causal_portfolio_targets,
    _model_study,
    _prediction_targets,
    _run_backtests,
)


class ResearchPipelineTests(unittest.TestCase):
    def test_long_only_cap_projection_is_exact(self) -> None:
        projected = _cap_long_only(np.array([0.99, 0.005, 0.003, 0.002]), 0.26)
        self.assertAlmostEqual(float(projected.sum()), 1.0)
        self.assertLessEqual(float(projected.max()), 0.26 + 1e-12)

    def test_offline_pipeline_produces_complete_auditable_bundle(self) -> None:
        with TemporaryDirectory() as directory:
            config = config_from_mapping(
                {
                    "project": {
                        "seed": 123,
                        "offline": True,
                        "output_dir": directory,
                    },
                    "data": {
                        "source": "synthetic",
                        "symbols": ["A", "B", "C"],
                        "synthetic_observations": 330,
                    },
                    "features": {
                        "lags": [1, 2, 5],
                        "volatility_windows": [10, 21],
                        "momentum_windows": [5, 21],
                        "forecast_horizon": 1,
                    },
                    "risk": {"monte_carlo_paths": 1000},
                    "portfolio": {"method": "risk_parity", "max_weight": 0.70},
                    "model": {
                        "models": ["naive", "ridge", "random_forest"],
                        "minimum_train_size": 100,
                        "test_size": 40,
                        "step_size": 40,
                        "random_forest_estimators": 8,
                    },
                    "backtest": {"rebalance_frequency": 21},
                }
            )
            run = run_research_pipeline(config, project_root=Path.cwd())

            required = {
                "artifact_index.json",
                "backtest_metrics.json",
                "configuration.json",
                "equity_curves.csv",
                "model_comparison.csv",
                "portfolio_weights.csv",
                "report.md",
                "risk_metrics.csv",
                "run_manifest.json",
                "strategic_portfolio_targets.csv",
                "walk_forward_predictions.csv",
            }
            self.assertTrue(
                required.issubset(
                    {path.name for path in run.output_directory.iterdir() if path.is_file()}
                )
            )
            self.assertAlmostEqual(float(run.portfolio_weights.sum()), 1.0, places=10)
            self.assertTrue(np.isfinite(run.portfolio_weights.to_numpy()).all())
            self.assertEqual(
                set(run.model_comparison["model"]),
                {"naive", "ridge", "random_forest"},
            )
            self.assertIn("walk_forward_model", run.backtests)
            selected = run.model_comparison.loc[
                run.model_comparison["selected_for_backtest"].eq(True), "model"
            ]
            self.assertEqual(selected.tolist(), ["ridge"])
            self.assertGreater(run.report_path.stat().st_size, 4000)
            self.assertEqual(len(run.run_id), 12)
            monte_carlo = run.risk_metrics.loc[
                run.risk_metrics["method"].eq("monte_carlo_normal")
            ].sort_values("confidence")
            self.assertEqual(monte_carlo["loss_mean"].nunique(), 1)
            self.assertTrue(monte_carlo["value_at_risk"].is_monotonic_increasing)
            self.assertTrue(monte_carlo["expected_shortfall"].is_monotonic_increasing)

    def test_expanding_portfolio_targets_are_prefix_invariant(self) -> None:
        index = pd.date_range("2020-01-01", periods=60, freq="D")
        first = np.linspace(-0.02, 0.03, len(index))
        second = 0.01 * np.sin(np.arange(len(index)))
        returns = pd.DataFrame({"A": first, "B": second}, index=index)
        config = config_from_mapping(
            {
                "portfolio": {
                    "method": "inverse_volatility",
                    "minimum_history": 20,
                    "max_weight": 0.8,
                },
                "backtest": {"rebalance_frequency": 5},
            }
        )
        baseline = _causal_portfolio_targets(config, returns)
        changed = returns.copy()
        changed.iloc[40:] *= 100.0
        rerun = _causal_portfolio_targets(config, changed)
        pd.testing.assert_frame_equal(baseline.iloc[:40], rerun.iloc[:40])
        self.assertEqual(baseline.dropna().index[0], index[19])

    def test_classification_probability_is_centered_before_signal(self) -> None:
        index = pd.date_range("2024-01-01", periods=3, freq="D")
        returns = pd.DataFrame({"A": np.zeros(3), "B": np.zeros(3)}, index=index)
        predictions = pd.DataFrame({"prediction": [0.2, 0.5, 0.8]}, index=index)
        targets = _prediction_targets(returns, predictions, task="classification")
        assert targets is not None
        np.testing.assert_allclose(targets["A"], [-1.0, 0.0, 1.0])

    def test_classification_ridge_configuration_runs_logistic_model(self) -> None:
        index = pd.date_range("2020-01-01", periods=220, freq="D")
        log_returns = 0.012 * np.sin(np.arange(len(index)) / 3.0)
        prices = pd.DataFrame({"A": 100.0 * np.exp(np.cumsum(log_returns))}, index=index)
        config = config_from_mapping(
            {
                "features": {
                    "lags": [1, 2, 5],
                    "volatility_windows": [5, 10],
                    "momentum_windows": [5, 10],
                },
                "model": {
                    "task": "classification",
                    "models": ["naive", "ridge"],
                    "backtest_model": "ridge",
                    "minimum_train_size": 60,
                    "test_size": 20,
                    "step_size": 20,
                },
            }
        )
        comparison, predictions, selected = _model_study(config, prices)
        self.assertEqual(set(comparison["status"]), {"completed"})
        self.assertIsNotNone(selected)
        self.assertTrue(predictions["prediction"].between(0.0, 1.0).all())

    def test_multi_period_forecast_is_not_mapped_to_daily_pnl(self) -> None:
        index = pd.date_range("2024-01-01", periods=40, freq="D")
        returns = pd.DataFrame(
            {"A": np.linspace(-0.01, 0.02, 40), "B": np.linspace(0.01, -0.005, 40)},
            index=index,
        )
        prices = 100.0 * (1.0 + returns).cumprod()
        predictions = pd.DataFrame({"A__prediction": np.ones(40)}, index=index)
        config = config_from_mapping(
            {
                "features": {"forecast_horizon": 5},
                "portfolio": {
                    "method": "equal_weight",
                    "minimum_history": 10,
                    "max_weight": 0.8,
                },
                "backtest": {"rebalance_frequency": 5},
            }
        )
        results, _, model_targets = _run_backtests(config, prices, returns, predictions)
        self.assertNotIn("walk_forward_model", results)
        self.assertIsNone(model_targets)


if __name__ == "__main__":
    unittest.main()

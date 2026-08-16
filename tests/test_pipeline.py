import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from qf_lab.backtesting import LinearCostModel, VectorizedBacktester
from qf_lab.config import ConfigurationError, config_from_mapping
from qf_lab.pipelines import run_research_pipeline
from qf_lab.pipelines.research import (
    _backtest_comparison_window,
    _backtest_summary_for_window,
    _cap_long_only,
    _causal_portfolio_targets,
    _factor_table,
    _model_study,
    _portfolio,
    _prediction_targets,
    _publish_staged_directory,
    _run_backtests,
    _strategy_family_inference,
)
from qf_lab.reproducibility import file_sha256


def _write_test_artifact_bundle(
    directory: Path,
    *,
    destination: Path,
    run_id: str = "run-id",
    payload: str = "payload",
    configuration_hash: str = "configuration",
) -> None:
    directory.mkdir()
    payload_path = directory / "payload.txt"
    payload_path.write_text(payload, encoding="utf-8")
    manifest_path = directory / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "artifact_directory": str(destination.resolve()),
                "seed": 7,
                "configuration_hash": configuration_hash,
                "data_hash": "data",
                "source_hash": "source",
                "python_version": "3.11",
                "platform": "test",
                "package_versions": {"numpy": "test"},
            }
        ),
        encoding="utf-8",
    )
    checksums = {
        "payload.txt": file_sha256(payload_path),
        "run_manifest.json": file_sha256(manifest_path),
    }
    (directory / "artifact_index.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "hash_algorithm": "sha256",
                "files": ["artifact_index.json", *sorted(checksums)],
                "checksums": checksums,
            }
        ),
        encoding="utf-8",
    )


class ResearchPipelineTests(unittest.TestCase):
    def test_completed_run_directory_is_immutable_on_identical_publish(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "run-id"
            _write_test_artifact_bundle(
                destination,
                destination=destination,
                payload="verified old bundle",
            )
            staging = root / ".run-id.staging"
            _write_test_artifact_bundle(
                staging,
                destination=destination,
                payload="verified old bundle",
            )

            _publish_staged_directory(staging, destination)

            self.assertEqual(
                (destination / "payload.txt").read_text(encoding="utf-8"),
                "verified old bundle",
            )
            self.assertFalse(staging.exists())

    def test_existing_run_with_divergent_payload_is_rejected(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "run-id"
            _write_test_artifact_bundle(
                destination,
                destination=destination,
                payload="first result",
            )
            staging = root / ".run-id.staging"
            _write_test_artifact_bundle(
                staging,
                destination=destination,
                payload="different result",
            )

            with self.assertRaisesRegex(ConfigurationError, "payload conflicts"):
                _publish_staged_directory(staging, destination)

            self.assertEqual(
                (destination / "payload.txt").read_text(encoding="utf-8"),
                "first result",
            )
            self.assertTrue(staging.is_dir())

    def test_existing_run_with_conflicting_provenance_is_rejected(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "run-id"
            _write_test_artifact_bundle(destination, destination=destination)
            staging = root / ".run-id.staging"
            _write_test_artifact_bundle(
                staging,
                destination=destination,
                configuration_hash="different-configuration",
            )

            with self.assertRaisesRegex(ConfigurationError, "provenance conflicts"):
                _publish_staged_directory(staging, destination)

            self.assertTrue(destination.is_dir())
            self.assertTrue(staging.is_dir())

    def test_invalid_existing_run_is_not_overwritten(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "run-id"
            destination.mkdir()
            (destination / "partial.txt").write_text("partial", encoding="utf-8")
            staging = root / ".run-id.staging"
            _write_test_artifact_bundle(staging, destination=destination, payload="new payload")

            with self.assertRaisesRegex(ConfigurationError, "not a completed indexed bundle"):
                _publish_staged_directory(staging, destination)

            self.assertTrue((destination / "partial.txt").is_file())
            self.assertTrue(staging.is_dir())

    def test_inference_can_be_disabled_without_partial_results(self) -> None:
        config = config_from_mapping({"inference": {"enabled": False}})
        returns = pd.DataFrame({"buy_and_hold": [0.01, -0.01], "candidate": [0.02, -0.01]})
        intervals, differentials, result = _strategy_family_inference(config, returns)
        self.assertTrue(intervals.empty)
        self.assertTrue(differentials.empty)
        self.assertEqual(result, {"enabled": False})

    def test_common_window_uses_latest_executable_strategy_inception(self) -> None:
        index = pd.date_range("2024-01-01", periods=8, freq="D")
        returns = pd.DataFrame({"A": np.linspace(-0.01, 0.02, 8)}, index=index)
        early_targets = pd.DataFrame({"A": 1.0}, index=index)
        late_targets = pd.DataFrame(np.nan, index=index, columns=["A"])
        late_targets.loc[index[4] :, "A"] = 1.0
        engine = VectorizedBacktester(signal_lag=1)
        backtests = {
            "early": engine.run(returns, early_targets),
            "late": engine.run(returns, late_targets),
        }
        summaries, common_returns, metadata = _backtest_comparison_window(
            backtests,
            strategy_inceptions={"early": index[1], "late": index[5]},
            annual_risk_free_rate=0.0,
        )
        self.assertEqual(common_returns.index[0], index[5])
        self.assertEqual(metadata["common_start"], str(index[5]))
        expected = float(np.prod(1.0 + backtests["early"].net_returns.loc[index[5] :]) - 1.0)
        self.assertAlmostEqual(summaries["early"]["total_return"], expected)

    def test_common_window_currency_cost_is_rebased_consistently(self) -> None:
        index = pd.date_range("2024-01-01", periods=4, freq="D")
        returns = pd.DataFrame({"A": [0.0, 1.0, 0.0, 0.0]}, index=index)
        targets = pd.DataFrame({"A": [1.0, 0.0, 0.0, 0.0]}, index=index)
        result = VectorizedBacktester(
            signal_lag=1,
            cost_model=LinearCostModel(transaction_cost_bps=100.0),
        ).run(returns, targets)
        summary = _backtest_summary_for_window(
            result,
            start=index[2],
            end=index[3],
            annual_risk_free_rate=0.0,
        )
        self.assertAlmostEqual(summary["total_cost"], 1_000.0)
        self.assertGreater(float(result.costs.loc[index[2], "total"]), summary["total_cost"])
        self.assertAlmostEqual(summary["terminal_equity"], 99_000.0)

    def test_binding_risk_parity_cap_is_disclosed_with_residual(self) -> None:
        rng = np.random.default_rng(11)
        returns = pd.DataFrame(
            {
                "LOW_VOL": rng.normal(0.0, 0.002, 400),
                "MID_VOL": rng.normal(0.0, 0.01, 400),
                "HIGH_VOL": rng.normal(0.0, 0.03, 400),
            }
        )
        config = config_from_mapping(
            {
                "portfolio": {
                    "method": "risk_parity",
                    "max_weight": 0.40,
                    "covariance_method": "sample",
                }
            }
        )
        weights, metadata, _, _ = _portfolio(config, returns)
        self.assertEqual(metadata["method"], "risk_parity_capped_heuristic")
        self.assertTrue(metadata["max_weight_cap_bound"])
        self.assertLessEqual(float(weights.max()), 0.40 + 1e-12)
        self.assertGreater(metadata["maximum_absolute_risk_budget_residual"], 0.0)

    def test_factor_proxy_excludes_the_response_asset(self) -> None:
        index = pd.date_range("2024-01-01", periods=30, freq="D")
        returns = pd.DataFrame(
            {
                "A": np.linspace(-0.02, 0.03, 30),
                "B": np.sin(np.arange(30)) * 0.01,
                "C": np.cos(np.arange(30)) * 0.015,
            },
            index=index,
        )
        table = _factor_table(returns, config_from_mapping({}))
        for row in table.itertuples(index=False):
            self.assertNotIn(row.asset, row.factor_members.split(","))
            self.assertEqual(
                row.factor_definition,
                "leave_one_out_equal_weight_universe_proxy",
            )

    def test_single_asset_factor_proxy_is_reported_unavailable(self) -> None:
        returns = pd.DataFrame({"A": np.linspace(-0.01, 0.01, 20)})
        table = _factor_table(returns, config_from_mapping({}))
        self.assertEqual(table.loc[0, "factor_definition"], "unavailable_single_asset_universe")
        self.assertTrue(np.isnan(table.loc[0, "beta"]))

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
                    "inference": {
                        "bootstrap_samples": 100,
                        "expected_block_length": 5,
                    },
                }
            )
            run = run_research_pipeline(config, project_root=Path.cwd())

            required = {
                "artifact_index.json",
                "backtest_metrics.json",
                "backtest_common_metrics.json",
                "comparison_window.json",
                "configuration.json",
                "equity_curves.csv",
                "model_comparison.csv",
                "performance_inference.csv",
                "portfolio_weights.csv",
                "report.md",
                "risk_metrics.csv",
                "run_manifest.json",
                "reality_check.json",
                "strategic_portfolio_targets.csv",
                "strategy_returns_common.csv",
                "strategy_return_differentials.csv",
                "walk_forward_predictions.csv",
            }
            self.assertTrue(
                required.issubset(
                    {path.name for path in run.output_directory.iterdir() if path.is_file()}
                )
            )
            artifact_index = json.loads(
                (run.output_directory / "artifact_index.json").read_text(encoding="utf-8")
            )
            self.assertEqual(artifact_index["hash_algorithm"], "sha256")
            for relative, expected in artifact_index["checksums"].items():
                self.assertEqual(file_sha256(run.output_directory / relative), expected)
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

    def test_model_liquidates_when_no_out_of_sample_forecast_exists(self) -> None:
        index = pd.date_range("2024-01-01", periods=7, freq="D")
        returns = pd.DataFrame({"A": np.zeros(7), "B": np.zeros(7)}, index=index)
        predictions = pd.DataFrame(
            {"A__prediction": [0.01, 0.02]},
            index=index[2:4],
        )
        targets = _prediction_targets(returns, predictions)
        assert targets is not None
        result = VectorizedBacktester(signal_lag=1).run(returns, targets)
        exposure = result.executed_weights.abs().sum(axis=1)
        self.assertEqual(exposure[exposure > 0.0].index.tolist(), index[3:5].tolist())
        self.assertEqual(float(exposure.iloc[-1]), 0.0)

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

    def test_model_target_symbol_is_explicit_and_validated(self) -> None:
        index = pd.date_range("2020-01-01", periods=220, freq="D")
        prices = pd.DataFrame(
            {
                "A": 100.0 * np.exp(np.cumsum(0.01 * np.sin(np.arange(220)))),
                "B": 100.0 * np.exp(np.cumsum(0.01 * np.cos(np.arange(220)))),
            },
            index=index,
        )
        config = config_from_mapping(
            {
                "features": {
                    "lags": [1, 2],
                    "volatility_windows": [5],
                    "momentum_windows": [5],
                },
                "model": {
                    "target_symbol": "B",
                    "models": ["naive"],
                    "backtest_model": "naive",
                    "minimum_train_size": 60,
                    "test_size": 20,
                    "step_size": 20,
                },
            }
        )
        comparison, _, selected = _model_study(config, prices)
        self.assertEqual(comparison.loc[0, "target_symbol"], "B")
        assert selected is not None
        self.assertEqual(selected.columns.tolist(), ["B__prediction"])

        invalid = config_from_mapping(
            {
                "model": {
                    "target_symbol": "MISSING",
                    "models": ["naive"],
                    "backtest_model": "naive",
                }
            }
        )
        with self.assertRaisesRegex(ConfigurationError, "not present"):
            _model_study(invalid, prices)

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
        results, _, model_targets, _ = _run_backtests(config, prices, returns, predictions)
        self.assertNotIn("walk_forward_model", results)
        self.assertIsNone(model_targets)


if __name__ == "__main__":
    unittest.main()

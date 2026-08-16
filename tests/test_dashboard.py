import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from qf_lab.dashboard import (
    RunDescriptor,
    _prepare_interval_plot,
    can_render_analysis,
    compute_drawdowns,
    discover_artifact_runs,
    load_artifact_run,
    normalize_paths,
    redact_sensitive_values,
    render_dashboard,
    rolling_annualized_volatility,
)


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def _make_run(root: Path, run_id: str = "abc123") -> Path:
    run = root / run_id
    run.mkdir()
    manifest = {
        "run_id": run_id,
        "created_at_utc": "2026-08-16T12:00:00+00:00",
        "seed": 17,
        "data_hash": "data-sha256",
        "source_hash": "source-sha256",
        "leakage_controls": ["chronological walk-forward splits"],
    }
    configuration = {
        "features": {"periods_per_year": 365},
        "data": {"source": "synthetic", "symbols": ["A", "B"]},
    }
    files = [
        "artifact_index.json",
        "configuration.json",
        "equity_curves.csv",
        "run_manifest.json",
        "strategy_returns.csv",
    ]
    _write_json(run / "run_manifest.json", manifest)
    _write_json(run / "configuration.json", configuration)
    _write_json(run / "artifact_index.json", {"run_id": run_id, "files": files})
    (run / "equity_curves.csv").write_text(
        "date,buy_and_hold,trend\n"
        "2026-01-01,100,100\n"
        "2026-01-02,110,98\n"
        "2026-01-03,88,101\n",
        encoding="utf-8",
    )
    (run / "strategy_returns.csv").write_text(
        "date,buy_and_hold,trend\n"
        "2026-01-01,0.01,-0.01\n"
        "2026-01-02,0.10,-0.02\n"
        "2026-01-03,-0.20,0.0306122449\n",
        encoding="utf-8",
    )
    return run


class DashboardArtifactTests(unittest.TestCase):
    def test_loader_builds_view_model_from_valid_run(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            run_directory = _make_run(root)
            run = load_artifact_run(run_directory, artifact_root=root)

        self.assertEqual(run.run_id, "abc123")
        self.assertEqual(run.periods_per_year, 365)
        self.assertEqual(run.strategy_names, ("buy_and_hold", "trend"))
        self.assertEqual(
            run.date_bounds,
            (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-03")),
        )
        self.assertIn("artifact_index.json", run.declared_files)
        self.assertIn("equity_curves", run.tables)
        self.assertEqual(run.error_count, 0)
        self.assertTrue(run.is_usable)
        self.assertTrue(can_render_analysis(run))

    def test_missing_run_returns_diagnostic_instead_of_raising(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            run = load_artifact_run("does-not-exist", artifact_root=root)

        self.assertFalse(run.is_usable)
        self.assertEqual(run.error_count, 1)
        self.assertEqual(run.issues[0].code, "run_not_found")

    def test_loader_rejects_path_outside_artifact_root(self) -> None:
        with TemporaryDirectory() as directory, TemporaryDirectory() as outside:
            root = Path(directory)
            run = load_artifact_run(Path(outside), artifact_root=root)

        self.assertEqual(run.error_count, 1)
        self.assertEqual(run.issues[0].code, "run_outside_root")
        self.assertFalse(run.tables)

    def test_invalid_json_and_csv_are_reported_nonfatally(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            run_directory = root / "broken"
            run_directory.mkdir()
            (run_directory / "run_manifest.json").write_text("{not-json", encoding="utf-8")
            (run_directory / "equity_curves.csv").write_text(
                'date,value\n2026-01-01,"unterminated\n', encoding="utf-8"
            )
            run = load_artifact_run(run_directory, artifact_root=root)

        codes = {issue.code for issue in run.issues}
        self.assertIn("invalid_json", codes)
        self.assertIn("invalid_csv", codes)
        self.assertNotIn("equity_curves", run.tables)

    def test_artifact_index_does_not_allow_parent_traversal(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            run_directory = _make_run(root)
            _write_json(
                run_directory / "artifact_index.json",
                {"run_id": "abc123", "files": ["artifact_index.json", "../secret.txt"]},
            )
            run = load_artifact_run(run_directory, artifact_root=root)

        self.assertNotIn("../secret.txt", run.declared_files)
        self.assertIn("unsafe_index_entry", {issue.code for issue in run.issues})

    def test_checksum_mismatch_makes_run_unusable(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            run_directory = _make_run(root)
            index_path = run_directory / "artifact_index.json"
            index = json.loads(index_path.read_text(encoding="utf-8"))
            payloads = set(index["files"]) - {"artifact_index.json"}
            index["hash_algorithm"] = "sha256"
            index["checksums"] = {
                relative: hashlib.sha256((run_directory / relative).read_bytes()).hexdigest()
                for relative in payloads
            }
            _write_json(index_path, index)
            (run_directory / "strategy_returns.csv").write_text("tampered\n", encoding="utf-8")
            run = load_artifact_run(run_directory, artifact_root=root)

        self.assertIn("checksum_mismatch", {issue.code for issue in run.issues})
        self.assertFalse(run.is_usable)
        self.assertFalse(can_render_analysis(run))

    def test_missing_checksummed_payload_makes_run_unusable(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            run_directory = _make_run(root)
            index_path = run_directory / "artifact_index.json"
            index = json.loads(index_path.read_text(encoding="utf-8"))
            payloads = set(index["files"]) - {"artifact_index.json"}
            index["hash_algorithm"] = "sha256"
            index["checksums"] = {
                relative: hashlib.sha256((run_directory / relative).read_bytes()).hexdigest()
                for relative in payloads
            }
            _write_json(index_path, index)
            (run_directory / "strategy_returns.csv").unlink()
            run = load_artifact_run(run_directory, artifact_root=root)

        self.assertIn("checksum_payload_missing", {issue.code for issue in run.issues})
        self.assertFalse(run.is_usable)

    def test_recognized_unindexed_payload_makes_run_unusable(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            run_directory = _make_run(root)
            _write_json(run_directory / "reality_check.json", {"p_value": 0.01})
            run = load_artifact_run(run_directory, artifact_root=root)

        self.assertIn("unindexed_recognized_artifact", {issue.code for issue in run.issues})
        self.assertFalse(can_render_analysis(run))

    def test_render_dashboard_stops_before_tabs_for_unusable_run(self) -> None:
        class FakeSidebar:
            def __init__(self, root: Path) -> None:
                self.root = root

            def text_input(self, _label: str, *, value: str) -> str:
                return str(self.root)

            def selectbox(self, _label: str, *, options: object, format_func: object) -> object:
                del format_func
                return next(iter(options))  # type: ignore[arg-type]

            def caption(self, _value: str) -> None:
                return None

        class FakeStreamlit:
            def __init__(self, root: Path) -> None:
                self.sidebar = FakeSidebar(root)
                self.errors: list[str] = []

            def set_page_config(self, **_kwargs: object) -> None:
                return None

            def title(self, _value: str) -> None:
                return None

            def caption(self, _value: str) -> None:
                return None

            def info(self, _value: str) -> None:
                return None

            def error(self, value: str) -> None:
                self.errors.append(value)

            def tabs(self, _labels: object) -> object:
                raise AssertionError("analysis tabs must not be created for an unusable run")

        with TemporaryDirectory() as directory:
            root = Path(directory)
            run_directory = _make_run(root)
            index_path = run_directory / "artifact_index.json"
            index = json.loads(index_path.read_text(encoding="utf-8"))
            payloads = set(index["files"]) - {"artifact_index.json"}
            index["hash_algorithm"] = "sha256"
            index["checksums"] = {
                relative: hashlib.sha256((run_directory / relative).read_bytes()).hexdigest()
                for relative in payloads
            }
            _write_json(index_path, index)
            (run_directory / "strategy_returns.csv").write_text("tampered\n", encoding="utf-8")
            run = load_artifact_run(run_directory, artifact_root=root)
            descriptor = RunDescriptor(run_directory, run.run_id, None, True)
            fake_st = FakeStreamlit(root)
            with (
                patch(
                    "qf_lab.dashboard._dashboard_dependencies",
                    return_value=(fake_st, object(), object()),
                ),
                patch("qf_lab.dashboard.discover_artifact_runs", return_value=(descriptor,)),
                patch("qf_lab.dashboard.load_artifact_run", return_value=run),
                patch("qf_lab.dashboard._show_issues") as show_issues,
            ):
                render_dashboard(root)

        self.assertTrue(fake_st.errors)
        show_issues.assert_called_once_with(fake_st, run)

    def test_symlinked_artifact_is_not_read(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            run_directory = _make_run(root)
            target = root / "external.json"
            _write_json(target, {"features": {"periods_per_year": 999}})
            (run_directory / "configuration.json").unlink()
            try:
                (run_directory / "configuration.json").symlink_to(target)
            except OSError:
                self.skipTest("Symbolic links are unavailable on this platform")
            run = load_artifact_run(run_directory, artifact_root=root)

        self.assertNotIn("configuration", run.documents)
        self.assertIn("symlink_file", {issue.code for issue in run.issues})

    def test_symlink_loop_in_run_path_returns_diagnostic(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            loop = root / "loop"
            try:
                loop.symlink_to(loop)
            except OSError:
                self.skipTest("Symbolic links are unavailable on this platform")
            run = load_artifact_run(loop, artifact_root=root)

        self.assertEqual(run.issues[0].code, "run_resolution_failed")
        self.assertFalse(can_render_analysis(run))

    def test_discovery_orders_runs_by_recorded_timestamp(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first = _make_run(root, "first")
            second = _make_run(root, "second")
            first_manifest = json.loads((first / "run_manifest.json").read_text(encoding="utf-8"))
            second_manifest = json.loads((second / "run_manifest.json").read_text(encoding="utf-8"))
            first_manifest["created_at_utc"] = "2026-01-01T00:00:00+00:00"
            second_manifest["created_at_utc"] = "2026-08-01T00:00:00+00:00"
            _write_json(first / "run_manifest.json", first_manifest)
            _write_json(second / "run_manifest.json", second_manifest)
            descriptors = discover_artifact_runs(root)

        self.assertEqual([item.run_id for item in descriptors], ["second", "first"])

    def test_discovery_ignores_atomic_publish_staging_directories(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _make_run(root, "published")
            _make_run(root, ".published.staging-partial")
            descriptors = discover_artifact_runs(root)

        self.assertEqual([item.run_id for item in descriptors], ["published"])

    def test_pure_transformations_are_numerically_correct(self) -> None:
        frame = pd.DataFrame(
            {"strategy": [100.0, 110.0, 88.0, 121.0]},
            index=pd.date_range("2026-01-01", periods=4),
        )
        normalized = normalize_paths(frame)
        drawdowns = compute_drawdowns(frame)

        pd.testing.assert_series_equal(
            normalized["strategy"],
            pd.Series([1.0, 1.1, 0.88, 1.21], index=frame.index, name="strategy"),
        )
        pd.testing.assert_series_equal(
            drawdowns["strategy"],
            pd.Series([0.0, 0.0, -0.2, 0.0], index=frame.index, name="strategy"),
        )

    def test_rolling_volatility_uses_only_trailing_values(self) -> None:
        baseline = pd.DataFrame({"x": [0.01, -0.02, 0.03, 0.04, -0.01]})
        changed = baseline.copy()
        changed.loc[4, "x"] = 100.0
        first = rolling_annualized_volatility(baseline, window=3, periods_per_year=252)
        second = rolling_annualized_volatility(changed, window=3, periods_per_year=252)

        pd.testing.assert_series_equal(first.loc[:3, "x"], second.loc[:3, "x"])
        self.assertTrue(first.loc[:1, "x"].isna().all())

    def test_interval_plot_errors_are_finite_and_nonnegative(self) -> None:
        intervals = pd.DataFrame(
            {
                "strategy": ["below", "above", "reversed", "missing"],
                "estimate": [0.0, 3.0, 1.0, float("nan")],
                "ci_lower": [1.0, 1.0, 2.0, 0.0],
                "ci_upper": [2.0, 2.0, 1.0, 1.0],
            }
        )
        plotted, dropped, outside = _prepare_interval_plot(intervals)

        self.assertEqual(dropped, 2)
        self.assertEqual(outside, 2)
        self.assertTrue(plotted["upper_error"].ge(0.0).all())
        self.assertTrue(plotted["lower_error"].ge(0.0).all())
        self.assertEqual(plotted.loc[plotted["strategy"].eq("below"), "lower_error"].item(), 0.0)
        self.assertEqual(plotted.loc[plotted["strategy"].eq("above"), "upper_error"].item(), 0.0)

    def test_sensitive_configuration_values_are_redacted_for_display(self) -> None:
        value = {
            "data": {"source": "csv", "api_key": "do-not-display"},
            "password_reset_days": 30,
            "ordinary": "visible",
        }
        redacted = redact_sensitive_values(value)

        self.assertEqual(redacted["data"]["api_key"], "[redacted]")
        self.assertEqual(redacted["password_reset_days"], "[redacted]")
        self.assertEqual(redacted["ordinary"], "visible")


if __name__ == "__main__":
    unittest.main()

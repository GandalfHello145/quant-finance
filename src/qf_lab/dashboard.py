"""Optional interactive explorer for durable QF Research Lab artifacts.

The artifact reader and view-model in this module depend only on the core
package dependencies.  Streamlit and Plotly are imported lazily by
``render_dashboard`` so importing :mod:`qf_lab` (or this module) never makes
the dashboard extras mandatory.

The dashboard is deliberately retrospective.  It displays persisted research
outputs and historical out-of-sample diagnostics; it does not produce live
signals, forecasts, or investment recommendations.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import pandas as pd

IssueLevel = Literal["info", "warning", "error"]

DEFAULT_MAX_FILE_BYTES = 25 * 1024 * 1024
DEFAULT_MAX_CSV_ROWS = 500_000
MAX_INDEX_ENTRIES = 2_000


@dataclass(frozen=True, slots=True)
class ArtifactIssue:
    """A non-fatal validation or loading diagnostic."""

    level: IssueLevel
    code: str
    message: str
    filename: str | None = None


@dataclass(frozen=True, slots=True)
class RunDescriptor:
    """Lightweight metadata used by the run selector."""

    directory: Path
    run_id: str
    created_at_utc: str | None
    has_manifest: bool

    @property
    def label(self) -> str:
        timestamp = f" · {self.created_at_utc}" if self.created_at_utc else ""
        state = "" if self.has_manifest else " · manifest unavailable"
        return f"{self.run_id}{timestamp}{state}"


@dataclass(frozen=True, slots=True)
class _TableSpec:
    key: str
    filename: str
    index_column: bool = False
    date_index: bool = False
    important: bool = False


_TABLE_SPECS: tuple[_TableSpec, ...] = (
    _TableSpec("prices", "prices.csv", index_column=True, date_index=True),
    _TableSpec("returns", "returns.csv", index_column=True, date_index=True),
    _TableSpec("descriptive_statistics", "descriptive_statistics.csv", index_column=True),
    _TableSpec("portfolio_weights", "portfolio_weights.csv", index_column=True),
    _TableSpec("risk_metrics", "risk_metrics.csv", important=True),
    _TableSpec("scenario_analysis", "scenario_analysis.csv"),
    _TableSpec("factor_diagnostics", "factor_diagnostics.csv"),
    _TableSpec("model_comparison", "model_comparison.csv", important=True),
    _TableSpec(
        "walk_forward_predictions",
        "walk_forward_predictions.csv",
        index_column=True,
        date_index=True,
    ),
    _TableSpec(
        "strategic_portfolio_targets",
        "strategic_portfolio_targets.csv",
        index_column=True,
        date_index=True,
    ),
    _TableSpec(
        "model_strategy_targets",
        "model_strategy_targets.csv",
        index_column=True,
        date_index=True,
    ),
    _TableSpec("efficient_frontier", "efficient_frontier.csv"),
    _TableSpec(
        "equity_curves",
        "equity_curves.csv",
        index_column=True,
        date_index=True,
        important=True,
    ),
    _TableSpec(
        "strategy_returns",
        "strategy_returns.csv",
        index_column=True,
        date_index=True,
        important=True,
    ),
    _TableSpec(
        "strategy_returns_common",
        "strategy_returns_common.csv",
        index_column=True,
        date_index=True,
    ),
    _TableSpec("performance_inference", "performance_inference.csv"),
    _TableSpec("strategy_return_differentials", "strategy_return_differentials.csv"),
)

_JSON_FILES: Mapping[str, str] = {
    "artifact_index": "artifact_index.json",
    "configuration": "configuration.json",
    "run_manifest": "run_manifest.json",
    "portfolio_diagnostics": "portfolio_diagnostics.json",
    "volatility_diagnostics": "volatility_diagnostics.json",
    "backtest_metrics": "backtest_metrics.json",
    "backtest_common_metrics": "backtest_common_metrics.json",
    "comparison_window": "comparison_window.json",
    "reality_check": "reality_check.json",
}

_IMPORTANT_JSON = frozenset({"artifact_index", "configuration", "run_manifest"})
_SENSITIVE_KEY = re.compile(
    r"(?:^|_)(?:api_?key|access_?token|auth_?token|password|passwd|secret|credential|private_?key)(?:$|_)",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class DashboardRun:
    """Validated, dependency-light view-model for one artifact directory."""

    directory: Path
    run_id: str
    documents: Mapping[str, Mapping[str, Any]]
    tables: Mapping[str, pd.DataFrame]
    issues: tuple[ArtifactIssue, ...]
    declared_files: tuple[str, ...]

    @property
    def manifest(self) -> Mapping[str, Any]:
        return self.documents.get("run_manifest", {})

    @property
    def configuration(self) -> Mapping[str, Any]:
        return self.documents.get("configuration", {})

    @property
    def error_count(self) -> int:
        return sum(issue.level == "error" for issue in self.issues)

    @property
    def warning_count(self) -> int:
        return sum(issue.level == "warning" for issue in self.issues)

    @property
    def is_usable(self) -> bool:
        return bool(self.documents or self.tables) and self.error_count == 0

    @property
    def periods_per_year(self) -> int:
        features = self.configuration.get("features", {})
        if isinstance(features, Mapping):
            value = features.get("periods_per_year", 252)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return value
        return 252

    @property
    def strategy_names(self) -> tuple[str, ...]:
        frame = self.tables.get("equity_curves")
        if frame is None:
            frame = self.tables.get("strategy_returns")
        if frame is None:
            return ()
        return tuple(map(str, frame.columns))

    @property
    def date_bounds(self) -> tuple[pd.Timestamp, pd.Timestamp] | None:
        for key in ("prices", "returns", "equity_curves", "strategy_returns"):
            frame = self.tables.get(key)
            if frame is None or frame.empty or not isinstance(frame.index, pd.DatetimeIndex):
                continue
            valid = frame.index[~frame.index.isna()]
            if len(valid):
                return pd.Timestamp(valid.min()), pd.Timestamp(valid.max())
        return None

    @property
    def inventory(self) -> pd.DataFrame:
        rows = []
        filenames = {spec.key: spec.filename for spec in _TABLE_SPECS}
        for key, frame in self.tables.items():
            rows.append(
                {
                    "artifact": filenames.get(key, key),
                    "kind": "table",
                    "rows": len(frame),
                    "columns": len(frame.columns),
                }
            )
        for key in self.documents:
            rows.append(
                {
                    "artifact": _JSON_FILES.get(key, key),
                    "kind": "JSON",
                    "rows": None,
                    "columns": None,
                }
            )
        return (
            pd.DataFrame(rows).sort_values("artifact", ignore_index=True)
            if rows
            else pd.DataFrame()
        )

    def table(self, key: str) -> pd.DataFrame | None:
        """Return a loaded table without manufacturing missing data."""

        return self.tables.get(key)


def _append_issue(
    issues: list[ArtifactIssue],
    level: IssueLevel,
    code: str,
    message: str,
    filename: str | None = None,
) -> None:
    issues.append(ArtifactIssue(level, code, message, filename))


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _has_symlink_component(path: Path, root: Path) -> bool:
    """Return whether a path below ``root`` traverses any symbolic link."""

    try:
        relative = path.relative_to(root)
    except ValueError:
        return False
    current = root
    for part in relative.parts:
        current = current / part
        try:
            if current.is_symlink():
                return True
        except OSError:
            return True
    return False


def _safe_declared_name(value: str) -> bool:
    if not value or "\\" in value or "\x00" in value:
        return False
    candidate = PurePosixPath(value)
    return (
        not candidate.is_absolute()
        and candidate != PurePosixPath(".")
        and ".." not in candidate.parts
    )


def _check_readable_file(
    path: Path,
    *,
    run_directory: Path,
    max_file_bytes: int,
    issues: list[ArtifactIssue],
) -> bool:
    filename = path.name
    try:
        if _has_symlink_component(path, run_directory):
            _append_issue(
                issues,
                "error",
                "symlink_file",
                "Paths traversing symbolic links are not read from an artifact bundle.",
                filename,
            )
            return False
        resolved = path.resolve()
        if not _is_within(resolved, run_directory):
            _append_issue(
                issues,
                "error",
                "file_outside_run",
                "The resolved artifact path leaves the selected run directory.",
                filename,
            )
            return False
        if not path.is_file():
            return False
        size = path.stat().st_size
    except (OSError, RuntimeError) as exc:
        _append_issue(issues, "error", "file_stat_failed", str(exc), filename)
        return False
    if size > max_file_bytes:
        _append_issue(
            issues,
            "error",
            "file_too_large",
            f"Artifact is {size:,} bytes; the configured limit is {max_file_bytes:,} bytes.",
            filename,
        )
        return False
    return True


def _read_json_document(
    path: Path,
    *,
    run_directory: Path,
    max_file_bytes: int,
    issues: list[ArtifactIssue],
) -> Mapping[str, Any] | None:
    if not _check_readable_file(
        path,
        run_directory=run_directory,
        max_file_bytes=max_file_bytes,
        issues=issues,
    ):
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        _append_issue(issues, "error", "invalid_json", str(exc), path.name)
        return None
    if not isinstance(value, Mapping):
        _append_issue(
            issues,
            "error",
            "invalid_json_shape",
            "The top-level JSON value must be an object.",
            path.name,
        )
        return None
    return dict(value)


def _read_csv_table(
    path: Path,
    spec: _TableSpec,
    *,
    run_directory: Path,
    max_file_bytes: int,
    max_csv_rows: int,
    issues: list[ArtifactIssue],
) -> pd.DataFrame | None:
    if not _check_readable_file(
        path,
        run_directory=run_directory,
        max_file_bytes=max_file_bytes,
        issues=issues,
    ):
        return None
    try:
        frame = pd.read_csv(path, nrows=max_csv_rows + 1, on_bad_lines="error")
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        _append_issue(issues, "error", "invalid_csv", str(exc), path.name)
        return None
    if len(frame) > max_csv_rows:
        _append_issue(
            issues,
            "error",
            "csv_row_limit",
            f"CSV exceeds the configured limit of {max_csv_rows:,} rows.",
            path.name,
        )
        return None
    if len(frame.columns) > 1_000:
        _append_issue(
            issues,
            "error",
            "csv_column_limit",
            "CSV has more than 1,000 columns and was not loaded.",
            path.name,
        )
        return None
    if spec.index_column:
        if len(frame.columns) == 0:
            _append_issue(issues, "error", "missing_index", "CSV has no index column.", path.name)
            return None
        index_name = str(frame.columns[0])
        frame = frame.set_index(frame.columns[0])
        frame.index.name = index_name
    if spec.date_index and len(frame):
        parsed = pd.to_datetime(frame.index, errors="coerce", utc=True)
        invalid = int(parsed.isna().sum())
        if invalid:
            _append_issue(
                issues,
                "warning",
                "invalid_dates",
                f"{invalid} row(s) have an invalid date index and were removed.",
                path.name,
            )
            frame = frame.loc[~parsed.isna()].copy()
            parsed = parsed[~parsed.isna()]
        frame.index = parsed.tz_convert(None)
        if frame.index.has_duplicates:
            _append_issue(
                issues,
                "warning",
                "duplicate_dates",
                "The date index contains duplicate timestamps.",
                path.name,
            )
        if not frame.index.is_monotonic_increasing:
            _append_issue(
                issues,
                "warning",
                "unsorted_dates",
                "The date index was sorted for display.",
                path.name,
            )
            frame = frame.sort_index(kind="stable")
    return frame


def _declared_files(
    index: Mapping[str, Any] | None,
    *,
    run_directory: Path,
    issues: list[ArtifactIssue],
) -> tuple[str, ...]:
    if index is None:
        return ()
    values = index.get("files")
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        _append_issue(
            issues,
            "error",
            "invalid_artifact_index",
            "artifact_index.json must contain a string list named 'files'.",
            "artifact_index.json",
        )
        return ()
    if len(values) > MAX_INDEX_ENTRIES:
        _append_issue(
            issues,
            "error",
            "artifact_index_limit",
            f"Artifact index contains more than {MAX_INDEX_ENTRIES:,} entries.",
            "artifact_index.json",
        )
        values = values[:MAX_INDEX_ENTRIES]
    safe: list[str] = []
    for value in values:
        if not _safe_declared_name(value):
            _append_issue(
                issues,
                "error",
                "unsafe_index_entry",
                f"Unsafe artifact index entry was ignored: {value!r}.",
                "artifact_index.json",
            )
            continue
        safe.append(value)
        declared_path = run_directory / PurePosixPath(value)
        if _has_symlink_component(declared_path, run_directory):
            _append_issue(
                issues,
                "error",
                "declared_symlink",
                f"Declared artifact path traverses a symbolic link: {value}.",
                "artifact_index.json",
            )
        elif not declared_path.exists():
            _append_issue(
                issues,
                "warning",
                "declared_file_missing",
                f"Declared artifact is missing: {value}.",
                "artifact_index.json",
            )
    if len(set(safe)) != len(safe):
        _append_issue(
            issues,
            "warning",
            "duplicate_index_entry",
            "Artifact index contains duplicate file entries.",
            "artifact_index.json",
        )
    return tuple(dict.fromkeys(safe))


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_declared_checksums(
    index: Mapping[str, Any] | None,
    *,
    declared_files: tuple[str, ...],
    run_directory: Path,
    max_file_bytes: int,
    issues: list[ArtifactIssue],
) -> None:
    if index is None:
        return
    algorithm = index.get("hash_algorithm")
    checksums = index.get("checksums")
    if algorithm is None and checksums is None:
        _append_issue(
            issues,
            "info",
            "checksums_unavailable",
            "This legacy artifact index does not contain content checksums.",
            "artifact_index.json",
        )
        return
    if algorithm != "sha256" or not isinstance(checksums, Mapping):
        _append_issue(
            issues,
            "error",
            "invalid_checksums",
            "Artifact checksums must be a mapping using the declared SHA-256 algorithm.",
            "artifact_index.json",
        )
        return
    expected_files = set(declared_files).difference({"artifact_index.json"})
    if set(map(str, checksums)) != expected_files:
        _append_issue(
            issues,
            "error",
            "checksum_inventory_mismatch",
            "The checksum inventory does not match the declared payload files.",
            "artifact_index.json",
        )
        return
    for relative in sorted(expected_files):
        expected = checksums.get(relative)
        path = run_directory / PurePosixPath(relative)
        if not isinstance(expected, str) or len(expected) != 64:
            _append_issue(
                issues,
                "error",
                "invalid_checksum_value",
                f"Invalid SHA-256 value for {relative}.",
                "artifact_index.json",
            )
            continue
        try:
            missing_or_not_file = not path.exists() or not path.is_file()
        except OSError:
            missing_or_not_file = True
        if missing_or_not_file:
            _append_issue(
                issues,
                "error",
                "checksum_payload_missing",
                "A checksummed payload is missing or is not a regular file.",
                relative,
            )
            continue
        if not _check_readable_file(
            path,
            run_directory=run_directory,
            max_file_bytes=max_file_bytes,
            issues=issues,
        ):
            continue
        try:
            actual = _file_sha256(path)
        except OSError as exc:
            _append_issue(issues, "error", "checksum_read_failed", str(exc), relative)
            continue
        if actual != expected:
            _append_issue(
                issues,
                "error",
                "checksum_mismatch",
                "Artifact content does not match its recorded SHA-256 digest.",
                relative,
            )


def _verify_recognized_inventory(
    index: Mapping[str, Any] | None,
    *,
    declared_files: tuple[str, ...],
    run_directory: Path,
    issues: list[ArtifactIssue],
) -> None:
    """Require every recognized existing payload to be declared by the run index."""

    if index is None:
        return
    recognized = {
        *(_JSON_FILES.values()),
        *(spec.filename for spec in _TABLE_SPECS),
    }
    present = {
        filename
        for filename in recognized
        if (run_directory / filename).exists() or (run_directory / filename).is_symlink()
    }
    unindexed = sorted(present.difference(declared_files))
    if unindexed:
        _append_issue(
            issues,
            "error",
            "unindexed_recognized_artifact",
            "Recognized dashboard payloads are not covered by the artifact index: "
            + ", ".join(unindexed),
            "artifact_index.json",
        )


def load_artifact_run(
    run_directory: str | Path,
    *,
    artifact_root: str | Path | None = None,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_csv_rows: int = DEFAULT_MAX_CSV_ROWS,
) -> DashboardRun:
    """Load one artifact bundle without raising for damaged or missing files.

    When ``artifact_root`` is supplied, a relative ``run_directory`` is resolved
    below it and paths escaping that root are rejected.  Artifact symlinks are
    never followed.  Only the fixed, documented artifact filenames are parsed.
    Validation failures are returned in ``DashboardRun.issues``.
    """

    if max_file_bytes <= 0:
        raise ValueError("max_file_bytes must be positive")
    if max_csv_rows <= 0:
        raise ValueError("max_csv_rows must be positive")

    issues: list[ArtifactIssue] = []
    raw_directory = Path(run_directory).expanduser()
    fallback_id = raw_directory.name or "unknown-run"
    resolved_root: Path | None = None
    if artifact_root is not None:
        try:
            resolved_root = Path(artifact_root).expanduser().resolve()
        except (OSError, RuntimeError) as exc:
            _append_issue(issues, "error", "artifact_root_resolution_failed", str(exc))
            return DashboardRun(raw_directory, fallback_id, {}, {}, tuple(issues), ())
        if not raw_directory.is_absolute():
            raw_directory = resolved_root / raw_directory
    try:
        directory = raw_directory.resolve()
    except (OSError, RuntimeError) as exc:
        _append_issue(issues, "error", "run_resolution_failed", str(exc))
        return DashboardRun(raw_directory, fallback_id, {}, {}, tuple(issues), ())

    if resolved_root is not None and not _is_within(directory, resolved_root):
        _append_issue(
            issues,
            "error",
            "run_outside_root",
            "The selected run resolves outside the configured artifact root.",
        )
        return DashboardRun(directory, fallback_id, {}, {}, tuple(issues), ())
    try:
        if raw_directory.is_symlink():
            _append_issue(
                issues,
                "error",
                "symlink_run",
                "Symbolic-link run directories are not loaded.",
            )
            return DashboardRun(directory, fallback_id, {}, {}, tuple(issues), ())
        if not directory.is_dir():
            _append_issue(
                issues,
                "error",
                "run_not_found",
                "The selected artifact run is not a readable directory.",
            )
            return DashboardRun(directory, fallback_id, {}, {}, tuple(issues), ())
    except (OSError, RuntimeError) as exc:
        _append_issue(issues, "error", "run_stat_failed", str(exc))
        return DashboardRun(directory, fallback_id, {}, {}, tuple(issues), ())

    documents: dict[str, Mapping[str, Any]] = {}
    for key, filename in _JSON_FILES.items():
        path = directory / filename
        document = _read_json_document(
            path,
            run_directory=directory,
            max_file_bytes=max_file_bytes,
            issues=issues,
        )
        if document is not None:
            documents[key] = document
        elif key in _IMPORTANT_JSON and not path.exists():
            _append_issue(
                issues,
                "warning",
                "important_artifact_missing",
                "Important provenance artifact is missing.",
                filename,
            )

    tables: dict[str, pd.DataFrame] = {}
    for spec in _TABLE_SPECS:
        path = directory / spec.filename
        table = _read_csv_table(
            path,
            spec,
            run_directory=directory,
            max_file_bytes=max_file_bytes,
            max_csv_rows=max_csv_rows,
            issues=issues,
        )
        if table is not None:
            tables[spec.key] = table
        elif spec.important and not path.exists():
            _append_issue(
                issues,
                "warning",
                "important_artifact_missing",
                "Important dashboard artifact is missing; its view will be unavailable.",
                spec.filename,
            )

    index = documents.get("artifact_index")
    declared = _declared_files(index, run_directory=directory, issues=issues)
    _verify_recognized_inventory(
        index,
        declared_files=declared,
        run_directory=directory,
        issues=issues,
    )
    _verify_declared_checksums(
        index,
        declared_files=declared,
        run_directory=directory,
        max_file_bytes=max_file_bytes,
        issues=issues,
    )
    manifest_run_id = documents.get("run_manifest", {}).get("run_id")
    index_run_id = documents.get("artifact_index", {}).get("run_id")
    identifiers = [
        value for value in (manifest_run_id, index_run_id) if isinstance(value, str) and value
    ]
    run_id = identifiers[0] if identifiers else fallback_id
    if len(set(identifiers)) > 1:
        _append_issue(
            issues,
            "error",
            "run_id_mismatch",
            "Manifest and artifact index identify different research runs.",
        )
    if identifiers and directory.name != run_id:
        _append_issue(
            issues,
            "warning",
            "directory_id_mismatch",
            "The directory name differs from the recorded run identifier.",
        )

    return DashboardRun(
        directory=directory,
        run_id=run_id,
        documents=documents,
        tables=tables,
        issues=tuple(issues),
        declared_files=declared,
    )


def discover_artifact_runs(artifact_root: str | Path) -> tuple[RunDescriptor, ...]:
    """Return safe child directories ordered by recorded creation time."""

    try:
        root = Path(artifact_root).expanduser().resolve()
    except (OSError, RuntimeError):
        return ()
    if not root.is_dir():
        return ()
    descriptors: list[RunDescriptor] = []
    try:
        children = tuple(root.iterdir())
    except OSError:
        return ()
    for child in children:
        try:
            if child.name.startswith(".") or child.is_symlink() or not child.is_dir():
                continue
        except OSError:
            continue
        manifest_path = child / "run_manifest.json"
        issues: list[ArtifactIssue] = []
        manifest = _read_json_document(
            manifest_path,
            run_directory=child.resolve(),
            max_file_bytes=min(DEFAULT_MAX_FILE_BYTES, 1 * 1024 * 1024),
            issues=issues,
        )
        run_id = child.name
        created_at: str | None = None
        if manifest is not None:
            recorded_id = manifest.get("run_id")
            recorded_time = manifest.get("created_at_utc")
            if isinstance(recorded_id, str) and recorded_id:
                run_id = recorded_id
            if isinstance(recorded_time, str) and recorded_time:
                created_at = recorded_time
        descriptors.append(
            RunDescriptor(
                directory=child.resolve(),
                run_id=run_id,
                created_at_utc=created_at,
                has_manifest=manifest is not None,
            )
        )
    return tuple(
        sorted(
            descriptors,
            key=lambda item: (item.created_at_utc or "", item.run_id),
            reverse=True,
        )
    )


def numeric_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Coerce a table to finite-or-missing numeric values for plotting."""

    result = frame.apply(pd.to_numeric, errors="coerce").astype(float)
    return result.where(result.map(math.isfinite))


def _finite_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def normalize_paths(frame: pd.DataFrame, *, initial_value: float = 1.0) -> pd.DataFrame:
    """Normalize each series by its first finite non-zero observation."""

    if not math.isfinite(initial_value):
        raise ValueError("initial_value must be finite")
    values = numeric_frame(frame)
    normalized = pd.DataFrame(index=values.index, columns=values.columns, dtype=float)
    for column in values.columns:
        finite = values[column].dropna()
        finite = finite[finite.ne(0.0)]
        if finite.empty:
            normalized[column] = float("nan")
            continue
        normalized[column] = values[column].div(float(finite.iloc[0])).mul(initial_value)
    return normalized


def compute_drawdowns(equity_curves: pd.DataFrame) -> pd.DataFrame:
    """Compute point-in-time drawdown from each historical running peak."""

    values = numeric_frame(equity_curves)
    drawdowns = pd.DataFrame(index=values.index, columns=values.columns, dtype=float)
    for column in values.columns:
        series = values[column]
        peaks = series.cummax().where(lambda value: value > 0.0)
        drawdowns[column] = series.div(peaks).sub(1.0)
    return drawdowns


def rolling_annualized_volatility(
    strategy_returns: pd.DataFrame,
    *,
    window: int,
    periods_per_year: int,
) -> pd.DataFrame:
    """Compute trailing realized volatility with no centered/future window."""

    if window < 2:
        raise ValueError("window must be at least two")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    values = numeric_frame(strategy_returns)
    return (
        values.rolling(window=window, min_periods=window)
        .std(ddof=1)
        .mul(math.sqrt(periods_per_year))
    )


def _prepare_interval_plot(frame: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Create finite, non-negative asymmetric errors for a Plotly interval chart."""

    result = frame.copy()
    numeric_columns = ("estimate", "ci_lower", "ci_upper")
    for column in numeric_columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    finite = result[list(numeric_columns)].map(lambda value: _finite_float(value) is not None)
    valid = finite.all(axis=1) & result["ci_lower"].le(result["ci_upper"])
    dropped = int((~valid).sum())
    result = result.loc[valid].copy()
    outside = int(
        (
            result["estimate"].lt(result["ci_lower"]) | result["estimate"].gt(result["ci_upper"])
        ).sum()
    )
    result["upper_error"] = result["ci_upper"].sub(result["estimate"]).clip(lower=0.0)
    result["lower_error"] = result["estimate"].sub(result["ci_lower"]).clip(lower=0.0)
    return result, dropped, outside


def redact_sensitive_values(value: Any) -> Any:
    """Return a display copy with likely credential fields redacted."""

    if isinstance(value, Mapping):
        return {
            str(key): (
                "[redacted]" if _SENSITIVE_KEY.search(str(key)) else redact_sensitive_values(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, list | tuple):
        return [redact_sensitive_values(item) for item in value]
    return value


def can_render_analysis(run: DashboardRun) -> bool:
    """Return whether persisted payloads passed the dashboard's fail-closed policy."""

    return run.is_usable


def _dashboard_dependencies() -> tuple[Any, Any, Any]:
    try:
        import plotly.express as px
        import plotly.graph_objects as go
        import streamlit as st
    except ImportError as exc:  # pragma: no cover - depends on optional environment
        raise RuntimeError(
            "The interactive dashboard requires the optional 'dashboard' dependencies "
            "(Streamlit and Plotly). Install the project with its dashboard extra."
        ) from exc
    return st, px, go


def _stretch(call: Any, value: Any, **kwargs: Any) -> Any:
    """Use Streamlit's current width API with a declared-minimum-version fallback."""

    try:
        width = inspect.signature(call).parameters.get("width")
    except (TypeError, ValueError):
        width = None
    if width is not None and width.default == "stretch":
        kwargs["width"] = "stretch"
    else:  # Streamlit versions near the optional dependency's lower bound.
        kwargs["use_container_width"] = True
    return call(value, **kwargs)


def _pretty_name(value: str) -> str:
    return value.replace("_", " ").strip().title()


def _plot_series(go: Any, frame: pd.DataFrame, *, title: str, y_title: str) -> Any:
    figure = go.Figure()
    for column in frame.columns:
        figure.add_trace(
            go.Scatter(
                x=frame.index,
                y=frame[column],
                mode="lines",
                name=_pretty_name(str(column)),
                connectgaps=False,
            )
        )
    figure.update_layout(
        title=title,
        yaxis_title=y_title,
        xaxis_title="Date",
        hovermode="x unified",
        legend_title_text="Series",
    )
    return figure


def _show_issues(st: Any, run: DashboardRun) -> None:
    if not run.issues:
        st.success("Artifact validation completed without reported issues.")
        return
    headline = f"Artifact validation: {run.error_count} error(s), {run.warning_count} warning(s)"
    if run.error_count:
        st.error(headline)
    elif run.warning_count:
        st.warning(headline)
    else:
        st.info(headline)
    with st.expander("Validation details", expanded=bool(run.error_count)):
        _stretch(
            st.dataframe,
            pd.DataFrame(
                [
                    {
                        "level": issue.level,
                        "code": issue.code,
                        "file": issue.filename,
                        "message": issue.message,
                    }
                    for issue in run.issues
                ]
            ),
            hide_index=True,
        )


def _show_overview(st: Any, run: DashboardRun) -> None:
    bounds = run.date_bounds
    observations = None
    for key in ("prices", "returns", "equity_curves"):
        frame = run.table(key)
        if frame is not None:
            observations = len(frame)
            break
    columns = st.columns(4)
    columns[0].metric("Run ID", run.run_id)
    columns[1].metric("Loaded artifacts", len(run.documents) + len(run.tables))
    columns[2].metric("Observations", f"{observations:,}" if observations is not None else "N/A")
    columns[3].metric("Strategies", len(run.strategy_names))
    if bounds is not None:
        st.caption(
            f"Observed sample: {bounds[0].date().isoformat()} through "
            f"{bounds[1].date().isoformat()}."
        )

    _show_issues(st, run)
    st.subheader("Artifact inventory")
    if run.inventory.empty:
        st.info("No recognized artifact files were loaded from this run.")
    else:
        _stretch(st.dataframe, run.inventory, hide_index=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Run provenance")
        if run.manifest:
            st.json(redact_sensitive_values(run.manifest), expanded=False)
        else:
            st.info("run_manifest.json is unavailable.")
    with right:
        st.subheader("Research configuration")
        if run.configuration:
            st.json(redact_sensitive_values(run.configuration), expanded=False)
        else:
            st.info("configuration.json is unavailable.")


def _show_performance(st: Any, px: Any, go: Any, run: DashboardRun) -> None:
    equity = run.table("equity_curves")
    if equity is None or equity.empty:
        st.info(
            "equity_curves.csv is unavailable, so historical performance views cannot be shown."
        )
        return
    numeric_equity = numeric_frame(equity)
    available = [str(column) for column in numeric_equity.columns]
    selected = st.multiselect("Strategies", available, default=available)
    if not selected:
        st.info("Select at least one strategy.")
        return
    chosen = numeric_equity[selected]
    normalized = normalize_paths(chosen, initial_value=1.0)
    _stretch(
        st.plotly_chart,
        _plot_series(
            go,
            normalized,
            title="Historical strategy equity",
            y_title="Growth of one initial unit",
        ),
    )
    drawdowns = compute_drawdowns(chosen)
    _stretch(
        st.plotly_chart,
        _plot_series(
            go,
            drawdowns,
            title="Historical drawdown from running peak",
            y_title="Drawdown",
        ),
    )

    common_metrics = run.documents.get("backtest_common_metrics", {})
    metrics = common_metrics or run.documents.get("backtest_metrics", {})
    if metrics:
        rows = [
            dict(value, strategy=key)
            for key, value in metrics.items()
            if isinstance(value, Mapping)
        ]
        if rows:
            metric_frame = pd.DataFrame(rows).set_index("strategy")
            st.subheader(
                "Common-window backtest summary"
                if common_metrics
                else "Full-lifecycle backtest summary"
            )
            _stretch(st.dataframe, metric_frame)
            window = run.documents.get("comparison_window", {})
            if common_metrics and window:
                st.caption(
                    f"Rebased comparison window: {window.get('common_start')} through "
                    f"{window.get('common_end')} ({window.get('common_observations')} rows)."
                )
    lifecycle = run.documents.get("backtest_metrics", {})
    if common_metrics and lifecycle:
        with st.expander("Full-lifecycle metrics (different warm-up periods)"):
            rows = [
                dict(value, strategy=key)
                for key, value in lifecycle.items()
                if isinstance(value, Mapping)
            ]
            if rows:
                _stretch(st.dataframe, pd.DataFrame(rows).set_index("strategy"))
            else:
                st.info("No valid full-lifecycle strategy metric records are available.")

    returns = run.table("strategy_returns")
    if returns is None or returns.empty:
        return
    selected_returns = [name for name in selected if name in returns.columns]
    if not selected_returns:
        return
    window = st.slider("Trailing volatility window", min_value=5, max_value=126, value=21)
    rolling = rolling_annualized_volatility(
        returns[selected_returns],
        window=window,
        periods_per_year=run.periods_per_year,
    )
    _stretch(
        st.plotly_chart,
        _plot_series(
            go,
            rolling,
            title=f"Trailing {window}-period realized volatility",
            y_title="Annualized realized volatility",
        ),
    )
    distribution = numeric_frame(returns[selected_returns]).reset_index(drop=False)
    index_column = distribution.columns[0]
    long_returns = distribution.melt(
        id_vars=[index_column],
        value_vars=selected_returns,
        var_name="strategy",
        value_name="return",
    ).dropna(subset=["return"])
    if not long_returns.empty:
        histogram = px.histogram(
            long_returns,
            x="return",
            color="strategy",
            barmode="overlay",
            opacity=0.55,
            marginal="box",
            title="Historical net-return distribution",
        )
        histogram.add_vline(x=0.0, line_width=1, line_dash="dash")
        _stretch(st.plotly_chart, histogram)


def _show_inference(st: Any, px: Any, run: DashboardRun) -> None:
    st.caption(
        "Inference is computed by the pipeline on the synchronized common-window return "
        "matrix. The dashboard visualizes persisted results and does not rerun or tune tests."
    )
    intervals = run.table("performance_inference")
    if intervals is not None and not intervals.empty:
        st.subheader("Stationary-bootstrap performance intervals")
        required = {"strategy", "metric", "estimate", "ci_lower", "ci_upper"}
        if required.issubset(intervals.columns):
            metrics = list(dict.fromkeys(intervals["metric"].astype(str)))
            selected_metric = st.selectbox("Performance statistic", metrics)
            selected = intervals.loc[intervals["metric"].astype(str).eq(selected_metric)].copy()
            selected, dropped, outside = _prepare_interval_plot(selected)
            if dropped:
                st.warning(
                    f"Ignored {dropped} interval row(s) with non-finite values or reversed bounds."
                )
            if outside:
                st.info(
                    f"{outside} percentile interval(s) do not contain their point estimate; "
                    "the corresponding one-sided Plotly error magnitude is clamped to zero."
                )
            if selected.empty:
                st.info("No finite, ordered interval rows are available for this statistic.")
            else:
                figure = px.bar(
                    selected,
                    x="strategy",
                    y="estimate",
                    error_y="upper_error",
                    error_y_minus="lower_error",
                    title=f"{_pretty_name(selected_metric)} with persisted percentile interval",
                    hover_data=[
                        column
                        for column in (
                            "confidence_level",
                            "bootstrap_samples",
                            "expected_block_length",
                            "valid_bootstrap_samples",
                        )
                        if column in selected
                    ],
                )
                figure.add_hline(y=0.0, line_width=1, line_dash="dash")
                _stretch(st.plotly_chart, figure)
        _stretch(st.dataframe, intervals, hide_index=True)
    else:
        st.info("No stationary-bootstrap interval artifact is available for this run.")

    reality = run.documents.get("reality_check", {})
    raw_p_value = reality.get("p_value")
    p_value = _finite_float(raw_p_value)
    if p_value is not None and 0.0 <= p_value <= 1.0:
        st.subheader("White Reality Check")
        columns = st.columns(4)
        columns[0].metric("Benchmark", str(reality.get("benchmark")))
        columns[1].metric("Best candidate", str(reality.get("best_candidate")))
        columns[2].metric("Familywise p-value", f"{p_value:.4g}")
        columns[3].metric("Bootstrap samples", str(reality.get("bootstrap_samples")))
        scope_warning = reality.get("scope_warning")
        if isinstance(scope_warning, str) and scope_warning:
            st.warning(scope_warning)
        differentials = run.table("strategy_return_differentials")
        differential_columns = {"candidate", "annualized_arithmetic_mean_difference"}
        if (
            differentials is not None
            and not differentials.empty
            and differential_columns.issubset(differentials.columns)
        ):
            differential_plot = differentials.copy()
            differential_plot["annualized_arithmetic_mean_difference"] = pd.to_numeric(
                differential_plot["annualized_arithmetic_mean_difference"], errors="coerce"
            )
            differential_plot = differential_plot.loc[
                differential_plot["annualized_arithmetic_mean_difference"].map(
                    lambda value: _finite_float(value) is not None
                )
            ]
        else:
            differential_plot = pd.DataFrame()
        if not differential_plot.empty:
            _stretch(
                st.plotly_chart,
                px.bar(
                    differential_plot,
                    x="candidate",
                    y="annualized_arithmetic_mean_difference",
                    title="Candidate mean net-return differential versus benchmark",
                ),
            )
        with st.expander("Persisted test specification"):
            st.json(redact_sensitive_values(reality), expanded=True)
    elif raw_p_value is not None:
        st.warning("reality_check.json contains an invalid p-value; no test result is plotted.")
        with st.expander("Persisted test specification"):
            st.json(redact_sensitive_values(reality), expanded=True)
    elif reality:
        st.info(str(reality.get("status", "No Reality Check result was produced.")))
    else:
        st.info("reality_check.json is unavailable.")


def _show_risk_portfolio(st: Any, px: Any, go: Any, run: DashboardRun) -> None:
    weights = run.table("portfolio_weights")
    if weights is not None and not weights.empty:
        numeric_weights = numeric_frame(weights)
        if len(numeric_weights.columns):
            weight_column = str(numeric_weights.columns[0])
            weight_plot = numeric_weights.reset_index()
            weight_plot.columns = ["asset", *map(str, numeric_weights.columns)]
            figure = px.bar(
                weight_plot,
                x="asset",
                y=weight_column,
                title="Full-sample diagnostic portfolio weights",
                labels={weight_column: "Weight"},
            )
            figure.add_hline(y=0.0, line_width=1)
            _stretch(st.plotly_chart, figure)
            st.caption(
                "These full-sample weights are diagnostics. The strategic backtest uses the "
                "persisted expanding-window targets instead of these full-sample values."
            )

    risk = run.table("risk_metrics")
    required = {"method", "confidence", "value_at_risk", "expected_shortfall"}
    if risk is not None and required.issubset(risk.columns):
        choices = sorted(pd.to_numeric(risk["confidence"], errors="coerce").dropna().unique())
        chosen_confidences = st.multiselect("Confidence levels", choices, default=choices)
        filtered = risk.loc[
            pd.to_numeric(risk["confidence"], errors="coerce").isin(chosen_confidences)
        ].copy()
        if not filtered.empty:
            long_risk = filtered.melt(
                id_vars=[
                    column
                    for column in ("method", "confidence", "horizon_periods")
                    if column in filtered
                ],
                value_vars=["value_at_risk", "expected_shortfall"],
                var_name="measure",
                value_name="loss",
            )
            long_risk["loss"] = pd.to_numeric(long_risk["loss"], errors="coerce")
            long_risk = long_risk.loc[
                long_risk["loss"].map(lambda value: _finite_float(value) is not None)
            ]
            if long_risk.empty:
                st.warning("Selected risk rows contain no finite VaR or expected-shortfall values.")
            else:
                figure = px.bar(
                    long_risk,
                    x="method",
                    y="loss",
                    color="measure",
                    facet_col="confidence",
                    barmode="group",
                    title="Persisted loss-tail estimates",
                    hover_data=[column for column in ("horizon_periods",) if column in long_risk],
                )
                _stretch(st.plotly_chart, figure)
                st.caption(
                    "VaR and expected shortfall are estimates under the recorded method, sample, "
                    "confidence level, and horizon; they are not loss guarantees."
                )
    elif risk is not None:
        st.warning("risk_metrics.csv is loaded but lacks columns required for the risk chart.")

    scenarios = run.table("scenario_analysis")
    if scenarios is not None and {"scenario", "portfolio_return"}.issubset(scenarios.columns):
        scenario_plot = scenarios.copy()
        scenario_plot["portfolio_return"] = pd.to_numeric(
            scenario_plot["portfolio_return"], errors="coerce"
        )
        scenario_plot = scenario_plot.loc[
            scenario_plot["portfolio_return"].map(lambda value: _finite_float(value) is not None)
        ]
        if not scenario_plot.empty:
            _stretch(
                st.plotly_chart,
                px.bar(
                    scenario_plot,
                    x="scenario",
                    y="portfolio_return",
                    color="portfolio_return",
                    color_continuous_scale="RdYlGn",
                    title="Deterministic scenario results",
                    hover_data=[
                        column for column in ("profit_and_loss", "loss") if column in scenario_plot
                    ],
                ),
            )

    frontier = run.table("efficient_frontier")
    if frontier is not None and {"target_return", "volatility"}.issubset(frontier.columns):
        frontier_plot = frontier.copy()
        for column in ("target_return", "volatility"):
            frontier_plot[column] = pd.to_numeric(frontier_plot[column], errors="coerce")
        frontier_plot = frontier_plot.loc[
            frontier_plot[["target_return", "volatility"]]
            .map(lambda value: _finite_float(value) is not None)
            .all(axis=1)
        ]
        hover = [column for column in frontier_plot if str(column).startswith("weight_")]
        if not frontier_plot.empty:
            figure = px.scatter(
                frontier_plot,
                x="volatility",
                y="target_return",
                color="target_return",
                hover_data=hover,
                title="Historical-input efficient-frontier diagnostic",
                labels={
                    "volatility": "Annualized volatility",
                    "target_return": "Target annual return",
                },
            )
            figure.update_traces(mode="markers+lines")
            _stretch(st.plotly_chart, figure)

    diagnostics = {
        key: run.documents[key]
        for key in ("portfolio_diagnostics", "volatility_diagnostics")
        if key in run.documents
    }
    if diagnostics:
        with st.expander("Optimization and volatility diagnostics"):
            st.json(redact_sensitive_values(diagnostics), expanded=True)


def _show_models(st: Any, px: Any, go: Any, run: DashboardRun) -> None:
    st.caption(
        "Model results below are retrospective walk-forward evaluations at historical fold "
        "boundaries. They are not live or forward-looking predictions."
    )
    comparison = run.table("model_comparison")
    if comparison is not None and not comparison.empty:
        st.subheader("Model comparison")
        _stretch(st.dataframe, comparison, hide_index=True)
        excluded = {"model", "status", "selected_for_backtest", "n_predictions", "n_folds"}
        metric_options = [
            str(column)
            for column in comparison.columns
            if column not in excluded
            and pd.to_numeric(comparison[column], errors="coerce").notna().any()
        ]
        if metric_options and "model" in comparison:
            metric = st.selectbox("Comparison metric", metric_options)
            metric_plot = comparison[["model", metric]].copy()
            metric_plot[metric] = pd.to_numeric(metric_plot[metric], errors="coerce")
            _stretch(
                st.plotly_chart,
                px.bar(
                    metric_plot.dropna(),
                    x="model",
                    y=metric,
                    title=f"Historical out-of-sample {_pretty_name(metric)}",
                ),
            )
    else:
        st.info("model_comparison.csv is unavailable.")

    predictions = run.table("walk_forward_predictions")
    required = {"actual", "prediction"}
    if predictions is None or predictions.empty or not required.issubset(predictions.columns):
        st.info(
            "No compatible walk-forward prediction table is available for detailed diagnostics."
        )
        return
    selected_predictions = predictions.copy()
    if "model" in predictions.columns:
        model_names = list(dict.fromkeys(predictions["model"].dropna().astype(str)))
        if model_names:
            chosen_model = st.selectbox("Prediction trace model", model_names)
            selected_predictions = predictions.loc[
                predictions["model"].astype(str).eq(chosen_model)
            ].copy()
    selected_predictions["actual"] = pd.to_numeric(selected_predictions["actual"], errors="coerce")
    selected_predictions["prediction"] = pd.to_numeric(
        selected_predictions["prediction"], errors="coerce"
    )
    trace = numeric_frame(selected_predictions[["actual", "prediction"]]).dropna()
    if trace.empty:
        st.info("Walk-forward rows contain no finite actual/prediction pairs.")
        return
    _stretch(
        st.plotly_chart,
        _plot_series(
            go,
            trace,
            title="Historical walk-forward actuals and predictions",
            y_title="Recorded target / model output",
        ),
    )
    scatter = px.scatter(
        trace,
        x="actual",
        y="prediction",
        opacity=0.65,
        title="Historical prediction calibration diagnostic",
    )
    low = float(trace[["actual", "prediction"]].min().min())
    high = float(trace[["actual", "prediction"]].max().max())
    if math.isfinite(low) and math.isfinite(high) and low < high:
        scatter.add_shape(type="line", x0=low, y0=low, x1=high, y1=high, line={"dash": "dash"})
    _stretch(st.plotly_chart, scatter)


def _show_data(st: Any, px: Any, go: Any, run: DashboardRun) -> None:
    prices = run.table("prices")
    if prices is not None and not prices.empty:
        normalized = normalize_paths(prices, initial_value=100.0)
        _stretch(
            st.plotly_chart,
            _plot_series(
                go,
                normalized,
                title="Normalized observed price histories",
                y_title="First finite observation = 100",
            ),
        )

    returns = run.table("returns")
    if returns is not None and not returns.empty:
        values = numeric_frame(returns)
        if values.shape[1] == 0:
            st.warning("returns.csv contains no return-series columns.")
        else:
            correlation = values.corr()
            if not correlation.empty:
                heatmap = go.Figure(
                    data=go.Heatmap(
                        z=correlation.to_numpy(),
                        x=list(map(str, correlation.columns)),
                        y=list(map(str, correlation.index)),
                        zmin=-1.0,
                        zmax=1.0,
                        colorscale="RdBu",
                        reversescale=True,
                        text=correlation.round(3).to_numpy(),
                        texttemplate="%{text}",
                    )
                )
                heatmap.update_layout(title="Full-sample return correlation diagnostic")
                _stretch(st.plotly_chart, heatmap)
            asset = st.selectbox("Return series", list(map(str, values.columns)))
            series = values[[asset]].dropna().reset_index(drop=False)
            if not series.empty:
                _stretch(
                    st.plotly_chart,
                    px.histogram(
                        series,
                        x=asset,
                        nbins=60,
                        marginal="box",
                        title=f"Observed return distribution: {asset}",
                    ),
                )

    for key, title in (
        ("descriptive_statistics", "Descriptive statistics"),
        ("factor_diagnostics", "Factor diagnostics"),
        ("strategic_portfolio_targets", "Expanding-window strategic targets"),
    ):
        frame = run.table(key)
        if frame is not None and not frame.empty:
            with st.expander(title):
                _stretch(st.dataframe, frame)


def render_dashboard(artifact_root: str | Path | None = None) -> None:
    """Render the optional Streamlit/Plotly research artifact dashboard."""

    st, px, go = _dashboard_dependencies()
    project_root = Path(__file__).resolve().parents[2]
    default_root = Path(
        artifact_root
        if artifact_root is not None
        else os.environ.get("QFLAB_ARTIFACT_ROOT", project_root / "artifacts")
    )

    st.set_page_config(page_title="QF Research Lab", page_icon="📊", layout="wide")
    st.title("QF Research Lab · Artifact Explorer")
    st.caption(
        "Interactive inspection of persisted historical research results. Diagnostic use only; "
        "nothing on this page is investment advice or a claim about future performance."
    )

    root_text = st.sidebar.text_input("Artifact root", value=str(default_root))
    descriptors = discover_artifact_runs(root_text)
    if not descriptors:
        st.info(
            "No artifact run directories were found under the selected root. Run the research "
            "pipeline first or choose a different artifact root."
        )
        return
    selected = st.sidebar.selectbox(
        "Research run",
        options=descriptors,
        format_func=lambda descriptor: descriptor.label,
    )
    run = load_artifact_run(selected.directory, artifact_root=root_text)
    st.sidebar.caption(f"Validated path: {run.directory}")
    if not can_render_analysis(run):
        st.error(
            "This run did not pass artifact validation. Analytical tables and plots are "
            "disabled so damaged or unverified payloads are not presented as research results."
        )
        _show_issues(st, run)
        return

    overview, performance, inference, risk, models, data = st.tabs(
        [
            "Overview",
            "Performance",
            "Inference",
            "Risk & portfolio",
            "Model diagnostics",
            "Data diagnostics",
        ]
    )
    with overview:
        _show_overview(st, run)
    with performance:
        _show_performance(st, px, go, run)
    with inference:
        _show_inference(st, px, run)
    with risk:
        _show_risk_portfolio(st, px, go, run)
    with models:
        _show_models(st, px, go, run)
    with data:
        _show_data(st, px, go, run)


def main() -> None:
    """Streamlit script entry point."""

    render_dashboard()


if __name__ == "__main__":  # pragma: no cover - exercised through Streamlit
    main()


__all__ = [
    "ArtifactIssue",
    "DashboardRun",
    "RunDescriptor",
    "can_render_analysis",
    "compute_drawdowns",
    "discover_artifact_runs",
    "load_artifact_run",
    "main",
    "normalize_paths",
    "numeric_frame",
    "redact_sensitive_values",
    "render_dashboard",
    "rolling_annualized_volatility",
]

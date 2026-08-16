"""Utilities for deterministic experiments and auditable run manifests."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np


def seed_everything(seed: int, deterministic_torch: bool = True) -> np.random.Generator:
    """Seed standard random generators and return an explicit NumPy generator."""

    if seed < 0:
        raise ValueError("seed must be nonnegative")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass
    return np.random.default_rng(seed)


def canonical_json(value: Any) -> str:
    """Serialise a value deterministically for hashing and manifests."""

    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def stable_hash(value: Any) -> str:
    """Return a SHA-256 digest of a canonically serialised value."""

    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    """Compute a streaming SHA-256 digest for a file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def package_source_hash() -> str:
    """Hash packaged Python and resource files to identify the executing implementation."""

    package_root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    files = sorted(
        path
        for path in package_root.rglob("*")
        if path.is_file() and path.suffix in {".py", ".yaml", ".yml"}
    )
    for path in files:
        digest.update(path.relative_to(package_root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def git_commit(root: str | Path = ".") -> str | None:
    """Return the current Git commit, or ``None`` outside a Git checkout."""

    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(root),
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def package_versions(
    names: tuple[str, ...] = (
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "matplotlib",
        "PyYAML",
    ),
) -> dict[str, str]:
    """Collect installed versions without failing for absent optional packages."""

    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


@dataclass(frozen=True, slots=True)
class RunManifest:
    """Minimal provenance record attached to each end-to-end run."""

    run_id: str
    artifact_directory: str
    created_at_utc: str
    seed: int
    configuration_hash: str
    data_hash: str
    source_hash: str
    git_commit: str | None
    python_version: str
    platform: str
    package_versions: Mapping[str, str]
    leakage_controls: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_manifest(
    *,
    config: Mapping[str, Any],
    data_hash: str,
    seed: int,
    project_root: str | Path = ".",
    output_root: str | Path | None = None,
) -> RunManifest:
    """Create a deterministic run identifier plus environment provenance."""

    config_hash = stable_hash(config)
    source_hash = package_source_hash()
    versions = package_versions()
    python_version = sys.version.split()[0]
    platform_name = platform.platform()
    run_id = stable_hash(
        {
            "config": config_hash,
            "data": data_hash,
            "seed": seed,
            "source": source_hash,
            "python": python_version,
            "packages": versions,
            "platform": platform_name,
            "version": "0.2.0",
        }
    )[:12]
    artifact_root = (
        Path(project_root).resolve() / "artifacts"
        if output_root is None
        else Path(output_root).resolve()
    )
    return RunManifest(
        run_id=run_id,
        artifact_directory=str(artifact_root / run_id),
        created_at_utc=datetime.now(UTC).isoformat(),
        seed=seed,
        configuration_hash=config_hash,
        data_hash=data_hash,
        source_hash=source_hash,
        git_commit=git_commit(project_root),
        python_version=python_version,
        platform=platform_name,
        package_versions=versions,
        leakage_controls=(
            "chronological walk-forward splits",
            "one-period minimum execution lag",
            "training-fold-only feature scaling",
            "forward labels purged from training boundaries",
            "predeclared economic backtest model",
            "expanding-window strategic portfolio targets",
        ),
    )

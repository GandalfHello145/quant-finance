"""Content hashes and independent random streams for auditable experiments."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import numpy as np


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_fingerprint() -> tuple[str, dict[str, str]]:
    """Hash the installed Python package and C++ sources when in a checkout."""
    package = Path(__file__).resolve().parent
    inventory = {"svlab/" + str(p.relative_to(package)): sha256_file(p)
                 for p in sorted(package.rglob("*.py"))}
    checkout = package.parent.parent
    if (checkout / "cpp").is_dir():
        for p in sorted((checkout / "cpp").rglob("*")):
            if p.suffix in {".cpp", ".hpp", ".h"} and "build" not in p.parts:
                inventory[str(p.relative_to(checkout))] = sha256_file(p)
    digest = hashlib.sha256(canonical_json(inventory).encode()).hexdigest()
    return digest, inventory


def random_stream(seed: int, name: str) -> np.random.Generator:
    """Names keep existing experiments stable when a new experiment is added."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    words = np.frombuffer(hashlib.sha256(name.encode()).digest(), dtype="<u4")
    return np.random.default_rng(np.random.SeedSequence([seed, *map(int, words)]))


def environment() -> dict[str, Any]:
    versions = {}
    for name in ("numpy", "scipy", "matplotlib"):
        versions[name] = importlib.metadata.version(name)
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            check=True, cwd=Path(__file__).resolve().parent, timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": versions, "git_revision": revision}


def write_manifest(output: Path, config: dict, source_hash: str,
                   source_files: dict[str, str]) -> dict:
    files = {str(p.relative_to(output)): sha256_file(p)
             for p in sorted(output.rglob("*"))
             if p.is_file() and p.name != "manifest.json"}
    manifest = {
        "schema_version": 1, "data_kind": "synthetic risk-neutral Heston experiments",
        "configuration": config,
        "configuration_sha256": hashlib.sha256(canonical_json(config).encode()).hexdigest(),
        "source_sha256": source_hash, "source_files": source_files,
        "environment": environment(), "artifacts": files,
        "uncertainty": "sampling intervals do not include time-discretization or model bias",
    }
    (output / "manifest.json").write_text(canonical_json(manifest))
    return manifest


def verify_manifest(output: Path) -> list[str]:
    """Return failed checksums; do not execute any data read from the manifest."""
    manifest = json.loads((output / "manifest.json").read_text())
    failures = []
    for relative, expected in manifest["artifacts"].items():
        path = (output / relative).resolve()
        if not path.is_relative_to(output.resolve()):
            failures.append(relative + " (outside artifact directory)")
        elif not path.is_file() or sha256_file(path) != expected:
            failures.append(relative)
    return failures


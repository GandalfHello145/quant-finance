#!/usr/bin/env python3
"""Verify that an artifact bundle has a manifest, report, and indexed files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

REQUIRED = {
    "artifact_index.json",
    "backtest_metrics.json",
    "configuration.json",
    "model_comparison.csv",
    "portfolio_weights.csv",
    "report.md",
    "risk_metrics.csv",
    "run_manifest.json",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_directory", type=Path)
    args = parser.parse_args()
    directory = args.run_directory
    missing = sorted(name for name in REQUIRED if not (directory / name).is_file())
    if missing:
        raise SystemExit(f"Missing required artifacts: {', '.join(missing)}")
    index = json.loads((directory / "artifact_index.json").read_text(encoding="utf-8"))
    indexed = set(index["files"])
    actual = {
        path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()
    }
    if indexed != actual:
        missing_from_disk = sorted(indexed - actual)
        missing_from_index = sorted(actual - indexed)
        raise SystemExit(
            "Artifact index mismatch; "
            f"absent={missing_from_disk}, unindexed={missing_from_index}"
        )
    if index.get("hash_algorithm") != "sha256":
        raise SystemExit("Artifact index does not declare SHA-256 checksums")
    checksums = index.get("checksums")
    if not isinstance(checksums, dict):
        raise SystemExit("Artifact index does not contain a checksum mapping")
    expected_hashed = actual - {"artifact_index.json"}
    if set(checksums) != expected_hashed:
        raise SystemExit("Artifact checksum inventory does not match indexed payload files")
    corrupted = sorted(
        relative
        for relative, expected in checksums.items()
        if not isinstance(expected, str) or _sha256(directory / relative) != expected
    )
    if corrupted:
        raise SystemExit(f"Artifact checksum mismatch: {', '.join(corrupted)}")
    manifest = json.loads((directory / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest["run_id"] != index["run_id"]:
        raise SystemExit("Run identifier mismatch between manifest and artifact index")
    if Path(manifest["artifact_directory"]).resolve() != directory.resolve():
        raise SystemExit("Manifest artifact directory does not match the verified directory")
    print(f"Verified run {manifest['run_id']} with {len(index['files'])} indexed files")


if __name__ == "__main__":
    main()

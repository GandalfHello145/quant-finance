"""Command line interface. All experiments run without network access."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import __version__
from .config import load_config
from .provenance import verify_manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="svlab", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run the complete numerical research study")
    run.add_argument("--config", default="configs/quick.json")
    run.add_argument("--output", type=Path, help="new or empty output directory")
    verify = commands.add_parser("verify", help="verify recorded artifact checksums")
    verify.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "verify":
            failures = verify_manifest(args.directory)
            print(json.dumps({"verified": not failures, "failed": failures}, indent=2))
            return 1 if failures else 0
        from .experiments import run_study
        output = run_study(load_config(args.config), args.output)
        print("Research study: " + str(output.resolve()))
        print("Read report.md and manifest.json for results and assumptions.")
        return 0
    except (ValueError, OSError, KeyError, TypeError, ArithmeticError) as exc:
        parser.exit(2, "svlab: " + str(exc) + "\n")

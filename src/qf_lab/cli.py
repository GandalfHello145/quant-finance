"""Command-line interface for reproducible research workflows."""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from qf_lab import __version__
from qf_lab.config import load_config
from qf_lab.data import generate_synthetic_prices, load_csv_prices
from qf_lab.exceptions import QFLabError
from qf_lab.pipelines import run_research_pipeline
from qf_lab.reproducibility import package_versions

DEFAULT_DEMO_CONFIG = Path(__file__).with_name("resources") / "demo.yaml"


def _config_argument(parser: argparse.ArgumentParser, default: str | None = None) -> None:
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(default) if default else None,
        required=default is None,
        help="Path to a validated YAML research configuration.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.cwd(),
        help="Root used to resolve relative artifact paths (default: current directory).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qflab",
        description="Reproducible quantitative-finance analysis and backtesting.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser(
        "demo",
        help="Run the complete deterministic offline demonstration.",
    )
    _config_argument(demo, str(DEFAULT_DEMO_CONFIG))

    run = subparsers.add_parser("run", help="Run an end-to-end configured research study.")
    _config_argument(run)

    generate = subparsers.add_parser(
        "generate",
        help="Generate deterministic correlated synthetic prices.",
    )
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--symbols", nargs="+", default=["ALPHA", "BETA", "GAMMA"])
    generate.add_argument("--periods", type=int, default=756)
    generate.add_argument("--start", default="2022-01-03")
    generate.add_argument("--seed", type=int, default=20260714)
    generate.add_argument("--correlation", type=float, default=0.45)

    validate = subparsers.add_parser(
        "validate",
        help="Validate a local wide-format price CSV.",
    )
    validate.add_argument("path", type=Path)
    validate.add_argument("--date-column", default="date")
    validate.add_argument(
        "--missing-policy",
        choices=("raise", "drop", "ffill"),
        default="raise",
    )

    dashboard = subparsers.add_parser(
        "dashboard",
        help="Launch the interactive research-artifact explorer.",
    )
    dashboard.add_argument(
        "--artifact-root",
        type=Path,
        default=Path.cwd() / "artifacts",
        help="Directory containing content-addressed research runs.",
    )
    dashboard.add_argument(
        "--headless",
        action="store_true",
        help="Start Streamlit in headless mode.",
    )

    subparsers.add_parser("version", help="Show package and environment versions.")
    return parser


def _run_pipeline(config_path: Path, project_root: Path) -> int:
    config = load_config(config_path)
    result = run_research_pipeline(config, project_root=project_root)
    print(f"Completed Quant Finance Lab run {result.run_id}")
    print(f"Artifacts: {result.output_directory}")
    print(f"Report:    {result.report_path}")
    print(f"Assets:    {', '.join(map(str, result.prices.columns))}")
    print(f"Backtests: {len(result.backtests)} strategy simulations in this run")
    return 0


def _generate(args: argparse.Namespace) -> int:
    prices = generate_synthetic_prices(
        symbols=tuple(args.symbols),
        periods=args.periods,
        start=args.start,
        seed=args.seed,
        correlation=args.correlation,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(args.output)
    print(f"Wrote {len(prices)} rows and {prices.shape[1]} assets to {args.output}")
    return 0


def _validate(args: argparse.Namespace) -> int:
    prices = load_csv_prices(
        args.path,
        date_column=args.date_column,
        missing_policy=args.missing_policy,
    )
    print(f"Valid price data: {len(prices)} rows, {prices.shape[1]} assets")
    print(f"Range: {prices.index.min().isoformat()} to {prices.index.max().isoformat()}")
    print(f"Symbols: {', '.join(map(str, prices.columns))}")
    return 0


def _version() -> int:
    print(f"qf-research-lab {__version__}")
    print(f"Python {platform.python_version()}")
    for name, version in package_versions().items():
        print(f"{name} {version}")
    return 0


def _dashboard(args: argparse.Namespace) -> int:
    from qf_lab import dashboard as dashboard_module

    environment = os.environ.copy()
    environment["QFLAB_ARTIFACT_ROOT"] = str(args.artifact_root.resolve())
    command = [sys.executable, "-m", "streamlit", "run", str(Path(dashboard_module.__file__))]
    if args.headless:
        command.append("--server.headless=true")
    return int(subprocess.call(command, env=environment))


def main(argv: Sequence[str] | None = None) -> int:
    """Parse command-line arguments and return a process status code."""

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command in {"demo", "run"}:
            return _run_pipeline(args.config, args.project_root)
        if args.command == "generate":
            return _generate(args)
        if args.command == "validate":
            return _validate(args)
        if args.command == "dashboard":
            return _dashboard(args)
        if args.command == "version":
            return _version()
    except (QFLabError, ValueError, FileNotFoundError, ImportError) as exc:
        print(f"qflab: error: {exc}", file=sys.stderr)
        return 2
    parser.error(f"Unsupported command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

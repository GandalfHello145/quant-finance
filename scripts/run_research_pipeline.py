#!/usr/bin/env python3
"""Run a configured study and print its durable output location."""

from __future__ import annotations

import argparse
from pathlib import Path

from qf_lab.config import load_config
from qf_lab.pipelines import run_research_pipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/demo.yaml"))
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    run = run_research_pipeline(load_config(args.config), project_root=args.project_root)
    print(f"run_id={run.run_id}")
    print(f"report={run.report_path}")
    print(f"artifacts={run.output_directory}")


if __name__ == "__main__":
    main()

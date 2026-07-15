#!/usr/bin/env python3
"""Generate a deterministic CSV fixture plus a SHA-256 sidecar."""

from __future__ import annotations

import argparse
from pathlib import Path

from qf_lab.data import generate_synthetic_prices
from qf_lab.reproducibility import file_sha256


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/demo/prices.csv"))
    parser.add_argument("--periods", type=int, default=756)
    parser.add_argument("--seed", type=int, default=20260714)
    args = parser.parse_args()
    prices = generate_synthetic_prices(
        symbols=("ALPHA", "BETA", "GAMMA", "DELTA"),
        periods=args.periods,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(args.output)
    digest = file_sha256(args.output)
    sidecar = args.output.with_suffix(args.output.suffix + ".sha256")
    sidecar.write_text(f"{digest}  {args.output.name}\n", encoding="utf-8")
    print(f"{args.output}: {digest}")


if __name__ == "__main__":
    main()

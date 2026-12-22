"""Sharp identification from totals and local total variation, with one shared budget."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.compression import extremal_records
from scripts.fee_geometry import (
    _fee_limits,
    _real_array,
    asymmetric_support,
    exposure_support,
    group_dates,
    tv_bounds,
)
from scripts.timing import DATES, ROOT, ledger, paths, positions, se, write_csv


def _sweep(points, jumps, total, drift, down, up):
    """Minimize the sum of piecewise-linear functions. Jumps may be signed."""
    order = np.argsort(points, axis=1)
    knots = np.take_along_axis(points, order, axis=1)
    mass = np.take_along_axis(jumps, order, axis=1)
    # At t=-1 the objective is up*(drift+total). Between successive knots
    # its derivative is -up*total plus all jumps to the left.
    slope = (down + up) * mass.cumsum(axis=1) - up * total
    inc = slope[:, :-1] * np.diff(knots, axis=1)
    initial = up * (drift - total * knots[:, :1])
    return np.maximum(0.0, initial[:, 0] + np.minimum(0.0, inc.cumsum(axis=1).min(axis=1)))


def identified_bounds(A, B, tv, down=1.0, up=1.0):
    """Per-path min and max support for arrays with given block summaries.

    A and B have shape (paths, blocks). Set tv to zero on one-sided blocks.
    Two slots per block suffice. All blocks share one multiplier.
    """
    down, up = _fee_limits(down, up)
    A, B, tv = (
        _real_array(a, name, 2, nonnegative=True) for a, name in [(A, "A"), (B, "B"), (tv, "tv")]
    )
    if A.shape != B.shape or A.shape != tv.shape or (tv > 1).any():
        raise ValueError("Expected matching block matrices with TV in [0,1]")
    if np.any(((A == 0) | (B == 0)) & (tv != 0)):
        raise ValueError("Set TV to zero on empty and one-sided blocks")
    # Use the direct formula for one period to avoid subtracting two
    # almost equal objectives when turnover is heavily concentrated.
    if A.shape[1] == 1:
        mask = (A[:, 0] > 0) & (B[:, 0] > 0)
        lower, upper = np.zeros(len(A)), np.zeros(len(A))
        if mask.any():
            lower[mask], upper[mask] = tv_bounds(A[mask, 0], B[mask, 0], tv[mask, 0], down, up)
        return lower, upper
    W = A + B
    total, drift = (a.sum(axis=1, keepdims=True) for a in (W, B - A))

    def ratio(a, b):
        return np.divide(b - a, b + a, out=np.zeros_like(a), where=b + a > 0)

    def minimize(knots, weights):
        return _sweep(np.hstack(knots), np.hstack(weights), total, drift, down, up)

    mu = ratio(A, B)
    left, right = A * (1 - tv), B * (1 - tv)
    one = np.ones_like(W)
    lo = minimize([ratio(A, right), mu, ratio(left, B)], [A + right, -W * (1 - tv), B + left])
    hi = minimize([-one, mu, one], [A * tv, W * (1 - tv), B * tv])
    # Near zero the integrated slope can cancel the starting objective.
    # Reprice explicit extremizers there as a sum of nonnegative terms.
    small = lo <= np.sqrt(np.finfo(float).eps) * total[:, 0] * max(up, down)
    if small.any():
        low, high = extremal_records(A[small], B[small], tv[small], down, up)
        lo[small] = asymmetric_support(*low, down, up)
        hi[small] = asymmetric_support(*high, down, up)
    return lo, hi


def summaries(a, b, block_size):
    # The last block includes the closing sale.
    labels = np.minimum(np.arange(DATES + 1) // block_size, DATES // block_size - 1)
    A, B = (group_dates(x, labels) for x in (a, b))
    p, q = (
        np.divide(x, t[:, labels], out=np.zeros_like(x), where=t[:, labels] > 0)
        for x, t in [(a, A), (b, B)]
    )
    tv = np.minimum(1.0, group_dates(np.abs(p - q), labels) / 2)
    tv[(A == 0) | (B == 0)] = 0.0
    return A, B, tv


def run(out, cfg):
    out.mkdir(exist_ok=True, parents=True)
    market = json.loads((ROOT / "configs/research.json").read_text())
    rows = {k: [] for k in (256, 64, 16, 4)}
    for spot, delta, terms in paths(market, cfg, "base", "test"):
        a = ledger(spot, delta, *terms)
        b = ledger(spot, positions(delta, every=4), *terms)
        x, y = a.error(10.0), b.error(10.0)
        g, scale = (y - x) * (y + x), 4 * np.abs(x + y)
        true = exposure_support(a.load, b.load)
        for k in rows:
            A, B, tv = summaries(a.load, b.load, k)
            coarse = exposure_support(A, B)
            lo, hi = identified_bounds(A, B, tv)
            bounds = np.column_stack([coarse, lo, true, hi])
            if (np.diff(bounds, axis=1) < -1e-12).any():
                raise ArithmeticError("Invalid inclusion of the fine support")
            rows[k].append(g[:, None] - scale[:, None] * bounds)

    table = []
    for k, batches in rows.items():
        values = np.concatenate(batches)
        row = dict(blocks=DATES // k, n=len(values))
        for col, label in enumerate(["constant", "upper", "observed", "lower"]):
            row[label] = values[:, col].mean()
            row[label + "_se"] = se(values[:, col])
        row["width"] = row["upper"] - row["lower"]
        row["width_se"] = se(values[:, 1] - values[:, 3])
        table.append(row)
    write_csv(out, "aggregation.csv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "research/timing")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((ROOT / "configs/timing.json").read_text())
    if args.smoke:
        if args.output == ROOT / "research/timing":
            parser.error("Choose an output directory for the smoke test")
        cfg.update(paths=256, batch=64)
    run(args.output, cfg)

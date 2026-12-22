"""Matched, budget-preserving execution fee stress. Run as python -m scripts.timing."""

import csv
import json
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.fee_geometry import exposure_support, gap_envelope, group_dates
from svlab.models import HestonParams
from svlab.pricing import black_scholes_delta, heston_call, implied_volatility
from svlab.provenance import random_stream
from svlab.simulation import simulate_heston

ROOT = Path(__file__).resolve().parents[1]
PANELS = ("base", "refined", "weak")
POLICIES = ("frequent", "band")
SETS = ("quarter", "break", "dates")
DATES = 256


@dataclass
class Ledger:
    gross: np.ndarray
    load: np.ndarray  # terminal currency per bp, including entry and liquidation

    def error(self, fee):
        return self.gross - fee * self.load.sum(axis=1)


def positions(delta, every=1, width=0.0):
    """Enter at the full delta. At each review project the old holding onto the band."""
    delta = np.asarray(delta, float)
    if delta.ndim != 2 or not delta.size:
        raise ValueError("Expected a nonempty matrix of target positions")
    if width < 0 or not np.isfinite(width) or type(every) is not int or every < 1:
        raise ValueError("Invalid band or trading interval")
    target = delta[:, ::every].copy()
    if width:
        for j in range(1, target.shape[1]):
            target[:, j] = np.clip(target[:, j - 1], target[:, j] - width, target[:, j] + width)
    return np.repeat(target, every, axis=1)[:, : delta.shape[1]]


def ledger(spots, shares, premium, strike, rate, maturity):
    """Accumulate cash payments at their terminal values on the union of trade dates."""
    if spots.shape != (shares.shape[0], shares.shape[1] + 1):
        raise ValueError("Holdings must cover each interval exactly once")
    changes = np.diff(shares, axis=1, prepend=0.0, append=0.0)
    factors = np.exp(rate * np.linspace(maturity, 0.0, spots.shape[1]))
    payments = spots * changes * factors
    free = premium * factors[0] - payments.sum(axis=1) - np.maximum(spots[:, -1] - strike, 0.0)
    return Ledger(free, np.abs(payments) * 1e-4)


def single_break(a, b):
    """Optimal split into two contiguous blocks. Returns the support on each path."""
    a0 = np.cumsum(a, axis=1)
    b0 = np.cumsum(b, axis=1)
    A, B = a0[:, -1:], b0[:, -1:]
    left = a0 + b0
    denom = np.maximum(left, A + B - left)
    val = np.divide(2 * np.abs(A * b0 - B * a0), denom, out=np.zeros_like(left), where=denom > 0)
    return val.max(axis=1)


def shape_coeff(a, b, x, y):
    """Coefficients of a common calendar shape settled at pooled average cost."""
    w, d = a + b, b - a
    W = w.sum(axis=1)
    slope = np.divide(d.sum(axis=1), W, out=np.zeros_like(W), where=W > 0)
    return (x + y)[:, None] * (d - slope[:, None] * w)


def paths(market, config, panel, phase):
    """Couple 256 and 512 Euler steps using consecutive pairs of Brownian shocks."""
    count = config["pilot" if phase.split("/")[-1] == "pilot" else "paths"]
    rng = random_stream(config["seed"], "timing/" + phase)
    m = market
    par = m["params"].copy()
    if panel == "weak":
        par["rho"] = config["weak_rho"]
    params = HestonParams(**par)
    spot, strike, T, r = (m[k] for k in ("spot", "strike", "maturity", "rate"))
    premium = heston_call(spot, strike, T, r, params, quadrature_order=512)
    vol = implied_volatility(premium, spot, strike, T, r)
    stride = 2 if panel == "refined" else 1
    for start in range(0, count, config["batch"]):
        n = min(config["batch"], count - start)
        z = rng.standard_normal((n, 2 * DATES, 2))
        if stride == 1:
            z = (z[:, 0::2] + z[:, 1::2]) / np.sqrt(2)
        sim = simulate_heston(
            spot, T, r, params, n, DATES * stride, rng, normals=z, return_paths=True
        )
        s = sim.spot_paths[:, ::stride].copy()
        delta = black_scholes_delta(s[:, :-1], strike, T * np.arange(DATES, 0, -1) / DATES, r, vol)
        yield s, delta, (premium, strike, r, T)


def train(market, config):
    """Fit the band on pilot paths. Use the same pilot to freeze two calendar shapes."""
    fee = config["selection_bp"]
    mse = np.zeros(len(config["widths"]))
    for s, d, terms in paths(market, config, "base", "pilot"):
        for i, width in enumerate(config["widths"]):
            err = ledger(s, positions(d, width=width), *terms).error(fee)
            mse[i] += np.sum(err**2) / config["pilot"]
    width = config["widths"][int(np.argmin(mse))]
    totals = {(pol, f): np.zeros(DATES + 1) for pol in POLICIES for f in config["fees_bp"]}
    for s, d, terms in paths(market, config, "base", "pilot"):
        b = ledger(s, positions(d, every=4), *terms)
        for pol in POLICIES:
            a = ledger(s, d if pol == "frequent" else positions(d, width=width), *terms)
            for f in config["fees_bp"]:
                totals[pol, f] += shape_coeff(a.load, b.load, a.error(f), b.error(f)).sum(axis=0)
    return width, mse, {k: (v > 0).astype(float) for k, v in totals.items()}


def evaluate(market, config, panel, width, shapes):
    """Keep row pairing through evaluation. Return per-path data for inference."""
    runs = {(pol, f): [] for pol in POLICIES for f in config["fees_bp"]}
    labels = np.minimum(np.arange(DATES + 1) * 4 // DATES, 3)
    for s, d, terms in paths(market, config, panel, "test"):
        b = ledger(s, positions(d, every=4), *terms)
        for pol in POLICIES:
            a = ledger(s, d if pol == "frequent" else positions(d, width=width), *terms)
            gamma = [
                exposure_support(group_dates(a.load, labels), group_dates(b.load, labels)),
                single_break(a.load, b.load),
                exposure_support(a.load, b.load),
            ]
            for f in config["fees_bp"]:
                x, y = a.error(f), b.error(f)
                coeff = shape_coeff(a.load, b.load, x, y)
                fit = np.sum(coeff * shapes[pol, f], axis=1)
                oracle = 0.5 * np.abs(coeff).sum(axis=1)
                runs[pol, f].append(np.column_stack([x, y, fit, oracle, *gamma]))
    return {k: np.concatenate(v) for k, v in runs.items()}


def se(values):
    return float(np.std(values, ddof=1) / np.sqrt(len(values)))


def record(panel, pol, f, mat, h, eps):
    x, y, fit, oracle = mat[:, :4].T
    for mode, g in zip(SETS, mat[:, 4:].T, strict=True):
        gap, slope, radius = gap_envelope(x, y, g)
        adverse = gap - h * slope
        survived = radius > h
        yield dict(
            panel=panel,
            policy=pol,
            fee_bp=f,
            resolution=mode,
            n=len(x),
            rmse_a=np.sqrt(np.mean(x * x)),
            rmse_b=np.sqrt(np.mean(y * y)),
            gap=gap.mean(),
            gap_se=se(gap),
            mean_support=g.mean(),
            slope=slope.mean(),
            slope_se=se(slope),
            break_even_bp=(max(0.0, gap.mean()) / slope.mean() if slope.mean() > 0 else ""),
            worst=adverse.mean(),
            worst_se=se(adverse),
            best=np.mean(gap + h * slope),
            nominal_win=np.mean(gap > 0),
            stable_win=survived.mean(),
            dkw=eps,
            fitted_slope=fit.mean(),
            fitted_slope_se=se(fit),
            hindsight_shape_slope=oracle.mean(),
            fitted_gap=(gap - h * fit).mean(),
            fitted_gap_se=se(gap - h * fit),
        )


def write_csv(out, name, rows):
    rows = list(rows)
    with (out / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(out, config):
    market = json.loads((ROOT / "configs/research.json").read_text())
    out.mkdir(exist_ok=True, parents=True)
    (out / "design.json").write_text(json.dumps(config, indent=2) + "\n")
    h = config["stress_bp"]
    if not 0 <= h <= min(config["fees_bp"]):
        raise ValueError("Invalid stress size for a non-negative fee")
    width, mse, shapes = train(market, config)
    print("Pilot", width, mse, flush=True)
    write_csv(out, "selection.csv", [dict(width=w, mse=v) for w, v in zip(config["widths"], mse)])
    write_csv(
        out,
        "shapes.csv",
        [
            dict(policy=p, fee_bp=f, shape="".join(str(int(i)) for i in v))
            for (p, f), v in shapes.items()
        ],
    )
    K = len(PANELS) * len(POLICIES) * len(SETS) * len(config["fees_bp"])
    eps = np.sqrt(np.log(2 * K / config["alpha"]) / (2 * config["paths"]))
    rows, curves, sensitivity = [], [], []
    base = {}
    for panel in PANELS:
        print(panel, flush=True)
        data = evaluate(market, config, panel, width, shapes)
        for (p, f), mat in data.items():
            rows.extend(record(panel, p, f, mat, h, eps))
            x, y = mat[:, :2].T
            for mode, g in zip(SETS, mat[:, 4:].T, strict=True):
                gap, slope, radius = gap_envelope(x, y, g)
                value = gap - h * slope
                if panel == "base":
                    base[p, f, mode] = value
                    for t in np.linspace(0, f, int(4 * f) + 1):
                        curves.append(
                            dict(
                                policy=p,
                                fee_bp=f,
                                resolution=mode,
                                h_bp=t,
                                gap=gap.mean() - t * slope.mean(),
                                stable_win=np.mean(radius > t),
                            )
                        )
                else:
                    diff = value - base[p, f, mode]
                    sensitivity.append(
                        dict(
                            panel=panel,
                            policy=p,
                            fee_bp=f,
                            resolution=mode,
                            change=diff.mean(),
                            paired_se=se(diff),
                        )
                    )
    write_csv(out, "comparisons.csv", rows)
    write_csv(out, "curves.csv", curves)
    write_csv(out, "sensitivity.csv", sensitivity)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "research/timing")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((ROOT / "configs/timing.json").read_text())
    if args.smoke:
        if args.output == ROOT / "research/timing":
            parser.error("Choose an output directory for the smoke test")
        cfg.update(pilot=128, paths=256, batch=64)
    run(args.output, cfg)

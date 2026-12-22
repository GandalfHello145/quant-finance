"""Fresh phase experiment after inspecting the pilot-selected fee pattern.

All four possible phases use each path. Average within a path before computing
Monte Carlo errors. Phase is unobserved by the common shape designer.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.timing import (
    DATES,
    ROOT,
    exposure_support,
    ledger,
    paths,
    se,
    shape_coeff,
    write_csv,
)


def offset_positions(delta, phase):
    """Same initial purchase and 63 subsequent reviews, shifted by 0 to 3 dates."""
    if not isinstance(phase, (int, np.integer)) or phase not in range(4) or delta.shape[1] != DATES:
        raise ValueError("Expected a phase from 0 to 3 and 256 trade opportunities")
    ids = np.r_[0, np.arange(4, DATES, 4) + phase]
    active = np.searchsorted(ids, np.arange(DATES), side="right") - 1
    return delta[:, ids[active]]


def project(c):
    """Average over cyclic permutations inside each of the 63 four-date blocks."""
    out = np.array(c, dtype=float, copy=True)
    interior = out[..., 4:-1].reshape(*out.shape[:-1], 63, 4)
    out[..., 4:-1] = np.repeat(interior.mean(axis=-1), 4, axis=-1)
    return out


def evaluate_phase(market, cfg, stage, shapes=None, frozen=None, panel="base"):
    f, h = 10.0, 4.0
    totals = np.zeros((4, DATES + 1))
    exposure = np.zeros_like(totals)
    data = []
    for s, d, terms in paths(market, cfg, panel, "phase/" + stage):
        a = ledger(s, d, *terms)
        x = a.error(f)
        batch = []
        for phase in range(4):
            b = ledger(s, offset_positions(d, phase), *terms)
            y = b.error(f)
            c = shape_coeff(a.load, b.load, x, y)
            totals[phase] += c.sum(axis=0)
            exposure[phase] += (a.load + b.load).sum(axis=0)
            if shapes is None:
                continue
            g = (y - x) * (y + x)
            timing = np.abs(x + y) * exposure_support(a.load, b.load)
            slopes = [np.sum(c * z, axis=1) for z in shapes]
            # Actual date rates set before trading. Only the expected pooled
            # charge in the pilot, not its pathwise value, is held constant.
            fore = []
            for u in frozen:
                da, db = (h * np.sum(v.load * u, axis=1) for v in (a, b))
                fore.extend([g - ((y - db) ** 2 - (x - da) ** 2), da + db])
            batch.append(np.column_stack([g, timing, *slopes, *fore]))
        if shapes is not None:
            data.append(np.stack(batch, axis=1))
    count = cfg["pilot" if stage == "pilot" else "paths"]
    return totals / count, exposure / count, np.concatenate(data) if data else None


def run(out, cfg):
    out.mkdir(exist_ok=True, parents=True)
    market = json.loads((ROOT / "configs/research.json").read_text())
    counts, w, _ = evaluate_phase(market, cfg, "pilot")
    templates = [(v > 0).astype(float) for v in (counts[0], counts.mean(axis=0))]
    weights = [w[0], w.mean(axis=0)]
    offsets = [(z @ p) / p.sum() for z, p in zip(templates, weights)]
    frozen = [z - m for z, m in zip(templates, offsets)]
    test, _, rows = evaluate_phase(market, cfg, "test", templates, frozen)
    contrasts = []
    for panel in ["base", "refined", "weak"]:
        if panel == "base":
            current = rows
        else:
            _, _, current = evaluate_phase(market, cfg, "test", templates, frozen, panel)
        # One independent observation is a path, with all four phases integrated out.
        f, m = current[:, 0], current.mean(axis=1)
        for label, j, k in [("original", 2, 2), ("refit", 2, 3)]:
            v, t = f[:, j], m[:, k]
            change = t - v
            ratio = t.mean() / v.mean()
            contrasts.append(
                dict(
                    panel=panel,
                    template=label,
                    fixed=v.mean(),
                    mixed=t.mean(),
                    change=change.mean(),
                    se=se(change),
                    reduction=1 - ratio,
                    reduction_se=se(t - ratio * v) / abs(v.mean()),
                    frozen_shift_fixed=offsets[0],
                    frozen_shift_mixed=offsets[k - 2],
                    frozen_hit_fixed=f[:, 4].mean(),
                    frozen_hit_mixed=m[:, 2 * k].mean(),
                    frozen_change_se=se(m[:, 2 * k] - f[:, 4]),
                    budget_fixed=f[:, 5].mean(),
                    budget_fixed_se=se(f[:, 5]),
                    budget_mixed=m[:, 2 * k + 1].mean(),
                    budget_mixed_se=se(m[:, 2 * k + 1]),
                    pathwise_fixed=f[:, 1].mean(),
                    pathwise_mixed=m[:, 1].mean(),
                    pathwise_change_se=se(m[:, 1] - f[:, 1]),
                )
            )
    write_csv(out, "phase_checks.csv", contrasts)
    write_csv(
        out,
        "phase_dates.csv",
        [
            dict(
                date=j,
                fixed_pilot=int(templates[0][j]),
                mixed_pilot=int(templates[1][j]),
                fixed=test[0, j],
                mixed=test[:, j].mean(),
                projected=project(test[0])[j],
                phase1=test[1, j],
                phase2=test[2, j],
                phase3=test[3, j],
            )
            for j in range(DATES + 1)
        ],
    )
    fixed, mixed = rows[:, 0, :], rows.mean(axis=1)
    labels = ["gap", "pathwise_slope", "fixed_template", "mixed_template"]
    values = []
    for name, v in [("fixed", fixed), ("mixed", mixed), ("mixed_minus_fixed", mixed - fixed)]:
        row = {"schedule": name, "n": len(v)}
        for j, key in enumerate(labels):
            row[key] = v[:, j].mean()
            row[key + "_se"] = se(v[:, j])
            if j:
                stressed = v[:, 0] - 4 * v[:, j]
                row[key + "_gap"] = stressed.mean()
                row[key + "_gap_se"] = se(stressed)
        values.append(row)
    write_csv(out, "phase.csv", values)
    for row in values:
        print(row)
    for label, v in [
        ("fixed", test[0]),
        ("projected", project(test[0])),
        ("mixed", test.mean(axis=0)),
    ]:
        print(label, np.abs(v).sum() / 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "research/timing")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((ROOT / "configs/timing.json").read_text())
    if args.smoke:
        if args.output == ROOT / "research/timing":
            parser.error("Choose an output directory for the smoke test")
        cfg.update(pilot=128, paths=256, batch=64)
    run(args.output, cfg)

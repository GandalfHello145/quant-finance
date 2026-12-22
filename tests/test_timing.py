"""Accounting, calendar restrictions and reproducibility of the timing study."""

import csv
import json
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import phase, timing
from scripts.fee_geometry import exposure_support
from svlab.hedging import simulate_hedge
from svlab.pricing import black_scholes_delta

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research" / "timing"


def rows(name):
    with (OUT / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


class TimingTests(unittest.TestCase):
    def test_terminal_ledger_matches_self_financing_cash_recursion(self):
        # Eleven intervals also exercise a partial final holding period.
        rng = np.random.default_rng(216)
        spots = 100 * np.exp(np.cumsum(rng.normal(0.0, 0.05, (8, 12)), axis=1))
        spots[:, 0] = 100.0
        T, K, premium, vol = 0.7, 101.0, 7.0, 0.23
        for r, every, fee in [(0.04, 1, 0.0), (0.04, 4, 17.0), (-0.02, 3, 5.0)]:
            remaining = T * np.arange(11, 0, -1) / 11
            delta = black_scholes_delta(spots[:, :-1], K, remaining, r, vol)
            shares = timing.positions(delta, every=every)
            book = timing.ledger(spots, shares, premium, K, r, T)
            reference = simulate_hedge(
                spots,
                np.zeros_like(spots),
                strike=K,
                maturity=T,
                initial_premium=premium,
                rate=r,
                hedge_vol=vol,
                hedge_every=every,
                cost_rate=fee / 10000,
            )
            np.testing.assert_allclose(book.error(fee), reference.pnl, atol=1e-12, rtol=0.0)
            np.testing.assert_allclose(book.load[:, 0], shares[:, 0] * 0.01 * np.exp(r * T))
            np.testing.assert_allclose(book.load[:, -1], shares[:, -1] * spots[:, -1] * 1e-4)
        with self.assertRaises(ValueError):
            timing.ledger(spots, shares[:, :-1], premium, K, r, T)

    def test_band_projection_and_review_dates(self):
        delta = np.array([[0.4, 0.45, 0.8, 0.7, 0.3, 0.15, 0.55]])
        np.testing.assert_allclose(
            timing.positions(delta, width=0.1), [[0.4, 0.4, 0.7, 0.7, 0.4, 0.25, 0.45]]
        )
        np.testing.assert_allclose(
            timing.positions(delta, every=2, width=0.1), [[0.4, 0.4, 0.7, 0.7, 0.4, 0.4, 0.45]]
        )
        np.testing.assert_array_equal(timing.positions(delta), delta)
        for kwargs in [dict(every=0), dict(width=-1), dict(width=np.nan)]:
            with self.assertRaises(ValueError):
                timing.positions(delta, **kwargs)
        dates = np.arange(256.0, dtype=float)[None, :]
        for offset in range(4):
            actual = phase.offset_positions(dates, offset)[0]
            idx = np.flatnonzero(np.diff(actual, prepend=-1))
            np.testing.assert_array_equal(idx, [0, *range(4 + offset, 256, 4)])
            self.assertEqual(len(idx), 64)
            np.testing.assert_array_equal(actual, np.repeat(idx, np.diff(np.r_[idx, 256])))
        np.testing.assert_array_equal(
            phase.offset_positions(dates, 0), timing.positions(dates, every=4)
        )
        with self.assertRaises(ValueError):
            phase.offset_positions(dates, 4)

    def test_single_break_by_exhaustive_splits(self):
        rng = np.random.default_rng(705)
        a, b = rng.integers(0, 5, size=(2, 20, 9)).astype(float)
        a[0] = b[0] = 0.0
        a[1] = 2 * b[1]
        a[:, :2] = b[:, :2] = 0.0

        # Independently solve the two-date problem at every possible split.
        def blocks(v, j):
            return np.column_stack([v[:, :j].sum(1), v[:, j:].sum(1)])

        values = [exposure_support(blocks(a, j), blocks(b, j)) for j in range(1, a.shape[1])]
        exact = np.max(values, axis=0)
        np.testing.assert_allclose(timing.single_break(a, b), exact, atol=1e-13)
        self.assertTrue((exact <= exposure_support(a, b) + 1e-13).all())

    def test_settled_templates_by_direct_repricing(self):
        rng = np.random.default_rng(167)
        a, b = rng.random((2, 12, 4))
        x, y = rng.normal(size=(2, 12))
        c = timing.shape_coeff(a, b, x, y)
        np.testing.assert_allclose(c.sum(axis=1), 0.0, atol=2e-15)
        w = a + b
        # The maximum over all binary calendars is also the box support.
        hits = []
        for z in np.array(list(product([0.0, 1.0], repeat=4))):
            u = z - ((w @ z) / w.sum(axis=1))[:, None]
            da, db = (np.sum(v * u, axis=1) for v in (a, b))
            np.testing.assert_allclose(da + db, 0.0, atol=2e-15)
            hit = y * y - x * x - ((y - db) ** 2 - (x - da) ** 2)
            np.testing.assert_allclose(hit, c @ z, atol=1e-14)
            hits.append(hit)
        np.testing.assert_allclose(np.max(hits, axis=0), 0.5 * np.abs(c).sum(axis=1))
        self.assertAlmostEqual(
            max(np.mean(hit) for hit in hits), 0.5 * np.abs(c.mean(axis=0)).sum()
        )

    def test_phase_projection_averages_only_the_63_review_blocks(self):
        rng = np.random.default_rng(116)
        c = rng.normal(size=(7, 257))
        rotated = []
        for k in range(4):
            copy = c.copy()
            for j in range(4, 256, 4):
                copy[:, j : j + 4] = np.roll(c[:, j : j + 4], k, axis=1)
            rotated.append(copy)
        projected = phase.project(c)
        np.testing.assert_allclose(projected, np.mean(rotated, axis=0), atol=1e-15)
        np.testing.assert_allclose(phase.project(projected), projected)
        self.assertTrue((np.abs(projected).sum(1) <= np.abs(c).sum(1)).all())

    def test_pilot_selection_and_pathwise_standard_errors(self):
        rng = np.random.default_rng(128)
        s = 100 * np.exp(rng.normal(size=(11, 257)) * 0.02)
        d = rng.uniform(0.25, 0.75, (11, 256))
        terms = (7.0, 100.0, 0.02, 1.0)
        cfg = dict(selection_bp=12, fees_bp=[10], widths=[0.0, 0.04, 0.1], pilot=len(s))
        batches = [(s[:3], d[:3], terms), (s[3:], d[3:], terms)]
        with patch.object(timing, "paths", return_value=batches):
            width, mse, shapes = timing.train({}, cfg)
            data = timing.evaluate({}, cfg, "base", width, shapes)
        books = [timing.ledger(s, timing.positions(d, width=w), *terms) for w in cfg["widths"]]
        direct = [np.mean(book.error(12) ** 2) for book in books]
        np.testing.assert_allclose(mse, direct)
        self.assertEqual(width, cfg["widths"][np.argmin(direct)])
        for (policy, fee), mat in data.items():
            # Only in this fixture do pilot and evaluation paths coincide.
            # The pilot-optimal shape then attains the pooled support.
            a = books[0] if policy == "frequent" else books[np.argmin(direct)]
            b = timing.ledger(s, timing.positions(d, every=4), *terms)
            x, y = a.error(fee), b.error(fee)
            c = timing.shape_coeff(a.load, b.load, x, y)
            self.assertAlmostEqual(mat[:, 2].mean(), 0.5 * abs(c.mean(axis=0)).sum())
            reports = list(timing.record("base", policy, fee, mat, 4.0, 0.1))
            self.assertEqual([r["resolution"] for r in reports], list(timing.SETS))
            for j, report in enumerate(reports):
                adverse = y * y - x * x - 4 * abs(x + y) * mat[:, j + 4]
                self.assertAlmostEqual(report["worst"], adverse.mean())
                self.assertAlmostEqual(report["worst_se"], adverse.std(ddof=1) / np.sqrt(len(s)))

    def test_frozen_fees_and_settled_fees_are_distinct(self):
        rng = np.random.default_rng(11)
        s = 100 * np.exp(rng.normal(size=(6, 257)) * 0.03)
        d = rng.uniform(0.2, 0.8, size=(6, 256))
        terms = (7.0, 100.0, 0.02, 1.0)
        shapes = [np.arange(257) % 2, np.arange(257) % 3 == 0]
        frozen = [shapes[0] - 0.2, shapes[1] - 0.7]
        with patch.object(phase, "paths", return_value=[(s, d, terms)]):
            coeff, exposure, data = phase.evaluate_phase({}, {"paths": 6}, "test", shapes, frozen)
        self.assertEqual(data.shape, (6, 4, 8))
        a = timing.ledger(s, d, *terms)
        for j in range(4):
            b = timing.ledger(s, phase.offset_positions(d, j), *terms)
            np.testing.assert_allclose(exposure[j], (a.load + b.load).mean(0))
            for k, u in enumerate(frozen):
                fees = 10 + 4 * u
                x, y = (v.gross - v.load @ fees for v in (a, b))
                np.testing.assert_allclose(
                    data[:, j, 0] - data[:, j, 4 + 2 * k], y * y - x * x, atol=1e-11
                )
                np.testing.assert_allclose(data[:, j, 5 + 2 * k], (a.load + b.load) @ (4 * u))
                self.assertAlmostEqual(data[:, j, 2 + k].mean(), coeff[j] @ shapes[k])


class PublishedTimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = json.loads((ROOT / "configs/timing.json").read_text())
        cls.comparisons = {
            (r["panel"], r["policy"], int(r["fee_bp"]), r["resolution"]): r
            for r in rows("comparisons.csv")
        }

    def test_comparison_design_and_envelopes(self):
        cfg, data = self.cfg, self.comparisons
        self.assertEqual(json.loads((OUT / "design.json").read_text()), cfg)
        self.assertEqual(len(rows("comparisons.csv")), 72)
        self.assertEqual(
            set(data), set(product(timing.PANELS, timing.POLICIES, cfg["fees_bp"], timing.SETS))
        )
        h = cfg["stress_bp"]
        eps = np.sqrt(np.log(2 * len(data) / cfg["alpha"]) / (2 * cfg["paths"]))
        for key, row in data.items():
            r = {k: float(v) for k, v in row.items() if k not in ("panel", "policy", "resolution")}
            self.assertEqual(r["n"], cfg["paths"])
            self.assertAlmostEqual(r["dkw"], eps)
            self.assertAlmostEqual(r["gap"], r["rmse_b"] ** 2 - r["rmse_a"] ** 2)
            self.assertAlmostEqual(r["worst"], r["gap"] - h * r["slope"])
            self.assertAlmostEqual(r["best"], r["gap"] + h * r["slope"])
            self.assertAlmostEqual(r["fitted_gap"], r["gap"] - h * r["fitted_slope"])
            self.assertAlmostEqual(r["break_even_bp"] * r["slope"], max(0.0, r["gap"]))
            unrestricted = data[(*key[:3], "dates")]
            self.assertLessEqual(r["slope"], float(unrestricted["slope"]) + 1e-12)
            self.assertLessEqual(abs(r["fitted_slope"]), r["hindsight_shape_slope"])
            self.assertLessEqual(r["hindsight_shape_slope"], float(unrestricted["slope"]))
            self.assertTrue(
                0 <= float(unrestricted["stable_win"]) <= r["stable_win"] <= r["nominal_win"] <= 1
            )

    def test_stress_curves_and_paired_changes(self):
        data = self.comparisons
        curves = rows("curves.csv")
        for p, f, resolution in product(timing.POLICIES, self.cfg["fees_bp"], timing.SETS):
            ref = data["base", p, f, resolution]
            series = [
                r
                for r in curves
                if (r["policy"], int(r["fee_bp"]), r["resolution"]) == (p, f, resolution)
            ]
            grid = np.array([float(r["h_bp"]) for r in series])
            np.testing.assert_array_equal(grid, np.arange(0, f + 0.25, 0.25))
            np.testing.assert_allclose(
                [float(r["gap"]) for r in series],
                float(ref["gap"]) - grid * float(ref["slope"]),
                atol=1e-14,
            )
            stable = np.array([float(r["stable_win"]) for r in series])
            self.assertTrue((np.diff(stable) <= 0).all())
            self.assertEqual(stable[0], float(ref["nominal_win"]))
            self.assertEqual(stable[grid == self.cfg["stress_bp"]].item(), float(ref["stable_win"]))
        sensitivity = rows("sensitivity.csv")
        self.assertEqual(len(sensitivity), 48)
        for row in sensitivity:
            key = row["policy"], int(row["fee_bp"]), row["resolution"]
            expected = float(data[row["panel"], *key]["worst"]) - float(data["base", *key]["worst"])
            self.assertAlmostEqual(float(row["change"]), expected)

    def test_phase_tables_reconstruct_template_estimates(self):
        dates = np.genfromtxt(OUT / "phase_dates.csv", names=True, delimiter=",")
        np.testing.assert_array_equal(dates["date"], np.arange(257))
        means = np.mean([dates[k] for k in ("fixed", "phase1", "phase2", "phase3")], axis=0)
        np.testing.assert_allclose(dates["mixed"], means, atol=1e-15)
        np.testing.assert_allclose(dates["projected"], phase.project(dates["fixed"]))
        table = {r["schedule"]: r for r in rows("phase.csv")}
        for schedule in ["fixed", "mixed", "mixed_minus_fixed"]:
            r = table[schedule]
            self.assertEqual(int(r["n"]), self.cfg["paths"])
            c = (
                dates["mixed"] - dates["fixed"]
                if schedule == "mixed_minus_fixed"
                else dates[schedule]
            )
            self.assertAlmostEqual(c.sum(), 0.0)
            for label in ("fixed", "mixed"):
                z = dates[label + "_pilot"]
                self.assertTrue(np.isin(z, [0, 1]).all())
                self.assertAlmostEqual(c @ z, float(r[label + "_template"]))
            for k in ("pathwise_slope", "fixed_template", "mixed_template"):
                self.assertAlmostEqual(float(r[k + "_gap"]), float(r["gap"]) - 4 * float(r[k]))
        for field in table["fixed"]:
            if field not in ("schedule", "n") and not field.endswith("_se"):
                self.assertAlmostEqual(
                    float(table["mixed_minus_fixed"][field]),
                    float(table["mixed"][field]) - float(table["fixed"][field]),
                )
        checks = rows("phase_checks.csv")
        self.assertEqual(len(checks), 6)
        for r in checks:
            fixed, mixed = float(r["fixed"]), float(r["mixed"])
            self.assertAlmostEqual(float(r["change"]), mixed - fixed)
            self.assertAlmostEqual(float(r["reduction"]), 1 - mixed / fixed)
            if r["panel"] == "base":
                key = "fixed_template" if r["template"] == "original" else "mixed_template"
                self.assertAlmostEqual(fixed, float(table["fixed"]["fixed_template"]))
                self.assertAlmostEqual(mixed, float(table["mixed"][key]))
                if r["template"] == "original":
                    self.assertAlmostEqual(
                        float(r["se"]), float(table["mixed_minus_fixed"][key + "_se"])
                    )

    def test_paper_figures_match_the_recorded_data(self):
        article = (ROOT / "paper/timing.tex").read_text()
        for index, row in enumerate(rows("aggregation.csv")):
            coords = "/".join(f"{float(row[c]):.6f}" for c in ["lower", "upper", "constant"])
            self.assertIn(f"{row['blocks']}/{4-index}/{coords}", article)
            self.assertIn(f"({float(row['observed']):.6f}," + r"\y)", article.replace("(-.", "(-0."))
            self.assertLessEqual(float(row["lower"]), float(row["observed"]))
            self.assertLessEqual(float(row["observed"]), float(row["upper"]))
            self.assertLessEqual(float(row["upper"]), float(row["constant"]))
        for index, row in enumerate(rows("phase_dates.csv")[120:140]):
            for schedule in ["fixed", "mixed"]:
                self.assertIn(f"({index},{1000*float(row[schedule]):.5f})", article)
        for row in rows("phase_checks.csv"):
            if row["template"] == "refit":
                self.assertIn(f"{100*float(row['reduction']):.2f}" + r"\%", article)
                self.assertIn(f"{float(row['frozen_hit_mixed']):.4f}", article)
        self.assertEqual(self.cfg, json.loads((OUT / "design.json").read_text()))

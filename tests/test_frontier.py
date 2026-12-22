"""Regression tests for the paired hedge comparison."""
import csv
from pathlib import Path
import unittest

import numpy as np

from scripts.hedge_frontier import coefficients, paired_estimates, switches


class FrontierTests(unittest.TestCase):
    def test_pathwise_fee_curve(self):
        x = np.array([-3., 1., 4.])
        d = np.array([.02, .04, .01])
        coeff = coefficients(x, x - 20*d, 20)
        np.testing.assert_allclose(coeff @ [1, 7, 49], (x - 7*d)**2)

    def test_only_interior_crossings(self):
        self.assertEqual(switches([-2, 1, 0]), [2])
        self.assertEqual(switches([1, -2, 1]), [])
        self.assertEqual(switches([0, -20, 1]), [])
        self.assertEqual(switches([0, 0, 0]), [])
        np.testing.assert_allclose(switches([6, -5, 1]), [2, 3])

    def test_paired_gap_and_root_uncertainty(self):
        # Two paths with mean gap (b-2)(b-4) and deviations ±b.
        rows = paired_estimates([[8, -5, 1], [8, -7, 1]])
        self.assertEqual([row[1] for row in rows if row[0] == 'fixed'], [0, 10, 12, 20])
        np.testing.assert_allclose(rows[2][2:5], [80., 12., 18.])
        self.assertIsNone(rows[2][-1])
        # At either root the paired SE is b. Divide by the absolute slope 2.
        roots = [row[1:] for row in rows if row[0] == 'root']
        np.testing.assert_allclose(roots, [[2, 0, 2, -2, 1], [4, 0, 4, 2, 2]], atol=1e-12)
        with self.assertRaises(ValueError):
            paired_estimates([[1, 0, 0]])

    def test_published_comparison(self):
        with Path('paper/frontier.csv').open() as f:
            data = {(r[0], int(r[1])): np.array(r[2:], float)
                    for r in list(csv.reader(f))[1:]}
        for stream, expected in [('hedging/paths', 10.92), ('hedging/replication', 12.76)]:
            gap = data[stream, 1] - data[stream, 4]
            root, = switches(gap)
            self.assertAlmostEqual(root, expected, places=2)
            self.assertLess(gap[0], 0)
            self.assertGreater(gap @ [1, 20, 400], 0)

    def test_against_original_simulations(self):
        with Path('paper/frontier.csv').open() as f:
            coeff = {int(r[1]): np.array(r[2:], float)
                     for r in csv.reader(f) if r[0] == 'hedging/paths'}
        with Path('research/baseline/hedging.csv').open() as f:
            rows = [r for r in csv.DictReader(f) if r['strategy'] == 'bs']
        self.assertEqual(len(rows), 16)
        for row in rows:
            fee = 10000 * float(row['cost_rate'])
            estimate = coeff[int(row['hedge_every'])] @ [1, fee, fee**2]
            self.assertAlmostEqual(estimate, float(row['rmse'])**2, places=9)

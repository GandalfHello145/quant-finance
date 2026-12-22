"""Integrity checks for the public explorer and its numerical inputs."""
import unittest
import numpy as np
from scripts.build_lab import BASE, GRID, ROOT, bundle, rows
from svlab.pricing import black_scholes_call


class LabTests(unittest.TestCase):
    def test_published_bundle_matches_source(self):
        self.assertEqual((ROOT / 'lab/index.html').read_text(), bundle())

    def test_surface_index_and_call_inversion(self):
        grid = rows(GRID)
        self.assertEqual([(int(r['strike']), int(r['months'])) for r in grid],
                         [(k, m) for m in range(3, 25) for k in range(70, 131)])
        k, t, price, vol = np.array([[float(r[key]) for key in
            ('strike', 'months', 'call', 'iv')] for r in grid]).T
        np.testing.assert_allclose(black_scholes_call(100, k, t/12, .02, vol),
                                   price, rtol=0, atol=4e-9)

    def test_original_grid_and_new_grid_agree(self):
        grid = rows(GRID)
        for row in rows(BASE / 'volatility_surface.csv'):
            strike, months = round(float(row['strike'])), round(12*float(row['maturity']))
            cell = grid[61*(months-3)+strike-70]
            self.assertAlmostEqual(float(cell['call']), float(row['price']), places=8)
            self.assertAlmostEqual(float(cell['iv']), float(row['implied_volatility']), places=8)

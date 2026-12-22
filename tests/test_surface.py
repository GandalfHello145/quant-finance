"""Check all 28 synthetic quotes in the published Heston surface."""
import json
from pathlib import Path
import unittest

import numpy as np

from svlab.models import HestonParams
from svlab.pricing import black_scholes_call, heston_call_adaptive


class SurfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        baseline = Path(__file__).resolve().parents[1] / "research" / "baseline"
        config = json.loads((baseline / "configuration.json").read_text())
        cls.spot, cls.rate = config["spot"], config["rate"]
        cls.params = HestonParams(**config["params"])
        cls.quotes = np.genfromtxt(baseline / "volatility_surface.csv",
                                   delimiter=",", names=True)

    def test_strikes_and_maturities(self):
        expected = [(t, k) for t in (0.25, 0.5, 1, 2) for k in range(70, 131, 10)]
        actual = sorted(zip(self.quotes["maturity"], self.quotes["strike"]))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)

    def test_implied_volatilities_recover_call_prices(self):
        q = self.quotes
        prices = black_scholes_call(self.spot, q["strike"], q["maturity"],
                                    self.rate, q["implied_volatility"])
        np.testing.assert_allclose(prices, q["price"], rtol=0, atol=1e-9)

    def test_fixed_grid_prices_against_adaptive_quadrature(self):
        for quote in self.quotes:
            k, t = quote["strike"], quote["maturity"]
            with self.subTest(strike=k, maturity=t):
                price, _ = heston_call_adaptive(self.spot, k, t, self.rate, self.params)
                self.assertAlmostEqual(price, quote["price"], delta=1e-8)

    def test_monthly_grid_matches_benchmarks_and_volatilities(self):
        path = Path(__file__).resolve().parents[1] / "research" / "surface.csv"
        grid = np.genfromtxt(path, delimiter=",", names=True)
        actual = list(zip(grid["months"], grid["strike"]))
        expected = [(m, k) for m in range(3, 25) for k in range(70, 131)]
        self.assertEqual(actual, expected)
        prices = black_scholes_call(self.spot, grid["strike"], grid["months"] / 12,
                                    self.rate, grid["iv"])
        np.testing.assert_allclose(prices, grid["call"], rtol=0, atol=4e-9)
        by_date = dict(zip(actual, grid))
        for quote in self.quotes:
            row = by_date[round(12 * quote["maturity"]), round(quote["strike"])]
            self.assertAlmostEqual(row["call"], quote["price"], places=8)
            self.assertAlmostEqual(row["iv"], quote["implied_volatility"], places=8)

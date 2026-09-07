"""Compile the optional C++ engine and check statistical, not RNG, parity.

The constant-variance test eliminates Heston time-discretization bias. C++ and
NumPy random streams are deliberately independent. No external market data or
network access is required; tests skip only if g++ is unavailable.
"""

import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


def analytic_call(spot, strike, rate, maturity, variance):
    """Independent scalar Black-Scholes formula, with annual variance input."""
    root_total_variance = math.sqrt(variance * maturity)
    d1 = (math.log(spot / strike) + (rate + 0.5 * variance) * maturity) / root_total_variance
    d2 = d1 - root_total_variance
    cdf = lambda x: 0.5 * math.erfc(-x / math.sqrt(2.0))
    return spot * cdf(d1) - strike * math.exp(-rate * maturity) * cdf(d2)


@unittest.skipUnless(shutil.which("g++"), "optional C++ tests require g++")
class TestCppParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="svlab-cpp-")
        cls.binary = Path(cls.temporary.name) / "heston_mc"
        result = subprocess.run(
            [
                shutil.which("g++"), "-O2", "-std=c++20", "-Wall", "-Wextra", "-Wpedantic",
                "-I", str(ROOT / "cpp" / "include"), str(ROOT / "cpp" / "src" / "main.cpp"),
                "-o", str(cls.binary),
            ],
            text=True, capture_output=True, check=False, timeout=60,
        )
        if result.returncode:
            cls.temporary.cleanup()
            raise RuntimeError(f"C++ compilation failed: {result.stderr}")

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def run_engine(self, *args):
        result = subprocess.run(
            [str(self.binary), *map(str, args)], capture_output=True, text=True,
            check=True, timeout=60,
        )
        return json.loads(result.stdout)

    def test_constant_variance_analytic_and_pair_count(self):
        result = self.run_engine(
            "--xi", 0, "--theta", 0.04, "--v0", 0.04, "--rate", 0.05,
            "--paths", 100000, "--steps", 8, "--seed", 12345,
        )
        exact = analytic_call(100, 100, 0.05, 1, 0.04)
        self.assertEqual(result["independent_pairs"], 50000)
        self.assertGreater(result["standard_error"], 0)
        self.assertAlmostEqual(result["deterministic_variance_exact_call"], exact, places=11)
        self.assertLess(abs(result["price"] - exact), 5 * result["standard_error"])
        self.assertLess(
            abs(result["discounted_stock_mean"] - 100),
            5 * result["discounted_stock_standard_error"],
        )
        self.assertAlmostEqual(
            result["confidence_95"][1] - result["price"],
            1.959963984540054 * result["standard_error"], places=12,
        )

    def test_reproducibility_and_cli_validation(self):
        args = ("--paths", 1000, "--steps", 8, "--seed", 31415)
        self.assertEqual(self.run_engine(*args), self.run_engine(*args))
        for args in (("--paths", "5"), ("--steps", "0"), ("--rho", "1.1"),
                     ("--v0", "-0.1"), ("--rate", "nan"), ("--seed", "-1"),
                     ("--paths", "10garbage"), ("--unknown", "1"), ("--xi",)):
            with self.subTest(args=args):
                result = subprocess.run(
                    [str(self.binary), *args], text=True, capture_output=True,
                    check=False, timeout=10,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("error:", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_python_cpp_statistical_consistency(self):
        import numpy as np
        from svlab.estimators import price_european_call_mc
        from svlab.models import HestonParams

        paths, steps = 60000, 8
        cpp = self.run_engine(
            "--xi", 0, "--theta", 0.04, "--v0", 0.04, "--rate", 0.05,
            "--paths", paths, "--steps", steps, "--seed", 8675309,
        )
        python = price_european_call_mc(
            100, 100, 1, 0.05, HestonParams(2, 0.04, 0, -0.7, 0.04),
            paths, steps, np.random.default_rng(271828), antithetic=True,
        )
        exact = analytic_call(100, 100, 0.05, 1, 0.04)
        self.assertEqual(cpp["independent_pairs"], python.n_independent)
        self.assertLess(abs(cpp["price"] - exact), 5 * cpp["standard_error"])
        self.assertLess(abs(python.estimate - exact), 5 * python.standard_error)
        # Independent runs: Var(C_cpp-C_python) = Var(C_cpp)+Var(C_python).
        combined_se = math.hypot(cpp["standard_error"], python.standard_error)
        self.assertLess(abs(cpp["price"] - python.estimate), 5 * combined_se)


if __name__ == "__main__":
    unittest.main()

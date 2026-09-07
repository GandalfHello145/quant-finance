"""Reproducibility and external-entrypoint checks, independent of pricing tests."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from svlab.config import load_config, validate_config
from svlab.provenance import random_stream, source_fingerprint, verify_manifest, write_manifest


class WorkflowTests(unittest.TestCase):
    def test_named_random_streams_do_not_depend_on_experiment_order(self):
        first = random_stream(42, "pricing").normal(size=100)
        random_stream(42, "new unrelated study").normal(size=10000)
        np.testing.assert_array_equal(first, random_stream(42, "pricing").normal(size=100))
        self.assertFalse(np.array_equal(first, random_stream(42,"hedging").normal(size=100)))

    def test_manifest_detects_tampering_and_missing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "result.csv").write_text("price\n8.0\n")
            source_hash, inventory = source_fingerprint()
            write_manifest(root, {"seed":42}, source_hash, inventory)
            self.assertEqual(verify_manifest(root), [])
            (root / "result.csv").write_text("price\n800.0\n")
            self.assertEqual(verify_manifest(root), ["result.csv"])
            (root / "result.csv").unlink()
            self.assertEqual(verify_manifest(root), ["result.csv"])

    def test_manifest_cannot_refer_outside_result_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifest.json").write_text(json.dumps({"artifacts":{"../secret":"fake"}}))
            self.assertIn("outside artifact directory", verify_manifest(root)[0])

    def test_declared_configs_and_fail_fast_validation(self):
        root = Path(__file__).resolve().parents[1]
        for name in ("quick", "research"):
            valid = load_config(root / "configs" / (name+".json"))
            for key, value in (("paths",7),("seed",True),("rate",float("nan")),
                               ("cost_rates",[-.01]),("hedge_frequencies",[100000])):
                broken = copy.deepcopy(valid)
                broken[key] = value
                with self.subTest(name=name,key=key), self.assertRaises(ValueError):
                    validate_config(broken)


if __name__ == "__main__":
    unittest.main()


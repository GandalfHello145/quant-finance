import json
import unittest
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from qf_lab.reporting.serialization import json_ready, write_json


@dataclass(frozen=True)
class Example:
    number: np.float64
    path: Path


class ReportingTests(unittest.TestCase):
    def test_json_ready_converts_scientific_values_and_nonfinite_numbers(self) -> None:
        value = {
            "dataclass": Example(np.float64(1.25), Path("result.csv")),
            "array": np.array([1, 2]),
            "series": pd.Series([np.nan, 3.0], index=["a", "b"]),
        }
        converted = json_ready(value)
        self.assertEqual(converted["dataclass"]["number"], 1.25)
        self.assertEqual(converted["dataclass"]["path"], "result.csv")
        self.assertEqual(converted["array"], [1, 2])
        self.assertIsNone(converted["series"]["a"])

    def test_write_json_is_strict_and_terminated(self) -> None:
        with TemporaryDirectory() as directory:
            path = write_json(Path(directory) / "value.json", {"x": np.float64(np.inf)})
            raw = path.read_text(encoding="utf-8")
            parsed = json.loads(raw)
        self.assertEqual(parsed, {"x": None})
        self.assertTrue(raw.endswith("\n"))


if __name__ == "__main__":
    unittest.main()

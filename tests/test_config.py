import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from qf_lab.config import ConfigurationError, config_from_mapping, load_config
from qf_lab.reproducibility import stable_hash


class ConfigTests(unittest.TestCase):
    def test_defaults_are_valid(self) -> None:
        config = config_from_mapping({})
        self.assertEqual(config.features.periods_per_year, 252)
        self.assertTrue(config.project.offline)
        self.assertTrue(config.inference.enabled)
        self.assertEqual(config.inference.benchmark, "buy_and_hold")

    def test_lists_are_normalised_to_tuples(self) -> None:
        config = config_from_mapping({"data": {"symbols": ["A", "B"]}})
        self.assertEqual(config.data.symbols, ("A", "B"))

    def test_invalid_confidence_rejected(self) -> None:
        with self.assertRaises(ConfigurationError):
            config_from_mapping({"risk": {"confidence_levels": [1.0]}})

    def test_invalid_enumerated_values_fail_closed(self) -> None:
        invalid = [
            {"data": {"source": "typo"}},
            {"data": {"missing_policy": "interpolate"}},
            {"features": {"return_type": "percentage"}},
            {"risk": {"var_methods": ["mystery"]}},
            {"portfolio": {"method": "magic"}},
            {"portfolio": {"covariance_method": "unknown"}},
            {"model": {"task": "ranking"}},
            {"model": {"models": ["oracle"], "backtest_model": None}},
            {"project": {"seed": -1}},
            {"risk": {"monte_carlo_paths": 1.5}},
            {"portfolio": {"risk_free_rate": float("nan")}},
            {"backtest": {"initial_capital": float("nan")}},
            {"backtest": {"target_volatility": float("nan")}},
            {"model": {"random_forest_estimators": 0}},
            {"model": {"target_symbol": ""}},
            {"inference": {"bootstrap_samples": 99}},
            {"inference": {"confidence_level": 1.0}},
            {"inference": {"expected_block_length": 0.5}},
            {"protfolio": {"method": "equal_weight"}},
        ]
        for mapping in invalid:
            with self.subTest(mapping=mapping), self.assertRaises(ConfigurationError):
                config_from_mapping(mapping)

    def test_backtest_model_must_be_predeclared(self) -> None:
        with self.assertRaises(ConfigurationError):
            config_from_mapping({"model": {"models": ["naive"], "backtest_model": "ridge"}})

    def test_one_period_model_backtest_requires_one_period_execution_lag(self) -> None:
        with self.assertRaisesRegex(ConfigurationError, "signal_lag=1"):
            config_from_mapping({"backtest": {"signal_lag": 2}})
        config = config_from_mapping(
            {
                "model": {"backtest_model": None},
                "backtest": {"signal_lag": 2},
            }
        )
        self.assertEqual(config.backtest.signal_lag, 2)

    def test_yaml_round_trip(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text("project:\n  seed: 7\ndata:\n  symbols: [A, B]\n", encoding="utf-8")
            config = load_config(path)
        self.assertEqual(config.project.seed, 7)
        self.assertEqual(config.data.symbols, ("A", "B"))

    def test_hash_independent_of_mapping_order(self) -> None:
        self.assertEqual(stable_hash({"a": 1, "b": 2}), stable_hash({"b": 2, "a": 1}))


if __name__ == "__main__":
    unittest.main()

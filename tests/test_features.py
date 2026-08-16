from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal
from qf_lab.data import generate_synthetic_prices
from qf_lab.features import (
    arithmetic_returns,
    build_return_prediction_dataset,
    build_supervised_dataset,
    forward_return_targets,
    lagged_features,
    log_returns,
    rolling_features,
    technical_features,
)


class ReturnTests(unittest.TestCase):
    def setUp(self) -> None:
        self.prices = pd.DataFrame(
            {"A": [100.0, 110.0, 99.0], "B": [50.0, 50.0, 55.0]},
            index=pd.date_range("2024-01-01", periods=3, tz="UTC"),
        )

    def test_arithmetic_returns_follow_ratio_definition(self) -> None:
        result = arithmetic_returns(self.prices)
        np.testing.assert_allclose(result["A"].to_numpy(), [0.10, -0.10])
        np.testing.assert_allclose(result["B"].to_numpy(), [0.0, 0.10])

    def test_log_returns_telescope(self) -> None:
        result = log_returns(self.prices)
        total = float(result["A"].sum())
        self.assertAlmostEqual(total, np.log(99.0 / 100.0), places=14)


class LeakageResistantFeatureTests(unittest.TestCase):
    def test_lagged_feature_never_reads_current_row(self) -> None:
        index = pd.date_range("2024-01-01", periods=6, tz="UTC")
        values = pd.DataFrame({"x": np.arange(6.0)}, index=index)
        original = lagged_features(values, lags=(1, 3))

        changed = values.copy()
        changed.loc[index[4] :, "x"] = 10_000.0
        recalculated = lagged_features(changed, lags=(1, 3))
        assert_series_equal(original.loc[index[4]], recalculated.loc[index[4]])

    def test_rolling_feature_uses_only_strictly_prior_values(self) -> None:
        index = pd.date_range("2024-01-01", periods=4, tz="UTC")
        values = pd.DataFrame({"x": [1.0, 2.0, 3.0, 100.0]}, index=index)
        features = rolling_features(
            values,
            windows=(2,),
            statistics=("mean", "std"),
            information_lag=1,
        )
        self.assertAlmostEqual(features.loc[index[2], "x__rolling_mean_2"], 1.5)
        self.assertAlmostEqual(
            features.loc[index[2], "x__rolling_std_2"],
            np.sqrt(0.5),
        )

    def test_technical_feature_at_t_is_invariant_to_price_at_t_and_after(self) -> None:
        prices = generate_synthetic_prices(symbols=("A",), periods=100, seed=91)
        original = technical_features(prices, windows=(5, 21))
        cutoff = prices.index[70]

        changed_prices = prices.copy()
        changed_prices.loc[cutoff:, "A"] *= 3.0
        recalculated = technical_features(changed_prices, windows=(5, 21))
        assert_series_equal(original.loc[cutoff], recalculated.loc[cutoff])

    def test_nonpositive_or_zero_information_lags_are_rejected(self) -> None:
        index = pd.date_range("2024-01-01", periods=3, tz="UTC")
        values = pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=index)
        with self.assertRaises(ValueError):
            lagged_features(values, lags=(0,))
        with self.assertRaises(ValueError):
            rolling_features(values, windows=(2,), information_lag=0)


class TargetTests(unittest.TestCase):
    def test_forward_arithmetic_target_has_correct_alignment(self) -> None:
        index = pd.date_range("2024-01-01", periods=4, tz="UTC")
        prices = pd.DataFrame({"A": [100.0, 110.0, 121.0, 133.1]}, index=index)
        targets = forward_return_targets(
            prices,
            horizon=2,
            method="arithmetic",
        )
        self.assertAlmostEqual(targets.iloc[0, 0], 0.21)
        self.assertAlmostEqual(targets.iloc[1, 0], 0.21)
        self.assertTrue(targets.iloc[-2:, 0].isna().all())

    def test_supervised_alignment_removes_rows_missing_on_either_side(self) -> None:
        index = pd.date_range("2024-01-01", periods=4, tz="UTC")
        features = pd.DataFrame({"feature": [np.nan, 1.0, 2.0, 3.0]}, index=index)
        targets = pd.DataFrame({"target": [0.1, 0.2, 0.3, np.nan]}, index=index)
        dataset = build_supervised_dataset(features, targets)
        self.assertEqual(dataset.features.index.tolist(), index[1:3].tolist())
        self.assertFalse(dataset.frame.isna().any().any())

    def test_end_to_end_dataset_is_complete_and_time_aligned(self) -> None:
        prices = generate_synthetic_prices(symbols=("A", "B"), periods=180, seed=19)
        dataset = build_return_prediction_dataset(
            prices,
            horizon=5,
            lags=(1, 2, 5),
            rolling_windows=(5, 21),
        )
        self.assertGreater(len(dataset.features), 100)
        self.assertEqual(dataset.features.index.tolist(), dataset.targets.index.tolist())
        assert dataset.label_end_times is not None
        self.assertEqual(dataset.label_end_times.index.tolist(), dataset.features.index.tolist())
        for timestamp, label_end in dataset.label_end_times.items():
            self.assertEqual(label_end, prices.index[prices.index.get_loc(timestamp) + 5])
        self.assertFalse(dataset.frame.isna().any().any())

    def test_future_price_changes_do_not_change_earlier_features(self) -> None:
        prices = generate_synthetic_prices(symbols=("A",), periods=150, seed=29)
        original = build_return_prediction_dataset(
            prices,
            rolling_windows=(5, 21),
        )
        cutoff = prices.index[110]
        changed = prices.copy()
        changed.loc[cutoff:, "A"] *= 1.8
        recalculated = build_return_prediction_dataset(
            changed,
            rolling_windows=(5, 21),
        )
        earlier = original.features.index[original.features.index <= cutoff]
        assert_frame_equal(
            original.features.loc[earlier],
            recalculated.features.loc[earlier],
        )


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np
import pandas as pd
from qf_lab.strategies import (
    BuyAndHoldStrategy,
    MeanReversionStrategy,
    MovingAverageCrossoverStrategy,
    PredictionWeightStrategy,
    buy_and_hold_weights,
    mean_reversion_weights,
    moving_average_crossover_weights,
    prediction_weights,
    volatility_target_weights,
)


class StrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.index = pd.date_range("2024-01-01", periods=8, freq="D")
        self.prices = pd.DataFrame(
            {
                "A": [1, 2, 3, 4, 5, 6, 7, 8],
                "B": [8, 7, 6, 5, 4, 3, 2, 1],
            },
            index=self.index,
            dtype=float,
        )

    def test_buy_and_hold_has_only_one_rebalance_instruction(self) -> None:
        weights = buy_and_hold_weights(self.prices)
        np.testing.assert_allclose(weights.iloc[0], [0.5, 0.5])
        self.assertTrue(weights.iloc[1:].isna().all().all())
        pd.testing.assert_frame_equal(weights, BuyAndHoldStrategy().generate(self.prices))

    def test_moving_average_crossover_is_causal_and_normalised(self) -> None:
        weights = moving_average_crossover_weights(
            self.prices, short_window=2, long_window=3, long_short=True
        )
        self.assertTrue(weights.iloc[:2].isna().all().all())
        np.testing.assert_allclose(weights.iloc[2], [0.5, -0.5])
        self.assertAlmostEqual(float(weights.iloc[2].abs().sum()), 1.0)
        class_weights = MovingAverageCrossoverStrategy(
            short_window=2, long_window=3, long_short=True
        ).generate(self.prices)
        pd.testing.assert_frame_equal(weights, class_weights)

    def test_mean_reversion_shortens_high_and_buys_low(self) -> None:
        weights = mean_reversion_weights(self.prices, lookback=3, entry_z=0.5, long_short=True)
        self.assertLess(weights.iloc[-1, 0], 0.0)
        self.assertGreater(weights.iloc[-1, 1], 0.0)
        class_weights = MeanReversionStrategy(lookback=3, entry_z=0.5).generate(self.prices)
        pd.testing.assert_frame_equal(weights, class_weights)

    def test_prediction_weights_are_inverse_vol_scaled_and_capped(self) -> None:
        predictions = pd.DataFrame([[4.0, 1.0]], index=[self.index[0]], columns=["A", "B"])
        volatility = pd.DataFrame(
            [[1.0, 1.0]], index=predictions.index, columns=predictions.columns
        )
        weights = prediction_weights(
            predictions,
            volatility=volatility,
            max_weight=0.6,
            gross_exposure=1.0,
        )
        np.testing.assert_allclose(weights.iloc[0], [0.6, 0.4])
        class_weights = PredictionWeightStrategy(max_weight=0.6).generate(predictions, volatility)
        pd.testing.assert_frame_equal(weights, class_weights)

    def test_market_neutral_prediction_weights_remain_neutral_after_cap(self) -> None:
        predictions = pd.DataFrame(
            [[10.0, 1.0, -2.0]],
            index=[self.index[0]],
            columns=["A", "B", "C"],
        )
        weights = prediction_weights(
            predictions,
            market_neutral=True,
            max_weight=0.4,
            gross_exposure=1.0,
        )
        self.assertAlmostEqual(float(weights.iloc[0].sum()), 0.0, places=12)
        self.assertLessEqual(float(weights.iloc[0].abs().max()), 0.4 + 1e-12)
        self.assertAlmostEqual(float(weights.iloc[0].abs().sum()), 0.8, places=12)

    def test_market_neutral_requires_long_short_weights(self) -> None:
        predictions = pd.DataFrame([[1.0, -1.0]], columns=["A", "B"])
        with self.assertRaisesRegex(ValueError, "long_short"):
            prediction_weights(predictions, market_neutral=True, long_short=False)

    def test_market_neutral_validates_exposure_and_cap(self) -> None:
        predictions = pd.DataFrame([[1.0, -1.0]], columns=["A", "B"])
        with self.assertRaisesRegex(ValueError, "gross_exposure"):
            prediction_weights(predictions, market_neutral=True, gross_exposure=0.0)
        with self.assertRaisesRegex(ValueError, "max_weight"):
            prediction_weights(predictions, market_neutral=True, max_weight=1.1)

    def test_volatility_target_is_prefix_invariant(self) -> None:
        rng = np.random.default_rng(4)
        returns = pd.DataFrame(
            rng.normal(0.0, 0.01, size=(8, 2)), index=self.index, columns=["A", "B"]
        )
        raw = pd.DataFrame(0.5, index=self.index, columns=["A", "B"])
        baseline = volatility_target_weights(
            raw, returns, lookback=3, min_periods=2, target_volatility=0.1
        )
        changed = returns.copy()
        changed.iloc[-1] = [10.0, -10.0]
        rerun = volatility_target_weights(
            raw, changed, lookback=3, min_periods=2, target_volatility=0.1
        )
        pd.testing.assert_frame_equal(baseline.iloc[:-1], rerun.iloc[:-1])


if __name__ == "__main__":
    unittest.main()

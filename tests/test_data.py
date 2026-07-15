from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

import pandas as pd
from pandas.testing import assert_frame_equal
from qf_lab.data import (
    PriceDataError,
    SyntheticMarketConfig,
    clean_price_frame,
    generate_regime_switching_market,
    generate_synthetic_prices,
    load_csv_prices,
    load_yfinance_prices,
    validate_price_frame,
)


class SyntheticMarketTests(unittest.TestCase):
    def test_same_configuration_is_exactly_reproducible(self) -> None:
        config = SyntheticMarketConfig(periods=120, seed=42)
        first = generate_regime_switching_market(config)
        second = generate_regime_switching_market(config)

        assert_frame_equal(first.prices, second.prices)
        assert_frame_equal(first.log_returns, second.log_returns)
        pd.testing.assert_series_equal(first.regimes, second.regimes)
        self.assertTrue((first.prices > 0.0).all().all())
        self.assertEqual(str(first.prices.index.tz), "UTC")

    def test_contemporaneous_innovations_have_requested_correlation(self) -> None:
        config = SyntheticMarketConfig(
            symbols=("A", "B"),
            periods=5_000,
            seed=7,
            annual_drifts=0.0,
            annual_volatilities=0.2,
            correlation=0.65,
            transition_matrix=((1.0,),),
            regime_drift_multipliers=(1.0,),
            regime_volatility_multipliers=(1.0,),
            regime_names=("single",),
        )
        market = generate_regime_switching_market(config)
        observed = float(market.log_returns.corr().loc["A", "B"])
        self.assertAlmostEqual(observed, 0.65, delta=0.04)

    def test_stress_regime_has_larger_realized_variance(self) -> None:
        market = generate_regime_switching_market(SyntheticMarketConfig(periods=4_000, seed=11))
        states = market.regimes.iloc[1:]
        squared = market.log_returns["ALPHA"].pow(2)
        calm_variance = float(squared.loc[states == "calm"].mean())
        stress_variance = float(squared.loc[states == "stress"].mean())
        self.assertGreater(stress_variance, 4.0 * calm_variance)

    def test_invalid_correlation_is_rejected(self) -> None:
        config = SyntheticMarketConfig(
            correlation=((1.0, 1.2, 0.0), (1.2, 1.0, 0.0), (0.0, 0.0, 1.0))
        )
        with self.assertRaises(ValueError):
            generate_regime_switching_market(config)

    def test_convenience_generator_handles_arbitrary_symbol_count(self) -> None:
        prices = generate_synthetic_prices(symbols=("ONLY",), periods=20, seed=3)
        self.assertEqual(prices.shape, (20, 1))
        self.assertEqual(list(prices.columns), ["ONLY"])


class PriceValidationTests(unittest.TestCase):
    def test_strict_validation_rejects_duplicates_and_nonpositive_prices(self) -> None:
        duplicate = pd.DataFrame(
            {"A": [1.0, 2.0]},
            index=["2024-01-01", "2024-01-01"],
        )
        with self.assertRaises(PriceDataError):
            validate_price_frame(duplicate)

        nonpositive = pd.DataFrame(
            {"A": [1.0, 0.0]},
            index=["2024-01-01", "2024-01-02"],
        )
        with self.assertRaises(PriceDataError):
            validate_price_frame(nonpositive)

    def test_cleaning_sorts_coerces_and_bounded_forward_fills(self) -> None:
        dirty = pd.DataFrame(
            {"A": ["3.0", None, "1.0"]},
            index=["2024-01-03", "2024-01-02", "2024-01-01"],
        )
        clean = clean_price_frame(
            dirty,
            missing_policy="ffill",
            forward_fill_limit=1,
        )
        self.assertEqual(clean["A"].tolist(), [1.0, 1.0, 3.0])
        self.assertTrue(clean.index.is_monotonic_increasing)
        self.assertEqual(str(clean.index.tz), "UTC")

    def test_forward_fill_does_not_hide_a_long_gap(self) -> None:
        dirty = pd.DataFrame(
            {"A": [1.0, None, None, 4.0]},
            index=pd.date_range("2024-01-01", periods=4),
        )
        with self.assertRaises(PriceDataError):
            clean_price_frame(
                dirty,
                missing_policy="ffill",
                forward_fill_limit=1,
            )


class LoaderTests(unittest.TestCase):
    def test_wide_csv_loader(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wide.csv"
            path.write_text(
                "date,A,B\n2024-01-02,102,201\n2024-01-01,100,200\n",
                encoding="utf-8",
            )
            frame = load_csv_prices(path)

        self.assertEqual(frame.shape, (2, 2))
        self.assertEqual(frame.iloc[0].tolist(), [100.0, 200.0])
        self.assertEqual(str(frame.index.tz), "UTC")

    def test_long_csv_loader(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "long.csv"
            path.write_text(
                "when,ticker,close\n"
                "2024-01-01,A,100\n"
                "2024-01-01,B,200\n"
                "2024-01-02,A,101\n"
                "2024-01-02,B,202\n",
                encoding="utf-8",
            )
            frame = load_csv_prices(
                path,
                date_column="when",
                symbol_column="ticker",
                price_column="close",
            )

        self.assertEqual(list(frame.columns), ["A", "B"])
        self.assertEqual(frame.loc[pd.Timestamp("2024-01-02", tz="UTC"), "B"], 202.0)

    def test_yfinance_adapter_can_be_tested_without_network(self) -> None:
        columns = pd.MultiIndex.from_product([["Close"], ["AAA", "BBB"]])
        raw = pd.DataFrame(
            [[10.0, 20.0], [11.0, 19.0]],
            index=pd.date_range("2024-01-01", periods=2),
            columns=columns,
        )
        received: dict[str, Any] = {}

        def fake_download(**kwargs: Any) -> pd.DataFrame:
            received.update(kwargs)
            return raw

        frame = load_yfinance_prices(
            ["AAA", "BBB"],
            start="2024-01-01",
            end="2024-01-03",
            downloader=fake_download,
        )
        self.assertEqual(list(frame.columns), ["AAA", "BBB"])
        self.assertEqual(received["tickers"], ["AAA", "BBB"])
        self.assertFalse(received["threads"])

    def test_yfinance_adapter_rejects_missing_requested_symbol(self) -> None:
        columns = pd.MultiIndex.from_product([["Close"], ["AAA"]])
        raw = pd.DataFrame(
            [[10.0], [11.0]],
            index=pd.date_range("2024-01-01", periods=2),
            columns=columns,
        )

        with self.assertRaisesRegex(PriceDataError, "omitted requested symbols"):
            load_yfinance_prices(
                ["AAA", "BBB"],
                start="2024-01-01",
                end="2024-01-03",
                downloader=lambda **_: raw,
            )


if __name__ == "__main__":
    unittest.main()

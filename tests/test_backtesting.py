import unittest

import numpy as np
import pandas as pd
from qf_lab.backtesting import (
    LinearCostModel,
    VectorizedBacktester,
    performance_metrics,
)


class BacktestingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.index = pd.date_range("2024-01-01", periods=5, freq="D")

    def test_signal_is_lagged_before_earning_returns(self) -> None:
        returns = pd.DataFrame({"A": [0.10] * 5}, index=self.index)
        weights = pd.DataFrame({"A": [1.0] * 5}, index=self.index)
        result = VectorizedBacktester(signal_lag=1).run(returns, weights)
        self.assertEqual(result.gross_returns.iloc[0], 0.0)
        self.assertAlmostEqual(result.gross_returns.iloc[1], 0.10)
        self.assertEqual(result.executed_weights.iloc[0, 0], 0.0)
        self.assertEqual(result.executed_weights.iloc[1, 0], 1.0)

    def test_turnover_is_computed_from_drifted_weights(self) -> None:
        returns = pd.DataFrame({"A": [0.0, 0.10, 0.0, 0.0, 0.0], "B": [0.0] * 5}, index=self.index)
        weights = pd.DataFrame(0.5, index=self.index, columns=["A", "B"])
        result = VectorizedBacktester(signal_lag=1).run(returns, weights)
        expected = abs(0.5 - 0.55 / 1.05) + abs(0.5 - 0.5 / 1.05)
        self.assertAlmostEqual(result.turnover.iloc[2], expected)
        np.testing.assert_allclose(result.pretrade_weights.iloc[2], [0.55 / 1.05, 0.5 / 1.05])

    def test_nan_instruction_holds_buy_and_hold_without_rebalancing(self) -> None:
        returns = pd.DataFrame({"A": [0.0, 0.10, 0.10, 0.0, 0.0], "B": [0.0] * 5}, index=self.index)
        weights = pd.DataFrame(np.nan, index=self.index, columns=["A", "B"])
        weights.iloc[0] = [0.5, 0.5]
        result = VectorizedBacktester().run(returns, weights)
        self.assertAlmostEqual(result.turnover.iloc[1], 1.0)
        self.assertEqual(result.turnover.iloc[2], 0.0)
        np.testing.assert_allclose(result.executed_weights.iloc[2], result.pretrade_weights.iloc[2])

    def test_commission_and_slippage_reduce_equity(self) -> None:
        returns = pd.DataFrame({"A": [0.0] * 5}, index=self.index)
        weights = pd.DataFrame({"A": [1.0] * 5}, index=self.index)
        costs = LinearCostModel(transaction_cost_bps=80.0, slippage_bps=20.0)
        result = VectorizedBacktester(
            initial_capital=100_000.0, signal_lag=1, cost_model=costs
        ).run(returns, weights)
        self.assertAlmostEqual(result.equity_curve.iloc[1], 99_000.0)
        self.assertAlmostEqual(result.costs.iloc[1]["total"], 1_000.0)
        self.assertEqual(result.equity_curve.iloc[-1], result.equity_curve.iloc[1])

    def test_pre_return_cost_compounds_with_nonzero_gross_return(self) -> None:
        returns = pd.DataFrame({"A": [0.0, 0.10, 0.0, 0.0, 0.0]}, index=self.index)
        weights = pd.DataFrame({"A": [1.0] * 5}, index=self.index)
        costs = LinearCostModel(transaction_cost_bps=100.0)
        result = VectorizedBacktester(
            initial_capital=100_000.0, signal_lag=1, cost_model=costs
        ).run(returns, weights)
        self.assertAlmostEqual(result.gross_returns.iloc[1], 0.10)
        self.assertAlmostEqual(result.net_returns.iloc[1], 0.089)
        self.assertAlmostEqual(result.costs.iloc[1]["total"], 1_000.0)
        self.assertAlmostEqual(result.equity_curve.iloc[1], 108_900.0)

    def test_sortino_uses_all_periods_in_downside_deviation(self) -> None:
        values = np.array([0.10, -0.05, 0.02, -0.01])
        metrics = performance_metrics(values, periods_per_year=4)
        downside = np.sqrt(np.mean(np.minimum(values, 0.0) ** 2))
        expected = np.mean(values) / downside * np.sqrt(4.0)
        self.assertAlmostEqual(metrics["sortino"], expected)

    def test_current_return_does_not_enter_execution_volatility_estimate(self) -> None:
        returns = pd.DataFrame({"A": [0.01, -0.01, 0.02, 0.01, 0.0]}, index=self.index)
        weights = pd.DataFrame({"A": [1.0] * 5}, index=self.index)
        engine = VectorizedBacktester(
            target_volatility=0.1,
            volatility_lookback=3,
            volatility_min_periods=2,
            max_leverage=2.0,
        )
        baseline = engine.run(returns, weights)
        changed = returns.copy()
        changed.iloc[3, 0] = 0.90
        rerun = engine.run(changed, weights)
        self.assertAlmostEqual(
            baseline.executed_weights.iloc[3, 0], rerun.executed_weights.iloc[3, 0]
        )

    def test_partial_nan_target_is_rejected(self) -> None:
        returns = pd.DataFrame({"A": [0.0] * 5, "B": [0.0] * 5}, index=self.index)
        weights = pd.DataFrame({"A": [1.0] * 5, "B": [np.nan] * 5}, index=self.index)
        with self.assertRaisesRegex(ValueError, "partially missing"):
            VectorizedBacktester().run(returns, weights)

    def test_performance_and_summary_are_compounded(self) -> None:
        metrics = performance_metrics(np.array([0.10, -0.05]), periods_per_year=2)
        self.assertAlmostEqual(metrics["total_return"], 1.10 * 0.95 - 1.0)
        returns = pd.DataFrame({"A": [0.0, 0.01, 0.01, 0.0, 0.0]}, index=self.index)
        weights = pd.DataFrame({"A": [1.0] * 5}, index=self.index)
        result = VectorizedBacktester().run(returns, weights)
        self.assertAlmostEqual(result.summary()["terminal_equity"], result.equity_curve.iloc[-1])


if __name__ == "__main__":
    unittest.main()

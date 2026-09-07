import math
import unittest

import numpy as np

from svlab.hedging import simulate_hedge
from svlab.pricing import black_scholes_call


class HedgeAccountingTests(unittest.TestCase):
    def test_hand_computed_financing_and_all_three_cost_events(self):
        # Two one-year intervals; cash grows by 10% in each interval.
        spots = np.array([[100.0, 110.0, 90.0]])
        variances = np.full_like(spots, 0.04)

        def prescribed_delta(current_spot, current_variance, remaining):
            return 0.5 if remaining > 1.5 else 0.8

        common = dict(
            strike=100.0, maturity=2.0, rate=math.log(1.1),
            initial_premium=10.0, strategy=prescribed_delta,
            store_history=True,
        )
        result = simulate_hedge(spots, variances, cost_rate=0.01, **common)
        # C0 = 10 - 50 - .50 = -40.50.
        # C1 = -40.50 * 1.1 - .30*110 - .33 = -77.88.
        # CT = -77.88 * 1.1 + .80*90 - .72 = -14.388.
        np.testing.assert_allclose(result.pnl, [-14.388], atol=1e-12)
        np.testing.assert_allclose(result.terminal_wealth, [-14.388], atol=1e-12)
        np.testing.assert_allclose(result.transaction_costs, [1.55], atol=1e-12)
        np.testing.assert_allclose(result.turnover, [155.0], atol=1e-12)
        np.testing.assert_allclose(result.hedge_deltas, [[0.5, 0.8]])

        no_cost = simulate_hedge(spots, variances, cost_rate=0.0, **common)
        # Financed fee drag differs from the undiscounted sum of fees.
        financed_fees = 0.50 * 1.1**2 + 0.33 * 1.1 + 0.72
        np.testing.assert_allclose(no_cost.pnl - result.pnl, [financed_fees], atol=1e-12)

    def test_terminal_payoff_is_deducted_after_liquidation(self):
        spots = np.array([[100.0, 125.0], [100.0, 75.0]])
        result = simulate_hedge(
            spots, np.zeros_like(spots), strike=100.0, maturity=1.0,
            initial_premium=np.array([10.0, 12.0]),
            strategy=lambda s, v, tau: 0.5,
        )
        # Wealth = premium - 50 + .5*S_T; payoff = (S_T-100)+.
        np.testing.assert_allclose(result.terminal_wealth, [22.5, -0.5])
        np.testing.assert_allclose(result.pnl, [-2.5, -0.5])

    def test_final_partial_interval_and_no_terminal_delta(self):
        spots = np.array([[100.0, 110.0, 120.0, 130.0, 140.0, 150.0]])
        remaining_times = []

        def zero_delta(s, v, remaining):
            remaining_times.append(remaining)
            return 0.0

        result = simulate_hedge(
            spots, np.zeros_like(spots), strike=120.0, maturity=1.0,
            initial_premium=8.0, rate=0.1, strategy=zero_delta,
            hedge_every=2, store_history=True,
        )
        np.testing.assert_array_equal(result.hedge_indices, [0, 2, 4])
        np.testing.assert_allclose(remaining_times, [1.0, 0.6, 0.2])
        np.testing.assert_allclose(result.pnl, [8.0 * math.exp(0.1) - 30.0])

    def test_zero_volatility_riskless_hedge(self):
        rate, maturity, strike, steps = 0.04, 1.5, 100.0, 17
        time = np.linspace(0.0, maturity, steps + 1)
        initial_spots = np.array([80.0, 110.0])
        spots = initial_spots[:, None] * np.exp(rate * time[None, :])
        premium = black_scholes_call(initial_spots, strike, maturity, rate, 0.0)
        for every in (1, 4, 100):
            for strategy in ("bs", "instantaneous_vol"):
                with self.subTest(every=every, strategy=strategy):
                    result = simulate_hedge(
                        spots, np.zeros_like(spots), strike=strike,
                        maturity=maturity, initial_premium=premium, rate=rate,
                        strategy=strategy, hedge_vol=0.0, hedge_every=every,
                    )
                    np.testing.assert_allclose(result.pnl, 0.0, atol=2e-12)

    def test_future_suffix_cannot_change_earlier_hedge_positions(self):
        original = np.array([[100.0, 105.0, 102.0, 99.0, 95.0]])
        modified = original.copy()
        modified[:, 3:] = [140.0, 190.0]
        original_variance = np.full_like(original, 0.04)
        modified_variance = original_variance.copy()
        modified_variance[:, 3:] = [0.25, 0.36]
        common = dict(
            strike=100.0, maturity=1.0, initial_premium=8.0,
            strategy="instantaneous_vol", store_history=True,
        )
        first = simulate_hedge(original, original_variance, **common)
        second = simulate_hedge(modified, modified_variance, **common)
        np.testing.assert_array_equal(first.hedge_deltas[:, :3], second.hedge_deltas[:, :3])
        self.assertNotEqual(first.hedge_deltas[0, 3], second.hedge_deltas[0, 3])

    def test_nonnegative_costs_reduce_identical_strategy_pnl(self):
        spots = np.array([
            [100.0, 92.0, 108.0, 99.0],
            [100.0, 106.0, 104.0, 115.0],
        ])
        variances = np.full_like(spots, 0.04)
        common = dict(
            strike=100.0, maturity=1.0, rate=-0.02,
            initial_premium=8.0, hedge_vol=0.2, store_history=True,
        )
        free = simulate_hedge(spots, variances, cost_rate=0.0, **common)
        costly = simulate_hedge(spots, variances, cost_rate=0.005, **common)
        self.assertTrue(np.all(costly.pnl < free.pnl))
        np.testing.assert_array_equal(costly.hedge_deltas, free.hedge_deltas)
        np.testing.assert_allclose(costly.transaction_costs, 0.005 * costly.turnover)

    def test_invalid_inputs_fail_explicitly(self):
        spots = np.array([[100.0, 110.0]])
        variance = np.full_like(spots, 0.04)
        common = dict(strike=100.0, maturity=1.0, initial_premium=8.0, hedge_vol=0.2)
        for update in ({"hedge_every": 0}, {"hedge_every": True}, {"cost_rate": -0.1}, {"hedge_vol": None}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                simulate_hedge(spots, variance, **(common | update))
        with self.assertRaises(ValueError):
            simulate_hedge(spots, -variance, **common)
        with self.assertRaises(ValueError):
            simulate_hedge(spots, variance[:, :1], **common)
        with self.assertRaises(ValueError):
            simulate_hedge(spots, variance, **(common | {"initial_premium": [1.0, 2.0]}))

    def test_heston_valuation_budget_rejects_large_work_before_pricing(self):
        from svlab.models import HestonParams

        spots = np.full((4, 11), 100.0)
        with self.assertRaisesRegex(ValueError, "Fourier price evaluations"):
            simulate_hedge(
                spots, np.full_like(spots, 0.04), strike=100.0,
                maturity=1.0, initial_premium=8.0, strategy="heston",
                heston_params=HestonParams(kappa=2.0, theta=0.04, xi=0.4, rho=-0.7, v0=0.04),
                max_heston_evaluations=5,
            )

    def test_heston_delta_in_constant_variance_limit(self):
        from svlab.models import HestonParams

        spots = np.array([[100.0, 102.0, 98.0]])
        variance = np.full_like(spots, 0.04)
        common = dict(
            strike=100.0, maturity=1.0, initial_premium=9.0,
            rate=0.02, store_history=True,
        )
        heston = simulate_hedge(
            spots, variance, **common, strategy="heston",
            heston_params=HestonParams(kappa=2.0, theta=0.04, xi=0.0, rho=-0.5, v0=0.04),
        )
        bs = simulate_hedge(spots, variance, **common, strategy="bs", hedge_vol=0.2)
        # Remaining discrepancy is the central spot-difference error.
        np.testing.assert_allclose(heston.hedge_deltas, bs.hedge_deltas, atol=2e-6, rtol=0.0)


if __name__ == "__main__":
    unittest.main()

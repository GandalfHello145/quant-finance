"""Benchmark and model-driven target-weight strategies."""

from qf_lab.strategies.core import (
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

__all__ = [
    "BuyAndHoldStrategy",
    "MeanReversionStrategy",
    "MovingAverageCrossoverStrategy",
    "PredictionWeightStrategy",
    "buy_and_hold_weights",
    "mean_reversion_weights",
    "moving_average_crossover_weights",
    "prediction_weights",
    "volatility_target_weights",
]

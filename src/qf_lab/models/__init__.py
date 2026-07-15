"""Forecasting models, time-aware validation, and evaluation."""

from qf_lab.models.deep import (
    TORCH_AVAILABLE,
    CausalTransformerForecaster,
    LSTMForecaster,
    SequenceBatch,
    SequenceBuilder,
    TorchTrainer,
    TrainerConfig,
    TrainingResult,
    require_torch,
)
from qf_lab.models.evaluation import classification_metrics, regression_metrics
from qf_lab.models.sklearn_models import Task, make_model, walk_forward_predictions
from qf_lab.models.validation import Fold, PurgedWalkForwardSplit

__all__ = [
    "TORCH_AVAILABLE",
    "CausalTransformerForecaster",
    "Fold",
    "LSTMForecaster",
    "PurgedWalkForwardSplit",
    "SequenceBatch",
    "SequenceBuilder",
    "Task",
    "TorchTrainer",
    "TrainerConfig",
    "TrainingResult",
    "classification_metrics",
    "make_model",
    "regression_metrics",
    "require_torch",
    "walk_forward_predictions",
]

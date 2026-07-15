"""Train the optional LSTM on a small chronological sequence experiment."""

import numpy as np
from qf_lab.data import generate_synthetic_prices
from qf_lab.features import build_return_prediction_dataset
from qf_lab.models import (
    TORCH_AVAILABLE,
    LSTMForecaster,
    SequenceBatch,
    SequenceBuilder,
    TorchTrainer,
    TrainerConfig,
    regression_metrics,
)
from qf_lab.reproducibility import seed_everything

if not TORCH_AVAILABLE:
    raise SystemExit('Install the optional dependency with: python -m pip install -e ".[deep]"')

seed_everything(23)
prices = generate_synthetic_prices(symbols=("ALPHA",), periods=1000, seed=23)
forecast_horizon = 1
dataset = build_return_prediction_dataset(
    prices,
    horizon=forecast_horizon,
    lags=(1, 2, 5, 10),
    rolling_windows=(10, 21),
)
X = dataset.features.to_numpy(dtype=np.float32)
y = dataset.targets.iloc[:, 0].to_numpy(dtype=np.float32)

# Fit normalization only on the chronological training prefix.
cutoff = int(0.8 * len(X))
mean = np.nanmean(X[:cutoff], axis=0)
std = np.nanstd(X[:cutoff], axis=0)
std[std == 0.0] = 1.0
X = (X - mean) / std

batch = SequenceBuilder(sequence_length=32).build(X, y)
# Purge labels whose forward-return interval reaches the validation boundary.
train_mask = batch.decision_indices + forecast_horizon < cutoff
validation_mask = ~train_mask


def subset(mask: np.ndarray) -> SequenceBatch:
    return SequenceBatch(
        x=batch.x[mask],
        y=batch.y[mask],
        missing_mask=batch.missing_mask[mask],
        decision_indices=batch.decision_indices[mask],
        target_indices=batch.target_indices[mask],
    )


train = subset(train_mask)
validation = subset(validation_mask)
model = LSTMForecaster(input_dim=X.shape[1], hidden_dim=32, num_layers=1)
trainer = TorchTrainer(TrainerConfig(epochs=40, batch_size=64, patience=6, seed=23))
result = trainer.fit(model, train, validation)
prediction = trainer.predict(model, validation)
metrics = regression_metrics(validation.y, prediction)
print(f"epochs={result.epochs_run}, best_validation_loss={result.best_validation_loss:.8g}")
print(dict(metrics))

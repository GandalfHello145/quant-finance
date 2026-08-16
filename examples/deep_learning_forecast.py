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
if dataset.label_end_times is None:
    raise RuntimeError("The supervised dataset must expose exact label-end timestamps")

# Reserve a final test prefix that is never used for training or early stopping.
train_boundary = dataset.features.index[int(0.65 * len(X))]
test_boundary = dataset.features.index[int(0.80 * len(X))]
eligible_training_rows = dataset.label_end_times.lt(train_boundary).to_numpy()

# Fit normalization only on rows whose forward labels end before validation starts.
mean = np.nanmean(X[eligible_training_rows], axis=0)
std = np.nanstd(X[eligible_training_rows], axis=0)
std[std == 0.0] = 1.0
X = (X - mean) / std

batch = SequenceBuilder(sequence_length=32).build(X, y)
decision_times = dataset.features.index[batch.decision_indices]
label_end_times = dataset.label_end_times.iloc[batch.decision_indices].to_numpy()
train_mask = label_end_times < train_boundary
validation_mask = (decision_times >= train_boundary) & (label_end_times < test_boundary)
test_mask = decision_times >= test_boundary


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
test = subset(test_mask)
model = LSTMForecaster(input_dim=X.shape[1], hidden_dim=32, num_layers=1)
trainer = TorchTrainer(TrainerConfig(epochs=40, batch_size=64, patience=6, seed=23))
result = trainer.fit(model, train, validation)
prediction = trainer.predict(model, test)
metrics = regression_metrics(test.y, prediction)
print(f"epochs={result.epochs_run}, best_validation_loss={result.best_validation_loss:.8g}")
print(f"test_observations={len(test.y)}")
print(dict(metrics))

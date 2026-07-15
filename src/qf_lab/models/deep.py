"""Optional PyTorch sequence models.

NumPy sequence construction remains available without PyTorch.  Model and trainer
construction fail with a focused installation message instead of making
``import qf_lab.models`` fail for core-only installations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

try:  # pragma: no cover - availability is environment-dependent
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised on core-only installations
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    TensorDataset = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


def require_torch() -> None:
    """Raise an actionable error when the optional deep dependency is absent."""

    if not TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch is optional. Install qf-research-lab[deep] to use neural models."
        )


@dataclass(frozen=True, slots=True)
class SequenceBatch:
    """A leakage-safe collection of same-asset sequences."""

    x: np.ndarray
    y: np.ndarray
    missing_mask: np.ndarray
    decision_indices: np.ndarray
    target_indices: np.ndarray


class SequenceBuilder:
    """Construct fixed-length sequences without crossing group boundaries.

    ``target_offset=0`` is appropriate when a forward-return label is already
    aligned with its decision row.  Positive offsets support unshifted raw targets.
    """

    def __init__(
        self,
        sequence_length: int,
        *,
        target_offset: int = 0,
        stride: int = 1,
        drop_missing: bool = True,
    ) -> None:
        if sequence_length <= 0 or stride <= 0:
            raise ValueError("sequence_length and stride must be positive")
        if target_offset < 0:
            raise ValueError("target_offset cannot be negative")
        self.sequence_length = int(sequence_length)
        self.target_offset = int(target_offset)
        self.stride = int(stride)
        self.drop_missing = bool(drop_missing)

    def build(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        *,
        groups: np.ndarray | None = None,
    ) -> SequenceBatch:
        values = np.asarray(features, dtype=np.float32)
        y = np.asarray(targets, dtype=np.float32)
        if values.ndim != 2:
            raise ValueError("features must have shape [observations, features]")
        if y.ndim not in {1, 2} or len(y) != len(values):
            raise ValueError("targets must have one row per feature observation")
        group_values = np.zeros(len(values), dtype=int) if groups is None else np.asarray(groups)
        if len(group_values) != len(values):
            raise ValueError("groups must have one value per observation")

        # dict preserves first-appearance order and works for strings and numbers.
        group_order = list(dict.fromkeys(group_values.tolist()))
        rows: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
        for group in group_order:
            positions = np.flatnonzero(group_values == group)
            last_local_decision = len(positions) - 1 - self.target_offset
            for local_end in range(self.sequence_length - 1, last_local_decision + 1, self.stride):
                local_start = local_end - self.sequence_length + 1
                sequence_positions = positions[local_start : local_end + 1]
                decision_position = int(positions[local_end])
                target_position = int(positions[local_end + self.target_offset])
                sequence = values[sequence_positions]
                target = y[target_position]
                missing = ~np.isfinite(sequence).all(axis=1)
                target_finite = bool(np.isfinite(target).all())
                if self.drop_missing and (missing.any() or not target_finite):
                    continue
                if missing.all() or not target_finite:
                    continue
                rows.append(
                    (
                        decision_position,
                        target_position,
                        np.nan_to_num(sequence, nan=0.0, posinf=0.0, neginf=0.0),
                        np.asarray(target),
                        missing,
                    )
                )

        rows.sort(key=lambda row: row[0])
        target_shape = y.shape[1:] if y.ndim > 1 else ()
        if not rows:
            return SequenceBatch(
                x=np.empty((0, self.sequence_length, values.shape[1]), dtype=np.float32),
                y=np.empty((0, *target_shape), dtype=np.float32),
                missing_mask=np.empty((0, self.sequence_length), dtype=bool),
                decision_indices=np.empty(0, dtype=int),
                target_indices=np.empty(0, dtype=int),
            )
        return SequenceBatch(
            x=np.stack([row[2] for row in rows]).astype(np.float32),
            y=np.stack([row[3] for row in rows]).astype(np.float32),
            missing_mask=np.stack([row[4] for row in rows]).astype(bool),
            decision_indices=np.asarray([row[0] for row in rows], dtype=int),
            target_indices=np.asarray([row[1] for row in rows], dtype=int),
        )


@dataclass(frozen=True, slots=True)
class TrainerConfig:
    epochs: int = 100
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    gradient_clip_norm: float = 1.0
    patience: int = 10
    seed: int = 42
    task: Literal["regression", "classification"] = "regression"
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.epochs <= 0 or self.batch_size <= 0 or self.patience <= 0:
            raise ValueError("epochs, batch_size, and patience must be positive")
        if self.learning_rate <= 0.0 or self.weight_decay < 0.0:
            raise ValueError("invalid optimizer parameters")


@dataclass(frozen=True, slots=True)
class TrainingResult:
    epochs_run: int
    best_validation_loss: float
    history: tuple[float, ...]


if TORCH_AVAILABLE:  # pragma: no branch

    def _last_valid(outputs: Any, missing_mask: Any | None) -> Any:
        if missing_mask is None:
            return outputs[:, -1]
        positions = torch.arange(outputs.shape[1], device=outputs.device).expand(len(outputs), -1)
        last = positions.masked_fill(missing_mask, -1).max(dim=1).values.clamp(min=0)
        return outputs[torch.arange(len(outputs), device=outputs.device), last]

    class LSTMForecaster(nn.Module):
        """Compact sequence-to-one LSTM for return or direction forecasts."""

        def __init__(
            self,
            input_dim: int,
            hidden_dim: int = 64,
            num_layers: int = 2,
            dropout: float = 0.1,
            output_dim: int = 1,
        ) -> None:
            super().__init__()
            if input_dim <= 0 or hidden_dim <= 0 or num_layers <= 0:
                raise ValueError("model dimensions must be positive")
            effective_dropout = dropout if num_layers > 1 else 0.0
            self.recurrent = nn.LSTM(
                input_dim,
                hidden_dim,
                num_layers=num_layers,
                dropout=effective_dropout,
                batch_first=True,
            )
            self.norm = nn.LayerNorm(hidden_dim)
            self.head = nn.Linear(hidden_dim, output_dim)

        def forward(self, x: Any, missing_mask: Any | None = None) -> Any:
            outputs, _ = self.recurrent(x)
            return self.head(self.norm(_last_valid(outputs, missing_mask))).squeeze(-1)

    class CausalTransformerForecaster(nn.Module):
        """Causal Transformer encoder with a sequence-to-one prediction head."""

        def __init__(
            self,
            input_dim: int,
            d_model: int = 64,
            nhead: int = 4,
            num_layers: int = 2,
            dim_feedforward: int = 128,
            dropout: float = 0.1,
            max_sequence_length: int = 256,
            output_dim: int = 1,
        ) -> None:
            super().__init__()
            if d_model % nhead != 0:
                raise ValueError("d_model must be divisible by nhead")
            self.max_sequence_length = max_sequence_length
            self.input_projection = nn.Linear(input_dim, d_model)
            self.position = nn.Parameter(torch.zeros(1, max_sequence_length, d_model))
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
            self.norm = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, output_dim)

        def forward(self, x: Any, missing_mask: Any | None = None) -> Any:
            length = x.shape[1]
            if length > self.max_sequence_length:
                raise ValueError("input sequence exceeds max_sequence_length")
            encoded = self.input_projection(x) + self.position[:, :length]
            causal_mask = torch.triu(
                torch.ones(length, length, dtype=torch.bool, device=x.device), diagonal=1
            )
            outputs = self.encoder(
                encoded,
                mask=causal_mask,
                src_key_padding_mask=missing_mask,
            )
            return self.head(self.norm(_last_valid(outputs, missing_mask))).squeeze(-1)

    class TorchTrainer:
        """Deterministic CPU-friendly trainer with validation early stopping."""

        def __init__(self, config: TrainerConfig | None = None) -> None:
            self.config = config or TrainerConfig()

        @staticmethod
        def _tensors(batch: SequenceBatch, device: Any) -> tuple[Any, Any, Any]:
            return (
                torch.as_tensor(batch.x, dtype=torch.float32, device=device),
                torch.as_tensor(batch.y, dtype=torch.float32, device=device),
                torch.as_tensor(batch.missing_mask, dtype=torch.bool, device=device),
            )

        def fit(
            self,
            model: Any,
            train: SequenceBatch,
            validation: SequenceBatch | None = None,
        ) -> TrainingResult:
            if len(train.x) == 0:
                raise ValueError("training batch is empty")
            config = self.config
            torch.manual_seed(config.seed)
            torch.use_deterministic_algorithms(True, warn_only=True)
            device = torch.device(config.device)
            model.to(device)
            train_tensors = self._tensors(train, torch.device("cpu"))
            generator = torch.Generator().manual_seed(config.seed)
            loader = DataLoader(
                TensorDataset(*train_tensors),
                batch_size=config.batch_size,
                shuffle=True,
                generator=generator,
            )
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=config.learning_rate,
                weight_decay=config.weight_decay,
            )
            loss_fn = nn.BCEWithLogitsLoss() if config.task == "classification" else nn.HuberLoss()
            best_loss = float("inf")
            best_state: dict[str, Any] | None = None
            stale_epochs = 0
            history: list[float] = []

            for _epoch in range(config.epochs):
                model.train()
                epoch_losses: list[float] = []
                for x_batch, y_batch, mask_batch in loader:
                    x_batch = x_batch.to(device)
                    y_batch = y_batch.to(device)
                    mask_batch = mask_batch.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    output = model(x_batch, mask_batch)
                    loss = loss_fn(output.reshape_as(y_batch), y_batch)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
                    optimizer.step()
                    epoch_losses.append(float(loss.detach().cpu()))

                if validation is None:
                    monitored = float(np.mean(epoch_losses))
                else:
                    monitored = self._loss(model, validation, loss_fn, device)
                history.append(monitored)
                if monitored < best_loss - 1e-12:
                    best_loss = monitored
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                    if stale_epochs >= config.patience:
                        break

            if best_state is not None:
                model.load_state_dict(best_state)
            return TrainingResult(len(history), best_loss, tuple(history))

        @staticmethod
        def _loss(model: Any, batch: SequenceBatch, loss_fn: Any, device: Any) -> float:
            model.eval()
            with torch.no_grad():
                x, y, mask = TorchTrainer._tensors(batch, device)
                value = loss_fn(model(x, mask).reshape_as(y), y)
            return float(value.cpu())

        def predict(self, model: Any, batch: SequenceBatch) -> np.ndarray:
            device = torch.device(self.config.device)
            model.to(device).eval()
            with torch.no_grad():
                x, _y, mask = self._tensors(batch, device)
                output = model(x, mask)
                if self.config.task == "classification":
                    output = torch.sigmoid(output)
            return output.detach().cpu().numpy()


else:

    class _TorchMissing:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            require_torch()

    class LSTMForecaster(_TorchMissing):
        pass

    class CausalTransformerForecaster(_TorchMissing):
        pass

    class TorchTrainer(_TorchMissing):
        pass


__all__ = [
    "TORCH_AVAILABLE",
    "CausalTransformerForecaster",
    "LSTMForecaster",
    "SequenceBatch",
    "SequenceBuilder",
    "TorchTrainer",
    "TrainerConfig",
    "TrainingResult",
    "require_torch",
]

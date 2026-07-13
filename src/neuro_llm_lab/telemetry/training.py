"""Training utilities for the causal neural telemetry codec."""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field
from typing import TypeAlias

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from neuro_llm_lab.telemetry.data import TelemetryDataset
from neuro_llm_lab.telemetry.model import NeuralTelemetryCodec, NeuralTelemetryOutput

FloatArray = NDArray[np.float32]
IntArray = NDArray[np.int64]
EvidenceValue: TypeAlias = FloatArray | IntArray


@dataclass(frozen=True, slots=True)
class TelemetryTrainerConfig:
    """Reproducible, laptop-friendly optimization settings."""

    epochs: int = 20
    batch_size: int = 16
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    gradient_clip_norm: float = 1.0
    early_stopping_patience: int = 5
    early_stopping_min_delta: float = 1e-4
    gaussian_nll_weight: float = 1.0
    response_ce_weight: float = 0.5
    spectral_weight: float = 0.1
    semantic_weight: float = 0.25
    seed: int = 17
    num_workers: int = 0

    def __post_init__(self) -> None:
        integer_fields = {
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "early_stopping_patience": self.early_stopping_patience,
        }
        for name, value in integer_fields.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.num_workers < 0:
            raise ValueError("num_workers must be non-negative")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and non-negative")
        if not math.isfinite(self.gradient_clip_norm) or self.gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be finite and positive")
        if not math.isfinite(self.early_stopping_min_delta) or self.early_stopping_min_delta < 0:
            raise ValueError("early_stopping_min_delta must be finite and non-negative")
        for name in (
            "gaussian_nll_weight",
            "response_ce_weight",
            "spectral_weight",
            "semantic_weight",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class TelemetryNormalization:
    """Per-channel statistics estimated exclusively from training trials."""

    context_mean: FloatArray
    context_std: FloatArray
    future_mean: FloatArray
    future_std: FloatArray

    @classmethod
    def from_training_split(cls, dataset: TelemetryDataset) -> TelemetryNormalization:
        """Estimate channel statistics without inspecting validation or test data."""
        train = dataset.split("train")
        if train.n_trials == 0:
            raise ValueError("the training split must contain at least one trial")

        def channel_statistics(values: FloatArray) -> tuple[FloatArray, FloatArray]:
            mean = values.mean(axis=(0, 2), dtype=np.float64).astype(np.float32)
            standard_deviation = values.std(axis=(0, 2), dtype=np.float64).astype(np.float32)
            standard_deviation = np.maximum(standard_deviation, np.float32(1e-6))
            return mean, standard_deviation

        context_mean, context_std = channel_statistics(train.context)
        future_mean, future_std = channel_statistics(train.future)
        return cls(context_mean, context_std, future_mean, future_std)

    def normalize_context(self, values: FloatArray) -> FloatArray:
        """Normalize context using training-only channel statistics."""
        return np.asarray(
            (values - self.context_mean[None, :, None]) / self.context_std[None, :, None],
            dtype=np.float32,
        )

    def normalize_future(self, values: FloatArray) -> FloatArray:
        """Normalize future signals using training-only channel statistics."""
        return np.asarray(
            (values - self.future_mean[None, :, None]) / self.future_std[None, :, None],
            dtype=np.float32,
        )

    def denormalize_forecast(
        self, mean: FloatArray, log_variance: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Map normalized Gaussian moments back to physical signal units."""
        scale = self.future_std[None, :, None]
        physical_mean = mean * scale + self.future_mean[None, :, None]
        physical_variance = np.exp(log_variance) * np.square(scale)
        physical_log_variance = np.log(np.maximum(physical_variance, np.float32(1e-12)))
        return (
            physical_mean.astype(np.float32, copy=False),
            physical_log_variance.astype(np.float32, copy=False),
            physical_variance.astype(np.float32, copy=False),
        )


@dataclass(frozen=True, slots=True)
class TelemetryLossBreakdown:
    """Differentiable components of the closed-loop training objective."""

    total: Tensor
    gaussian_nll: Tensor
    response_cross_entropy: Tensor
    spectral_distance: Tensor
    semantic_cross_entropy: Tensor


@dataclass(slots=True)
class TelemetryTrainingResult:
    """Optimization history and the restored best validation checkpoint."""

    history: list[dict[str, float]] = field(default_factory=list)
    best_epoch: int = 0
    best_validation_loss: float = float("inf")
    stopped_early: bool = False


def _spectral_distance(prediction: Tensor, target: Tensor) -> Tensor:
    prediction_spectrum = torch.fft.rfft(prediction, dim=-1)
    target_spectrum = torch.fft.rfft(target, dim=-1)
    prediction_log_amplitude = torch.log1p(prediction_spectrum.abs())
    target_log_amplitude = torch.log1p(target_spectrum.abs())
    return F.smooth_l1_loss(prediction_log_amplitude, target_log_amplitude)


def telemetry_losses(
    output: NeuralTelemetryOutput,
    target: Tensor,
    command: Tensor,
    config: TelemetryTrainerConfig,
) -> TelemetryLossBreakdown:
    """Compute Gaussian, signal, observed-response, and round-trip losses."""
    if output.observed_response_logits is None:
        raise ValueError("observed future logits are required during training")
    log_variance = output.forecast.log_variance
    squared_error = (target - output.forecast.mean).square()
    gaussian_nll = 0.5 * (log_variance + squared_error * torch.exp(-log_variance)).mean()
    response_cross_entropy = F.cross_entropy(output.observed_response_logits, command)
    spectral_distance = _spectral_distance(output.forecast.mean, target)
    semantic_cross_entropy = F.cross_entropy(output.forecast_response_logits, command)
    total = (
        config.gaussian_nll_weight * gaussian_nll
        + config.response_ce_weight * response_cross_entropy
        + config.spectral_weight * spectral_distance
        + config.semantic_weight * semantic_cross_entropy
    )
    return TelemetryLossBreakdown(
        total=total,
        gaussian_nll=gaussian_nll,
        response_cross_entropy=response_cross_entropy,
        spectral_distance=spectral_distance,
        semantic_cross_entropy=semantic_cross_entropy,
    )


class TelemetryTrainer:
    """Dedicated deterministic trainer for :class:`NeuralTelemetryCodec`."""

    def __init__(
        self,
        model: NeuralTelemetryCodec,
        config: TelemetryTrainerConfig | None = None,
        *,
        device: str | torch.device = "cpu",
    ) -> None:
        self.model = model
        self.config = config or TelemetryTrainerConfig()
        self.device = torch.device(device)
        if self.device.type != "cpu" and not (
            self.device.type == "cuda" and torch.cuda.is_available()
        ):
            raise ValueError(f"requested device is unavailable: {self.device}")
        self.model.to(self.device)
        self.normalization: TelemetryNormalization | None = None
        self.result: TelemetryTrainingResult | None = None

    def _validate_dataset_contract(self, dataset: TelemetryDataset) -> None:
        expected = (
            self.model.n_channels,
            self.model.context_samples,
            self.model.future_samples,
            self.model.n_commands,
        )
        actual = (
            dataset.n_channels,
            dataset.n_context_samples,
            dataset.n_future_samples,
            len(dataset.command_names),
        )
        if actual != expected:
            raise ValueError(f"dataset/model dimensions differ: expected {expected}, got {actual}")

    def _set_deterministic_seeds(self) -> None:
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.config.seed)

    def _loader(
        self,
        dataset: TelemetryDataset,
        split: str,
        *,
        shuffle: bool,
    ) -> DataLoader:
        if self.normalization is None:
            raise RuntimeError("normalization must be fitted before constructing loaders")
        subset = dataset.split(split)
        if subset.n_trials == 0:
            raise ValueError(f"the {split!r} split must contain at least one trial")
        tensors = TensorDataset(
            torch.from_numpy(self.normalization.normalize_context(subset.context)),
            torch.from_numpy(self.normalization.normalize_future(subset.future)),
            torch.from_numpy(subset.command),
        )
        generator = torch.Generator().manual_seed(self.config.seed)
        return DataLoader(
            tensors,
            batch_size=self.config.batch_size,
            shuffle=shuffle,
            num_workers=self.config.num_workers,
            generator=generator,
            drop_last=False,
        )

    def compute_loss(
        self, context: Tensor, future: Tensor, command: Tensor
    ) -> TelemetryLossBreakdown:
        """Compute the configured objective for one normalized batch."""
        output = self.model(context, command, observed_future=future)
        return telemetry_losses(output, future, command, self.config)

    def _run_epoch(
        self,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer | None,
    ) -> dict[str, float]:
        training = optimizer is not None
        self.model.train(training)
        totals = {
            "loss": 0.0,
            "gaussian_nll": 0.0,
            "response_ce": 0.0,
            "spectral_distance": 0.0,
            "semantic_ce": 0.0,
        }
        examples = 0
        for context, future, command in loader:
            context = context.to(self.device)
            future = future.to(self.device)
            command = command.to(self.device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                losses = self.compute_loss(context, future, command)
                if not torch.isfinite(losses.total):
                    raise FloatingPointError("non-finite telemetry loss encountered")
                if optimizer is not None:
                    losses.total.backward()
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.gradient_clip_norm
                    )
                    optimizer.step()

            batch_size = context.shape[0]
            examples += batch_size
            values = {
                "loss": losses.total,
                "gaussian_nll": losses.gaussian_nll,
                "response_ce": losses.response_cross_entropy,
                "spectral_distance": losses.spectral_distance,
                "semantic_ce": losses.semantic_cross_entropy,
            }
            for name, value in values.items():
                totals[name] += float(value.detach()) * batch_size
        return {name: value / examples for name, value in totals.items()}

    def fit(self, dataset: TelemetryDataset) -> TelemetryTrainingResult:
        """Fit with train-only normalization and restore the best validation state."""
        self._validate_dataset_contract(dataset)
        self._set_deterministic_seeds()
        self.normalization = TelemetryNormalization.from_training_split(dataset)
        train_loader = self._loader(dataset, "train", shuffle=True)
        validation_loader = self._loader(dataset, "val", shuffle=False)
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        result = TelemetryTrainingResult()
        best_state = copy.deepcopy(self.model.state_dict())
        epochs_without_improvement = 0
        for epoch in range(1, self.config.epochs + 1):
            train_metrics = self._run_epoch(train_loader, optimizer)
            validation_metrics = self._run_epoch(validation_loader, optimizer=None)
            metrics = {"epoch": float(epoch)}
            metrics.update({f"train_{key}": value for key, value in train_metrics.items()})
            metrics.update({f"val_{key}": value for key, value in validation_metrics.items()})
            result.history.append(metrics)

            validation_loss = validation_metrics["loss"]
            improved = (
                validation_loss < result.best_validation_loss - self.config.early_stopping_min_delta
            )
            if improved:
                result.best_epoch = epoch
                result.best_validation_loss = validation_loss
                best_state = copy.deepcopy(self.model.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= self.config.early_stopping_patience:
                    result.stopped_early = True
                    break

        self.model.load_state_dict(best_state)
        self.result = result
        return result

    def _require_fitted(self) -> TelemetryNormalization:
        if self.normalization is None:
            raise RuntimeError("fit must be called before prediction or evaluation")
        return self.normalization

    @torch.no_grad()
    def predict(self, dataset: TelemetryDataset, split: str = "test") -> dict[str, EvidenceValue]:
        """Return trial-level NumPy evidence in original signal units."""
        normalization = self._require_fitted()
        self._validate_dataset_contract(dataset)
        loader = self._loader(dataset, split, shuffle=False)
        forecast_mean_parts: list[FloatArray] = []
        forecast_log_variance_parts: list[FloatArray] = []
        response_logits_parts: list[FloatArray] = []
        round_trip_logits_parts: list[FloatArray] = []
        command_parts: list[IntArray] = []
        self.model.eval()
        for context, future, command in loader:
            context = context.to(self.device)
            future = future.to(self.device)
            command_device = command.to(self.device)
            output = self.model(context, command_device, observed_future=future)
            if output.observed_response_logits is None:
                raise RuntimeError("observed response logits unexpectedly missing")
            forecast_mean_parts.append(output.forecast.mean.cpu().numpy().astype(np.float32))
            forecast_log_variance_parts.append(
                output.forecast.log_variance.cpu().numpy().astype(np.float32)
            )
            response_logits_parts.append(
                output.observed_response_logits.cpu().numpy().astype(np.float32)
            )
            round_trip_logits_parts.append(
                output.forecast_response_logits.cpu().numpy().astype(np.float32)
            )
            command_parts.append(command.numpy().astype(np.int64, copy=False))

        normalized_mean = np.concatenate(forecast_mean_parts)
        normalized_log_variance = np.concatenate(forecast_log_variance_parts)
        forecast_mean, forecast_log_variance, forecast_variance = (
            normalization.denormalize_forecast(normalized_mean, normalized_log_variance)
        )
        response_logits = np.concatenate(response_logits_parts)
        round_trip_logits = np.concatenate(round_trip_logits_parts)
        response_probability = _softmax(response_logits)
        round_trip_probability = _softmax(round_trip_logits)
        command = np.concatenate(command_parts)
        subset = dataset.split(split)
        return {
            "observed_future": subset.future.copy(),
            "forecast_mean": forecast_mean,
            "forecast_log_variance": forecast_log_variance,
            "forecast_variance": forecast_variance,
            "command": command,
            "subject_id": subset.subject_id.copy(),
            "session_id": subset.session_id.copy(),
            "response_logits": response_logits,
            "response_probability": response_probability,
            "response_prediction": response_probability.argmax(axis=1).astype(np.int64),
            "round_trip_logits": round_trip_logits,
            "round_trip_probability": round_trip_probability,
            "round_trip_prediction": round_trip_probability.argmax(axis=1).astype(np.int64),
        }

    def evaluate(self, dataset: TelemetryDataset, split: str = "test") -> dict[str, float]:
        """Evaluate calibration, signal fidelity, and semantic consistency."""
        evidence = self.predict(dataset, split)
        target = evidence["observed_future"]
        mean = evidence["forecast_mean"]
        variance = evidence["forecast_variance"]
        command = evidence["command"]
        response_prediction = evidence["response_prediction"]
        round_trip_prediction = evidence["round_trip_prediction"]
        if not all(array.dtype.kind in {"f", "i"} for array in evidence.values()):
            raise TypeError("prediction evidence must be numeric NumPy arrays")

        residual = target - mean
        standard_deviation = np.sqrt(variance)
        nll = 0.5 * (np.log(2.0 * np.pi * variance) + np.square(residual) / variance)
        covered = np.abs(residual) <= 1.96 * standard_deviation
        target_spectrum = np.abs(np.fft.rfft(target, axis=-1))
        forecast_spectrum = np.abs(np.fft.rfft(mean, axis=-1))
        spectral_distance = np.mean(np.abs(np.log1p(target_spectrum) - np.log1p(forecast_spectrum)))
        return {
            "mse": float(np.mean(np.square(residual))),
            "mae": float(np.mean(np.abs(residual))),
            "gaussian_nll": float(np.mean(nll)),
            "spectral_distance": float(spectral_distance),
            "coverage_95": float(np.mean(covered)),
            "mean_forecast_std": float(np.mean(standard_deviation)),
            "response_accuracy": float(np.mean(response_prediction == command)),
            "round_trip_accuracy": float(np.mean(round_trip_prediction == command)),
        }


def _softmax(logits: FloatArray) -> FloatArray:
    centered = logits - logits.max(axis=1, keepdims=True)
    exponential = np.exp(centered)
    return np.asarray(exponential / exponential.sum(axis=1, keepdims=True), dtype=np.float32)

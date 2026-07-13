"""Leakage-safe, interpretable baselines for cortical telemetry experiments.

These models deliberately set a credible floor for the neural codec rather
than competing with it on complexity.  All learned quantities are estimated
from the subject-held-out training split.  Forecasts use only pre-command
context and the issued command, while the response decoder uses only the
observed post-command signal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Self, TypeAlias

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from neuro_llm_lab.telemetry.data import TelemetryDataset

FloatArray: TypeAlias = NDArray[np.float32]
IntArray: TypeAlias = NDArray[np.int64]
EvidenceValue: TypeAlias = FloatArray | IntArray

_TEMPORAL_FEATURES = ("mean", "std", "rms", "line_length", "endpoint_change")
_SPECTRAL_BANDS = (
    ("delta", 1.0, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 13.0),
    ("beta", 13.0, 30.0),
    ("low_gamma", 30.0, 45.0),
)


@dataclass(frozen=True, slots=True)
class _DatasetContract:
    """Dimensions and semantic labels fixed when a baseline is fitted."""

    n_channels: int
    n_context_samples: int
    n_future_samples: int
    fs: float
    command_names: tuple[str, ...]
    channel_names: tuple[str, ...]

    @classmethod
    def from_dataset(cls, dataset: TelemetryDataset) -> _DatasetContract:
        return cls(
            n_channels=dataset.n_channels,
            n_context_samples=dataset.n_context_samples,
            n_future_samples=dataset.n_future_samples,
            fs=dataset.fs,
            command_names=dataset.command_names,
            channel_names=dataset.channel_names,
        )

    def validate(self, dataset: TelemetryDataset) -> None:
        actual = self.from_dataset(dataset)
        if actual != self:
            raise ValueError(
                "dataset dimensions or metadata differ from the fitted dataset: "
                f"expected {self}, got {actual}"
            )


def _validated_indices(dataset: TelemetryDataset, split: str) -> IntArray:
    """Revalidate possibly mutated inputs and return a non-empty split."""
    dataset.validate()
    indices = dataset.split_indices(split)
    if indices.size == 0:
        raise ValueError(f"the {split!r} split must contain at least one trial")
    return indices


def _require_fitted(contract: _DatasetContract | None) -> _DatasetContract:
    if contract is None:
        raise RuntimeError("fit must be called before prediction")
    return contract


def _persistence_for_indices(dataset: TelemetryDataset, indices: IntArray) -> FloatArray:
    last_sample = dataset.context[indices, :, -1:]
    return np.repeat(last_sample, dataset.n_future_samples, axis=2).astype(np.float32, copy=False)


def _context_features(
    context: FloatArray,
    command: IntArray,
    *,
    n_commands: int,
    context_points: int,
) -> NDArray[np.float64]:
    """Mean-pool context into fixed time bins and append a command one-hot."""
    if context.ndim != 3:
        raise ValueError("context must have shape (trials, channels, samples)")
    if command.shape != (context.shape[0],):
        raise ValueError("command must have one value per context trial")
    n_bins = min(context_points, context.shape[2])
    edges = np.linspace(0, context.shape[2], n_bins + 1, dtype=np.int64)
    pooled = np.stack(
        [context[:, :, edges[index] : edges[index + 1]].mean(axis=2) for index in range(n_bins)],
        axis=2,
    )
    one_hot = np.eye(n_commands, dtype=np.float64)[command]
    return np.concatenate((pooled.reshape(context.shape[0], -1), one_hot), axis=1).astype(
        np.float64, copy=False
    )


def response_features(
    future: FloatArray,
    *,
    fs: float,
    channel_names: tuple[str, ...] | None = None,
) -> tuple[NDArray[np.float64], tuple[str, ...]]:
    """Extract named per-channel temporal and log-band-power features.

    Spectral bands are half-open except for the final low-gamma upper edge.
    Empty bands, which can occur for very short trials, receive zero power
    before the logarithm and therefore remain deterministic and finite.
    """
    values = np.asarray(future)
    if values.ndim != 3 or min(values.shape) < 1:
        raise ValueError("future must have non-empty shape (trials, channels, samples)")
    if values.dtype != np.float32:
        raise TypeError("future must have dtype float32")
    if not np.isfinite(values).all():
        raise ValueError("future must contain only finite values")
    if not math.isfinite(fs) or fs <= 0:
        raise ValueError("fs must be finite and positive")
    if channel_names is None:
        channel_names = tuple(f"channel_{index}" for index in range(values.shape[1]))
    if len(channel_names) != values.shape[1] or len(set(channel_names)) != len(channel_names):
        raise ValueError("channel_names must contain one unique name per channel")
    if not all(isinstance(name, str) and name for name in channel_names):
        raise ValueError("channel_names must contain non-empty strings")

    mean = values.mean(axis=2, dtype=np.float64)
    standard_deviation = values.std(axis=2, dtype=np.float64)
    root_mean_square = np.sqrt(np.mean(np.square(values), axis=2, dtype=np.float64))
    if values.shape[2] > 1:
        line_length = np.mean(np.abs(np.diff(values, axis=2)), axis=2, dtype=np.float64)
        endpoint_change = values[:, :, -1].astype(np.float64) - values[:, :, 0]
    else:
        line_length = np.zeros_like(mean)
        endpoint_change = np.zeros_like(mean)
    temporal = np.stack(
        (mean, standard_deviation, root_mean_square, line_length, endpoint_change), axis=2
    )

    centered = values.astype(np.float64) - mean[:, :, None]
    spectrum = np.fft.rfft(centered, axis=2)
    power = np.square(np.abs(spectrum)) / values.shape[2]
    frequencies = np.fft.rfftfreq(values.shape[2], d=1.0 / fs)
    band_features: list[NDArray[np.float64]] = []
    for band_index, (_, lower, upper) in enumerate(_SPECTRAL_BANDS):
        if band_index == len(_SPECTRAL_BANDS) - 1:
            selected = (frequencies >= lower) & (frequencies <= upper)
        else:
            selected = (frequencies >= lower) & (frequencies < upper)
        band_power = power[:, :, selected].sum(axis=2)
        band_features.append(np.log1p(band_power))
    spectral = np.stack(band_features, axis=2)

    per_channel = np.concatenate((temporal, spectral), axis=2)
    feature_names = tuple(
        f"{channel}.{feature}"
        for channel in channel_names
        for feature in (
            *_TEMPORAL_FEATURES,
            *(band[0] + "_log_power" for band in _SPECTRAL_BANDS),
        )
    )
    return per_channel.reshape(values.shape[0], -1), feature_names


@dataclass(slots=True)
class PersistenceForecaster:
    """Repeat each channel's last context value across the forecast horizon."""

    _contract: _DatasetContract | None = field(default=None, init=False, repr=False)

    def fit(self, dataset: TelemetryDataset) -> Self:
        """Record the dataset contract after checking that training data exist."""
        _validated_indices(dataset, "train")
        self._contract = _DatasetContract.from_dataset(dataset)
        return self

    def predict(self, dataset: TelemetryDataset, split: str = "test") -> FloatArray:
        """Return an exact sample-and-hold forecast for ``split``."""
        contract = _require_fitted(self._contract)
        indices = _validated_indices(dataset, split)
        contract.validate(dataset)
        return _persistence_for_indices(dataset, indices)


@dataclass(slots=True)
class CommandMeanForecaster:
    """Forecast the training-set mean future conditional on command."""

    _contract: _DatasetContract | None = field(default=None, init=False, repr=False)
    _command_means: FloatArray | None = field(default=None, init=False, repr=False)

    def fit(self, dataset: TelemetryDataset) -> Self:
        """Estimate command-specific futures exclusively from training trials."""
        train_indices = _validated_indices(dataset, "train")
        contract = _DatasetContract.from_dataset(dataset)
        train_future = dataset.future[train_indices]
        overall_mean = train_future.mean(axis=0, dtype=np.float64).astype(np.float32)
        command_means = np.empty(
            (len(dataset.command_names), dataset.n_channels, dataset.n_future_samples),
            dtype=np.float32,
        )
        train_command = dataset.command[train_indices]
        for command_index in range(len(dataset.command_names)):
            selected = train_command == command_index
            command_means[command_index] = (
                train_future[selected].mean(axis=0, dtype=np.float64).astype(np.float32)
                if np.any(selected)
                else overall_mean
            )
        self._contract = contract
        self._command_means = command_means
        return self

    def predict(self, dataset: TelemetryDataset, split: str = "test") -> FloatArray:
        """Look up the learned mean future for each issued command."""
        contract = _require_fitted(self._contract)
        if self._command_means is None:
            raise RuntimeError("fit must be called before prediction")
        indices = _validated_indices(dataset, split)
        contract.validate(dataset)
        return self._command_means[dataset.command[indices]].copy()


@dataclass(slots=True)
class RidgeForecaster:
    """Multi-output ridge forecast from pooled past context and command."""

    alpha: float = 10.0
    context_points: int = 8
    _contract: _DatasetContract | None = field(default=None, init=False, repr=False)
    _model: Pipeline | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not math.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        if (
            isinstance(self.context_points, bool)
            or not isinstance(self.context_points, int)
            or self.context_points < 1
        ):
            raise ValueError("context_points must be a positive integer")

    def fit(self, dataset: TelemetryDataset) -> Self:
        """Fit standardization and ridge coefficients on training trials only."""
        train_indices = _validated_indices(dataset, "train")
        contract = _DatasetContract.from_dataset(dataset)
        features = _context_features(
            dataset.context[train_indices],
            dataset.command[train_indices],
            n_commands=len(dataset.command_names),
            context_points=self.context_points,
        )
        targets = dataset.future[train_indices].reshape(train_indices.size, -1)
        model = Pipeline(
            [
                ("scale", StandardScaler()),
                ("ridge", Ridge(alpha=self.alpha)),
            ]
        )
        model.fit(features, targets)
        self._contract = contract
        self._model = model
        return self

    def predict(self, dataset: TelemetryDataset, split: str = "test") -> FloatArray:
        """Forecast a split without reading its future targets."""
        contract = _require_fitted(self._contract)
        if self._model is None:
            raise RuntimeError("fit must be called before prediction")
        indices = _validated_indices(dataset, split)
        contract.validate(dataset)
        features = _context_features(
            dataset.context[indices],
            dataset.command[indices],
            n_commands=len(dataset.command_names),
            context_points=self.context_points,
        )
        prediction = self._model.predict(features)
        return np.asarray(
            prediction.reshape(indices.size, dataset.n_channels, dataset.n_future_samples),
            dtype=np.float32,
        )


@dataclass(slots=True)
class LogisticResponseDecoder:
    """Multinomial command decoder over auditable signal features."""

    c: float = 1.0
    max_iter: int = 1_000
    random_state: int = 0
    _contract: _DatasetContract | None = field(default=None, init=False, repr=False)
    _model: Pipeline | None = field(default=None, init=False, repr=False)
    _feature_names: tuple[str, ...] = field(default=(), init=False, repr=False)

    def __post_init__(self) -> None:
        if not math.isfinite(self.c) or self.c <= 0:
            raise ValueError("c must be finite and positive")
        if (
            isinstance(self.max_iter, bool)
            or not isinstance(self.max_iter, int)
            or self.max_iter < 1
        ):
            raise ValueError("max_iter must be a positive integer")
        if isinstance(self.random_state, bool) or not isinstance(self.random_state, int):
            raise TypeError("random_state must be an integer")

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Ordered, human-readable names for every decoder input."""
        if not self._feature_names:
            raise RuntimeError("fit must be called before reading feature_names")
        return self._feature_names

    def fit(self, dataset: TelemetryDataset) -> Self:
        """Fit feature scaling and the response decoder on training trials only."""
        train_indices = _validated_indices(dataset, "train")
        train_command = dataset.command[train_indices]
        if np.unique(train_command).size < 2:
            raise ValueError("the training split must contain at least two commands")
        contract = _DatasetContract.from_dataset(dataset)
        features, feature_names = response_features(
            dataset.future[train_indices],
            fs=dataset.fs,
            channel_names=dataset.channel_names,
        )
        model = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "logistic",
                    LogisticRegression(
                        C=self.c,
                        solver="lbfgs",
                        max_iter=self.max_iter,
                        random_state=self.random_state,
                    ),
                ),
            ]
        )
        model.fit(features, train_command)
        self._contract = contract
        self._model = model
        self._feature_names = feature_names
        return self

    def predict_proba(self, dataset: TelemetryDataset, split: str = "test") -> FloatArray:
        """Return probabilities in the dataset's complete command order."""
        contract = _require_fitted(self._contract)
        if self._model is None:
            raise RuntimeError("fit must be called before prediction")
        indices = _validated_indices(dataset, split)
        contract.validate(dataset)
        features, _ = response_features(
            dataset.future[indices],
            fs=dataset.fs,
            channel_names=dataset.channel_names,
        )
        learned_probability = self._model.predict_proba(features)
        classifier = self._model.named_steps["logistic"]
        probability = np.zeros((indices.size, len(dataset.command_names)), dtype=np.float64)
        probability[:, classifier.classes_.astype(np.int64)] = learned_probability
        return probability.astype(np.float32)

    def predict(self, dataset: TelemetryDataset, split: str = "test") -> IntArray:
        """Return the maximum-probability command for each observed response."""
        return self.predict_proba(dataset, split).argmax(axis=1).astype(np.int64)


@dataclass(frozen=True, slots=True)
class TelemetryBaselinePredictions:
    """Trial-aligned evidence from every telemetry baseline."""

    observed_future: FloatArray
    command: IntArray
    subject_id: IntArray
    session_id: IntArray
    persistence_forecast: FloatArray
    command_mean_forecast: FloatArray
    ridge_forecast: FloatArray
    response_probability: FloatArray
    response_prediction: IntArray

    def as_dict(self) -> dict[str, EvidenceValue]:
        """Return metric-pipeline evidence without changing array dtypes."""
        return {
            "observed_future": self.observed_future,
            "command": self.command,
            "subject_id": self.subject_id,
            "session_id": self.session_id,
            "persistence_forecast": self.persistence_forecast,
            "command_mean_forecast": self.command_mean_forecast,
            "ridge_forecast": self.ridge_forecast,
            "response_probability": self.response_probability,
            "response_prediction": self.response_prediction,
        }


@dataclass(slots=True)
class TelemetryBaselineSuite:
    """Fit and evaluate all honest telemetry baselines through one interface."""

    ridge_alpha: float = 10.0
    context_points: int = 8
    decoder_c: float = 1.0
    decoder_max_iter: int = 1_000
    random_state: int = 0
    persistence: PersistenceForecaster = field(init=False)
    command_mean: CommandMeanForecaster = field(init=False)
    ridge: RidgeForecaster = field(init=False)
    response_decoder: LogisticResponseDecoder = field(init=False)

    def __post_init__(self) -> None:
        self.persistence = PersistenceForecaster()
        self.command_mean = CommandMeanForecaster()
        self.ridge = RidgeForecaster(alpha=self.ridge_alpha, context_points=self.context_points)
        self.response_decoder = LogisticResponseDecoder(
            c=self.decoder_c,
            max_iter=self.decoder_max_iter,
            random_state=self.random_state,
        )

    def fit(self, dataset: TelemetryDataset) -> Self:
        """Fit each baseline using only subject-held-out training trials."""
        self.persistence.fit(dataset)
        self.command_mean.fit(dataset)
        self.ridge.fit(dataset)
        self.response_decoder.fit(dataset)
        return self

    def predict(
        self, dataset: TelemetryDataset, split: str = "test"
    ) -> TelemetryBaselinePredictions:
        """Return aligned forecast and response-decoding evidence for a split."""
        indices = _validated_indices(dataset, split)
        response_probability = self.response_decoder.predict_proba(dataset, split)
        return TelemetryBaselinePredictions(
            observed_future=dataset.future[indices].copy(),
            command=dataset.command[indices].copy(),
            subject_id=dataset.subject_id[indices].copy(),
            session_id=dataset.session_id[indices].copy(),
            persistence_forecast=self.persistence.predict(dataset, split),
            command_mean_forecast=self.command_mean.predict(dataset, split),
            ridge_forecast=self.ridge.predict(dataset, split),
            response_probability=response_probability,
            response_prediction=response_probability.argmax(axis=1).astype(np.int64),
        )


def fit_telemetry_baselines(
    dataset: TelemetryDataset,
    *,
    ridge_alpha: float = 10.0,
    context_points: int = 8,
    decoder_c: float = 1.0,
    decoder_max_iter: int = 1_000,
    random_state: int = 0,
) -> TelemetryBaselineSuite:
    """Construct and fit the complete leakage-safe baseline suite."""
    return TelemetryBaselineSuite(
        ridge_alpha=ridge_alpha,
        context_points=context_points,
        decoder_c=decoder_c,
        decoder_max_iter=decoder_max_iter,
        random_state=random_state,
    ).fit(dataset)

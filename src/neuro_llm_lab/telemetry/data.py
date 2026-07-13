"""Deterministic command-conditioned cortical telemetry simulation.

The simulator provides a compact benchmark for forecasting a future field-
potential segment from its pre-command context.  It is deliberately a
simulation rather than a claim about clinical or implant performance.  The
signals contain a few useful inductive biases for model and visualization
development: continuous oscillatory phase across the command boundary,
time-varying sensorimotor-band modulation, a damped evoked component,
subject/session variability, and spatially correlated 1/f background noise.

All dataset splits are assigned at the subject level before signals are
generated.  Consequently, downstream windowing cannot leak a subject across
training, validation, and test sets.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]
StringArray = NDArray[np.str_]

_SPLIT_NAMES = ("train", "val", "test")
_DEFAULT_COMMANDS = ("rest", "left_hand", "right_hand", "feet")


@dataclass(slots=True)
class TelemetryDataset:
    """Trial-aligned context and future cortical field-potential telemetry.

    ``context`` and ``future`` have shape ``(trials, channels, samples)``.
    ``response_envelope`` records the simulated post-command modulation and
    has shape ``(trials, future_samples)``.  If acquisition corruptions are
    requested, ``future`` contains the observed signal while ``clean_future``
    retains its uncorrupted counterpart and the corresponding Boolean masks
    identify every affected value.
    """

    context: FloatArray
    future: FloatArray
    command: IntArray
    subject_id: IntArray
    session_id: IntArray
    splits: StringArray
    fs: float
    command_names: tuple[str, ...]
    channel_names: tuple[str, ...]
    response_envelope: FloatArray | None = None
    clean_future: FloatArray | None = None
    artifact_mask: BoolArray | None = None
    packet_loss_mask: BoolArray | None = None

    def __post_init__(self) -> None:
        self.validate()

    @property
    def n_trials(self) -> int:
        """Number of command-aligned trials."""
        return int(self.context.shape[0])

    @property
    def n_channels(self) -> int:
        """Number of telemetry channels."""
        return int(self.context.shape[1])

    @property
    def n_context_samples(self) -> int:
        """Number of pre-command samples per trial."""
        return int(self.context.shape[2])

    @property
    def n_future_samples(self) -> int:
        """Number of post-command samples per trial."""
        return int(self.future.shape[2])

    @property
    def context_seconds(self) -> float:
        """Duration of each context segment in seconds."""
        return self.n_context_samples / self.fs

    @property
    def future_seconds(self) -> float:
        """Duration of each forecast target in seconds."""
        return self.n_future_samples / self.fs

    def split_indices(self, name: str) -> IntArray:
        """Return trial indices for one subject-held-out split."""
        if name not in _SPLIT_NAMES:
            raise ValueError(f"split must be one of {_SPLIT_NAMES}, got {name!r}")
        return np.flatnonzero(self.splits == name).astype(np.int64, copy=False)

    def subjects_for_split(self, name: str) -> IntArray:
        """Return the sorted subject identifiers assigned to ``name``."""
        return np.unique(self.subject_id[self.split_indices(name)]).astype(np.int64, copy=False)

    def split(self, name: str) -> TelemetryDataset:
        """Return a trial subset for one split, preserving all metadata."""
        indices = self.split_indices(name)

        def optional_subset(array: np.ndarray | None) -> np.ndarray | None:
            return None if array is None else array[indices]

        return TelemetryDataset(
            context=self.context[indices],
            future=self.future[indices],
            command=self.command[indices],
            subject_id=self.subject_id[indices],
            session_id=self.session_id[indices],
            splits=self.splits[indices],
            fs=self.fs,
            command_names=self.command_names,
            channel_names=self.channel_names,
            response_envelope=optional_subset(self.response_envelope),
            clean_future=optional_subset(self.clean_future),
            artifact_mask=optional_subset(self.artifact_mask),
            packet_loss_mask=optional_subset(self.packet_loss_mask),
        )

    def validate(self) -> None:
        """Validate shapes, dtypes, identifiers, masks, and split isolation."""
        if self.context.ndim != 3 or self.future.ndim != 3:
            raise ValueError("context and future must both be three-dimensional")
        if self.context.shape[:2] != self.future.shape[:2]:
            raise ValueError("context and future must have matching trials and channels")
        if min(self.context.shape) < 1 or self.future.shape[2] < 1:
            raise ValueError("context and future dimensions must be non-empty")
        if self.context.dtype != np.float32 or self.future.dtype != np.float32:
            raise TypeError("context and future must have dtype float32")
        if not np.isfinite(self.context).all() or not np.isfinite(self.future).all():
            raise ValueError("context and future must contain only finite values")

        trial_fields = {
            "command": self.command,
            "subject_id": self.subject_id,
            "session_id": self.session_id,
            "splits": self.splits,
        }
        for field_name, values in trial_fields.items():
            if values.ndim != 1 or values.shape[0] != self.n_trials:
                raise ValueError(f"{field_name} must have shape ({self.n_trials},)")
        for field_name in ("command", "subject_id", "session_id"):
            values = trial_fields[field_name]
            if values.dtype != np.int64:
                raise TypeError(f"{field_name} must have dtype int64")
        if np.any(self.subject_id < 0) or np.any(self.session_id < 0):
            raise ValueError("subject_id and session_id must be non-negative")

        if self.splits.dtype.kind not in {"U", "O"}:
            raise TypeError("splits must be a string array")
        if self.splits.dtype.kind == "O" and not all(
            isinstance(value, str) for value in self.splits
        ):
            raise TypeError("splits must contain only strings")
        unknown_splits = set(self.splits.tolist()) - set(_SPLIT_NAMES)
        if unknown_splits:
            raise ValueError(f"unknown split labels: {sorted(unknown_splits)}")

        if not np.isfinite(self.fs) or self.fs <= 0:
            raise ValueError("fs must be finite and positive")
        if len(self.command_names) < 2 or len(set(self.command_names)) != len(self.command_names):
            raise ValueError("command_names must contain at least two unique names")
        if len(self.channel_names) != self.n_channels or len(set(self.channel_names)) != len(
            self.channel_names
        ):
            raise ValueError("channel_names must contain one unique name per channel")
        if not all(name and isinstance(name, str) for name in self.command_names):
            raise ValueError("command_names must contain non-empty strings")
        if not all(name and isinstance(name, str) for name in self.channel_names):
            raise ValueError("channel_names must contain non-empty strings")
        if np.any(self.command < 0) or np.any(self.command >= len(self.command_names)):
            raise ValueError("command contains an index outside command_names")

        for subject in np.unique(self.subject_id):
            subject_splits = np.unique(self.splits[self.subject_id == subject])
            if subject_splits.size != 1:
                raise ValueError(f"subject {int(subject)} occurs in multiple splits")
        for session in np.unique(self.session_id):
            session_subjects = np.unique(self.subject_id[self.session_id == session])
            if session_subjects.size != 1:
                raise ValueError(f"session {int(session)} occurs for multiple subjects")

        if self.response_envelope is not None:
            expected = (self.n_trials, self.n_future_samples)
            if self.response_envelope.shape != expected:
                raise ValueError(f"response_envelope must have shape {expected}")
            if self.response_envelope.dtype != np.float32:
                raise TypeError("response_envelope must have dtype float32")
            if not np.isfinite(self.response_envelope).all():
                raise ValueError("response_envelope must contain only finite values")

        expected_future = self.future.shape
        if self.clean_future is not None:
            if self.clean_future.shape != expected_future:
                raise ValueError(f"clean_future must have shape {expected_future}")
            if self.clean_future.dtype != np.float32:
                raise TypeError("clean_future must have dtype float32")
            if not np.isfinite(self.clean_future).all():
                raise ValueError("clean_future must contain only finite values")
        for field_name, mask in (
            ("artifact_mask", self.artifact_mask),
            ("packet_loss_mask", self.packet_loss_mask),
        ):
            if mask is not None and (mask.shape != expected_future or mask.dtype != np.bool_):
                raise TypeError(f"{field_name} must be a bool array with shape {expected_future}")
            if mask is not None and mask.any() and self.clean_future is None:
                raise ValueError(f"clean_future is required when {field_name} captures corruption")


def _validate_simulation_inputs(
    *,
    n_trials: int,
    n_channels: int,
    fs: float,
    context_seconds: float,
    future_seconds: float,
    n_subjects: int,
    sessions_per_subject: int,
    command_names: Sequence[str],
    split_fractions: tuple[float, float, float],
    noise_std: float,
    artifact_probability: float,
    packet_loss_probability: float,
) -> None:
    integer_inputs = {
        "n_trials": n_trials,
        "n_channels": n_channels,
        "n_subjects": n_subjects,
        "sessions_per_subject": sessions_per_subject,
    }
    for name, value in integer_inputs.items():
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if n_subjects < 3:
        raise ValueError("n_subjects must be at least 3 for held-out train/val/test subjects")
    if n_trials < n_subjects:
        raise ValueError("n_trials must be at least n_subjects so every subject is represented")
    if n_trials < len(command_names):
        raise ValueError("n_trials must be at least the number of commands")
    if not np.isfinite(fs) or fs <= 60.0:
        raise ValueError("fs must be finite and greater than 60 Hz to represent the beta band")
    if not np.isfinite(context_seconds) or context_seconds <= 0:
        raise ValueError("context_seconds must be finite and positive")
    if not np.isfinite(future_seconds) or future_seconds <= 0:
        raise ValueError("future_seconds must be finite and positive")
    if len(command_names) < 2 or any(
        not isinstance(name, str) or not name for name in command_names
    ):
        raise ValueError("command_names must contain at least two non-empty strings")
    if len(set(command_names)) != len(command_names):
        raise ValueError("command_names must be unique")
    fractions = np.asarray(split_fractions, dtype=float)
    if fractions.shape != (3,) or np.any(fractions <= 0) or not np.isclose(fractions.sum(), 1.0):
        raise ValueError("split_fractions must be three positive values summing to 1.0")
    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std must be finite and non-negative")
    for name, probability in (
        ("artifact_probability", artifact_probability),
        ("packet_loss_probability", packet_loss_probability),
    ):
        if not np.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1")


def _split_subjects(
    n_subjects: int,
    fractions: tuple[float, float, float],
    rng: np.random.Generator,
) -> StringArray:
    """Allocate complete subjects using largest remainders and non-empty splits."""
    desired = np.asarray(fractions, dtype=float) * n_subjects
    counts = np.floor(desired).astype(int)
    counts[counts == 0] = 1

    while counts.sum() > n_subjects:
        candidates = np.flatnonzero(counts > 1)
        remove_from = candidates[np.argmin(desired[candidates] - counts[candidates])]
        counts[remove_from] -= 1
    while counts.sum() < n_subjects:
        add_to = int(np.argmax(desired - counts))
        counts[add_to] += 1

    subject_order = rng.permutation(n_subjects)
    subject_splits = np.empty(n_subjects, dtype="<U5")
    start = 0
    for name, count in zip(_SPLIT_NAMES, counts, strict=True):
        subject_splits[subject_order[start : start + count]] = name
        start += int(count)
    return subject_splits


def _channel_names(n_channels: int) -> tuple[str, ...]:
    """Create deterministic left-to-right pseudo-cortical channel labels."""
    return tuple(f"CTX{channel:02d}" for channel in range(n_channels))


def _pink_noise(
    n_channels: int,
    n_samples: int,
    rng: np.random.Generator,
    correlation: float = 0.35,
) -> NDArray[np.float64]:
    """Generate unit-variance, spatially correlated 1/f-power noise."""
    white = rng.standard_normal((n_channels, n_samples))
    spectrum = np.fft.rfft(white, axis=-1)
    frequencies = np.fft.rfftfreq(n_samples)
    spectral_scale = np.zeros_like(frequencies)
    spectral_scale[1:] = 1.0 / np.sqrt(frequencies[1:])
    pink = np.fft.irfft(spectrum * spectral_scale[None, :], n=n_samples, axis=-1)
    pink -= pink.mean(axis=-1, keepdims=True)
    pink /= pink.std(axis=-1, keepdims=True) + 1e-8

    distance = np.abs(np.subtract.outer(np.arange(n_channels), np.arange(n_channels)))
    covariance = correlation**distance
    mixing = np.linalg.cholesky(covariance)
    correlated = mixing @ pink
    correlated /= correlated.std(axis=-1, keepdims=True) + 1e-8
    return correlated


def _command_modulation(
    command_name: str,
    command_index: int,
    positions: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]:
    """Return mu/beta amplitude targets and an evoked spatial pattern."""
    n_channels = positions.size
    if command_name == "rest":
        return np.ones(n_channels), np.ones(n_channels), np.zeros(n_channels), 0.0

    if command_name in {"left", "left_hand"}:
        focus = np.exp(-0.5 * ((positions - 0.65) / 0.38) ** 2)
        sign = 1.0
    elif command_name in {"right", "right_hand"}:
        focus = np.exp(-0.5 * ((positions + 0.65) / 0.38) ** 2)
        sign = -1.0
    elif command_name in {"feet", "foot"}:
        focus = np.exp(-0.5 * (positions / 0.32) ** 2)
        sign = 1.0
    else:
        phase = 2.0 * np.pi * command_index / max(2, n_channels)
        focus = 0.5 + 0.5 * np.cos(np.pi * positions + phase)
        sign = -1.0 if command_index % 2 else 1.0

    mu_target = np.clip(1.0 - 0.58 * focus, 0.30, 1.15)
    beta_target = np.clip(1.0 - 0.38 * np.roll(focus, 1), 0.45, 1.15)
    evoked_pattern = sign * (focus - focus.mean())
    norm = np.linalg.norm(evoked_pattern)
    if norm > 0:
        evoked_pattern /= norm
    return mu_target, beta_target, evoked_pattern, 1.0


def _balanced_ids(size: int, n_values: int, rng: np.random.Generator) -> IntArray:
    """Return shuffled identifiers while representing every value."""
    values = np.resize(np.arange(n_values, dtype=np.int64), size)
    return values[rng.permutation(size)]


def _commands_by_subject(
    subject_id: IntArray, n_commands: int, rng: np.random.Generator
) -> IntArray:
    """Balance commands within subjects to limit command/identity confounding."""
    command = np.empty(subject_id.size, dtype=np.int64)
    for subject in np.unique(subject_id):
        indices = np.flatnonzero(subject_id == subject)
        # The offset spreads commands across subjects when trials are sparse.
        values = (np.arange(indices.size, dtype=np.int64) + int(subject)) % n_commands
        command[indices] = values[rng.permutation(indices.size)]
    return command


def _apply_corruptions(
    future: FloatArray,
    *,
    fs: float,
    artifact_probability: float,
    packet_loss_probability: float,
    rng: np.random.Generator,
) -> tuple[FloatArray, FloatArray | None, BoolArray | None, BoolArray | None]:
    """Apply fully masked acquisition artifacts and packet-loss intervals."""
    if artifact_probability == 0.0 and packet_loss_probability == 0.0:
        return future, None, None, None

    observed = future.copy()
    clean = future.copy()
    artifact_mask = np.zeros(future.shape, dtype=np.bool_)
    packet_loss_mask = np.zeros(future.shape, dtype=np.bool_)
    n_trials, n_channels, n_samples = future.shape

    for trial_index in range(n_trials):
        if rng.random() < artifact_probability:
            channel_count = max(1, n_channels // 4)
            channels = rng.choice(n_channels, size=channel_count, replace=False)
            center = int(rng.integers(0, n_samples))
            width = max(1, min(n_samples, int(round(0.025 * fs))))
            sample_index = np.arange(n_samples)
            pulse = np.exp(-0.5 * ((sample_index - center) / width) ** 2)
            affected = pulse > 0.05
            amplitude = float(rng.uniform(2.5, 4.5))
            observed[trial_index, channels] += (amplitude * pulse).astype(np.float32)
            artifact_mask[trial_index, channels[:, None], np.flatnonzero(affected)] = True

        if rng.random() < packet_loss_probability:
            maximum_width = max(1, min(n_samples, int(round(0.08 * fs))))
            width = int(rng.integers(1, maximum_width + 1))
            start = int(rng.integers(0, n_samples - width + 1))
            channel_count = max(1, n_channels // 3)
            channels = rng.choice(n_channels, size=channel_count, replace=False)
            samples = np.arange(start, start + width)
            observed[trial_index, channels[:, None], samples] = 0.0
            packet_loss_mask[trial_index, channels[:, None], samples] = True

    return observed, clean, artifact_mask, packet_loss_mask


def simulate_telemetry(
    *,
    n_trials: int = 96,
    n_channels: int = 8,
    fs: float = 128.0,
    context_seconds: float = 1.0,
    future_seconds: float = 1.0,
    n_subjects: int = 12,
    sessions_per_subject: int = 2,
    command_names: Sequence[str] = _DEFAULT_COMMANDS,
    split_fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
    noise_std: float = 0.35,
    artifact_probability: float = 0.0,
    packet_loss_probability: float = 0.0,
    seed: int = 17,
) -> TelemetryDataset:
    """Simulate command-conditioned context/future cortical telemetry.

    The generator is deterministic for a fixed argument set and seed.  The
    post-command response models broad field-potential motifs suitable for
    software benchmarking; it is not a biophysical brain or stimulation model.
    """
    command_names = tuple(command_names)
    _validate_simulation_inputs(
        n_trials=n_trials,
        n_channels=n_channels,
        fs=fs,
        context_seconds=context_seconds,
        future_seconds=future_seconds,
        n_subjects=n_subjects,
        sessions_per_subject=sessions_per_subject,
        command_names=command_names,
        split_fractions=split_fractions,
        noise_std=noise_std,
        artifact_probability=artifact_probability,
        packet_loss_probability=packet_loss_probability,
    )

    context_samples = int(round(context_seconds * fs))
    future_samples = int(round(future_seconds * fs))
    if context_samples < 2 or future_samples < 2:
        raise ValueError("context_seconds and future_seconds must each span at least two samples")
    total_samples = context_samples + future_samples
    rng = np.random.default_rng(seed)

    # Splits are fixed from subject identifiers before any signal or window is made.
    subject_splits = _split_subjects(n_subjects, split_fractions, rng)
    subject_id = _balanced_ids(n_trials, n_subjects, rng)
    splits = subject_splits[subject_id]
    command = _commands_by_subject(subject_id, len(command_names), rng)

    local_session = rng.integers(0, sessions_per_subject, size=n_trials, dtype=np.int64)
    session_id = subject_id * sessions_per_subject + local_session
    subject_gain = np.clip(1.0 + 0.12 * rng.standard_normal((n_subjects, n_channels)), 0.65, 1.40)
    session_gain = np.clip(
        1.0 + 0.05 * rng.standard_normal((n_subjects * sessions_per_subject, n_channels)),
        0.80,
        1.20,
    )
    session_drift = rng.normal(0.0, 0.10, size=n_subjects * sessions_per_subject)

    context = np.empty((n_trials, n_channels, context_samples), dtype=np.float32)
    future = np.empty((n_trials, n_channels, future_samples), dtype=np.float32)
    response_envelope = np.empty((n_trials, future_samples), dtype=np.float32)
    positions = np.linspace(-1.0, 1.0, n_channels)
    time = np.arange(total_samples, dtype=float) / fs
    future_time = np.arange(future_samples, dtype=float) / fs

    # The modulation starts at zero at the command boundary and then varies over time.
    base_envelope = (1.0 - np.exp(-future_time / 0.10)) * np.exp(-future_time / 1.8)
    evoked_wave = np.exp(-future_time / 0.22) * np.sin(2.0 * np.pi * 5.0 * future_time)
    drift_axis = np.linspace(-0.5, 0.5, total_samples)

    for trial_index in range(n_trials):
        command_index = int(command[trial_index])
        mu_target, beta_target, evoked_pattern, response_scale = _command_modulation(
            command_names[command_index], command_index, positions
        )
        envelope = response_scale * base_envelope
        response_envelope[trial_index] = envelope.astype(np.float32)

        mu_amplitude = np.ones((n_channels, total_samples))
        beta_amplitude = np.ones((n_channels, total_samples))
        mu_amplitude[:, context_samples:] += (mu_target - 1.0)[:, None] * envelope
        beta_amplitude[:, context_samples:] += (beta_target - 1.0)[:, None] * envelope

        mu_frequency = float(rng.uniform(9.0, 12.0))
        beta_frequency = float(rng.uniform(18.0, 25.0))
        mu_phase = rng.uniform(0.0, 2.0 * np.pi, size=n_channels)
        beta_phase = rng.uniform(0.0, 2.0 * np.pi, size=n_channels)
        mu = mu_amplitude * np.sin(2.0 * np.pi * mu_frequency * time[None, :] + mu_phase[:, None])
        beta = (
            0.55
            * beta_amplitude
            * np.sin(2.0 * np.pi * beta_frequency * time[None, :] + beta_phase[:, None])
        )

        trial_signal = mu + beta + noise_std * _pink_noise(n_channels, total_samples, rng)
        trial_signal[:, context_samples:] += (
            0.75 * evoked_pattern[:, None] * evoked_wave[None, :] * response_scale
        )
        gain = subject_gain[subject_id[trial_index]] * session_gain[session_id[trial_index]]
        trial_signal *= gain[:, None]
        trial_signal += session_drift[session_id[trial_index]] * drift_axis[None, :]

        context[trial_index] = trial_signal[:, :context_samples].astype(np.float32)
        future[trial_index] = trial_signal[:, context_samples:].astype(np.float32)

    observed, clean_future, artifact_mask, packet_loss_mask = _apply_corruptions(
        future,
        fs=fs,
        artifact_probability=artifact_probability,
        packet_loss_probability=packet_loss_probability,
        rng=rng,
    )
    return TelemetryDataset(
        context=context,
        future=observed,
        command=command.astype(np.int64, copy=False),
        subject_id=subject_id.astype(np.int64, copy=False),
        session_id=session_id.astype(np.int64, copy=False),
        splits=splits.astype("<U5", copy=False),
        fs=float(fs),
        command_names=command_names,
        channel_names=_channel_names(n_channels),
        response_envelope=response_envelope,
        clean_future=clean_future,
        artifact_mask=artifact_mask,
        packet_loss_mask=packet_loss_mask,
    )

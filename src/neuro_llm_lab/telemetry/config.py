"""Typed YAML configuration for the SynaptiCast telemetry benchmark."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

import yaml

_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class TelemetryDataConfig:
    """Dynamic simulator settings."""

    n_trials: int = 480
    n_channels: int = 8
    fs: float = 128.0
    context_seconds: float = 1.0
    future_seconds: float = 0.5
    n_subjects: int = 15
    sessions_per_subject: int = 2
    command_names: tuple[str, ...] = ("rest", "left_hand", "right_hand", "feet")
    split_fractions: tuple[float, float, float] = (0.6, 0.2, 0.2)
    noise_std: float = 0.15
    artifact_probability: float = 0.0
    packet_loss_probability: float = 0.0


@dataclass(frozen=True, slots=True)
class TelemetryModelConfig:
    """Neural telemetry codec architecture settings."""

    hidden_dim: int = 96
    command_dim: int = 16
    n_spectral_bands: int = 12
    min_log_variance: float = -7.0
    max_log_variance: float = 3.0


@dataclass(frozen=True, slots=True)
class TelemetryOptimizationConfig:
    """Optimization and loss weighting settings."""

    epochs: int = 60
    batch_size: int = 32
    learning_rate: float = 0.002
    weight_decay: float = 0.0001
    gradient_clip_norm: float = 1.0
    early_stopping_patience: int = 12
    early_stopping_min_delta: float = 0.0001
    gaussian_nll_weight: float = 1.0
    response_ce_weight: float = 1.0
    spectral_weight: float = 0.1
    semantic_weight: float = 0.1
    num_workers: int = 0


@dataclass(frozen=True, slots=True)
class TelemetryEvaluationConfig:
    """Statistical, latency, and robustness settings."""

    bootstrap_samples: int = 1000
    calibration_bins: int = 10
    latency_warmup: int = 20
    latency_repeats: int = 200
    corruption_levels: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.35)


@dataclass(frozen=True, slots=True)
class TelemetryExperimentConfig:
    """Complete reproducible telemetry experiment contract."""

    seed: int = 2026
    output_dir: str = "reports/telemetry"
    device: str = "cpu"
    data: TelemetryDataConfig = field(default_factory=TelemetryDataConfig)
    model: TelemetryModelConfig = field(default_factory=TelemetryModelConfig)
    training: TelemetryOptimizationConfig = field(default_factory=TelemetryOptimizationConfig)
    evaluation: TelemetryEvaluationConfig = field(default_factory=TelemetryEvaluationConfig)

    @classmethod
    def load(cls, path: str | Path) -> TelemetryExperimentConfig:
        """Load a strict YAML config, rejecting unknown keys."""
        with Path(path).open(encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        if not isinstance(raw, dict):
            raise ValueError("telemetry config root must be a mapping")
        allowed = {item.name for item in dataclasses.fields(cls)}
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"unknown telemetry config keys: {sorted(unknown)}")
        defaults = cls()
        return cls(
            seed=int(raw.get("seed", defaults.seed)),
            output_dir=str(raw.get("output_dir", defaults.output_dir)),
            device=str(raw.get("device", defaults.device)),
            data=_section(TelemetryDataConfig, raw.get("data")),
            model=_section(TelemetryModelConfig, raw.get("model")),
            training=_section(TelemetryOptimizationConfig, raw.get("training")),
            evaluation=_section(TelemetryEvaluationConfig, raw.get("evaluation")),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON/YAML-safe nested mapping."""
        return dataclasses.asdict(self)


def _section(section_type: type[_T], values: object) -> _T:
    if values is None:
        return section_type()
    if not isinstance(values, dict):
        raise ValueError(f"{section_type.__name__} must be a mapping")
    allowed = {
        item.name
        for item in dataclasses.fields(section_type)  # type: ignore[arg-type]
    }
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"unknown {section_type.__name__} keys: {sorted(unknown)}")
    converted = dict(values)
    for tuple_field in ("command_names", "split_fractions", "corruption_levels"):
        if tuple_field in converted and isinstance(converted[tuple_field], list):
            converted[tuple_field] = tuple(converted[tuple_field])
    return section_type(**converted)

"""Typed, YAML-backed configuration for the whole pipeline.

The configuration is a tree of frozen-ish dataclasses. We deliberately keep it
as plain dataclasses (rather than pydantic) to avoid a heavy dependency while
still getting type hints, defaults, validation, and IDE completion.

Design goals:

* One YAML file fully describes a run (data -> preprocessing -> model ->
  training -> evaluation -> tracking).
* Every field has a laptop-friendly CPU default.
* ``Config.load`` supports dotted-key overrides (e.g. ``training.epochs=3``)
  so the CLI and tests can tweak a base config without editing files.
* Paths are resolved relative to a configurable project root, never hard-coded.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_type_hints

import yaml

# --------------------------------------------------------------------------- #
# Section dataclasses
# --------------------------------------------------------------------------- #


@dataclass
class PathsConfig:
    """Filesystem layout. All paths are relative to ``root`` unless absolute."""

    root: str = "."
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    models_dir: str = "models"
    reports_dir: str = "reports"
    runs_dir: str = "runs"

    def resolve(self, name: str) -> Path:
        """Return an absolute path for one of the directory fields."""
        root = Path(self.root).expanduser().resolve()
        rel = getattr(self, name)
        p = Path(rel)
        return p if p.is_absolute() else (root / p)


@dataclass
class DataConfig:
    """Synthetic neural-style dataset parameters."""

    name: str = "synthetic_motor_intent"
    n_trials: int = 480
    n_channels: int = 16
    fs: float = 256.0  # sampling rate (Hz)
    trial_seconds: float = 2.0
    classes: list[str] = field(default_factory=lambda: ["rest", "left_hand", "right_hand", "feet"])
    # Relative class frequencies (un-normalized weights).
    class_weights: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0, 1.0])
    # Oscillatory bands (Hz) that carry class-discriminative power.
    mu_band: tuple[float, float] = (8.0, 13.0)
    beta_band: tuple[float, float] = (13.0, 30.0)
    # Event / artifact controls.
    spike_rate_hz: float = 4.0
    artifact_prob: float = 0.25
    line_noise_hz: float = 60.0
    noise_std: float = 0.6
    # Realism / difficulty knobs. Trial-to-trial pattern jitter and per-subject
    # channel-gain offsets make a single global band-power template imperfect —
    # mirroring the non-stationarity and cross-subject variability of real BCI
    # data, and giving the decoding task genuine headroom above the baseline.
    n_subjects: int = 4
    pattern_jitter: float = 0.0  # per-trial multiplicative jitter on ERD gains
    subject_gain_std: float = 0.0  # per-subject channel-gain heterogeneity
    # Split fractions (train/val/test); must sum to 1.0.
    split: tuple[float, float, float] = (0.7, 0.15, 0.15)
    storage_format: str = "hdf5"  # one of: hdf5, npz, parquet, torch
    seed: int = 1337

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    @property
    def n_samples(self) -> int:
        return int(round(self.trial_seconds * self.fs))


@dataclass
class PreprocessConfig:
    """Filtering, normalization, and windowing."""

    bandpass: tuple[float, float] = (1.0, 40.0)
    bandpass_order: int = 4
    notch_hz: float = 60.0
    notch_q: float = 30.0
    normalize: str = "zscore"  # zscore | robust | none
    window_size: int = 128
    window_stride: int = 64
    drop_artifact_windows: bool = False
    artifact_zthresh: float = 6.0


@dataclass
class ModelConfig:
    """Model architecture. ``kind`` selects the family."""

    kind: str = "transformer"  # baseline | cnn | transformer
    # --- classical baseline ---
    baseline_algo: str = "random_forest"  # logreg | random_forest | gboost
    # --- shared deep config ---
    d_model: int = 96
    dropout: float = 0.1
    # --- cnn ---
    cnn_channels: list[int] = field(default_factory=lambda: [32, 64, 96])
    cnn_kernel: int = 7
    use_lstm: bool = True
    lstm_hidden: int = 96
    # --- transformer ---
    patch_size: int = 16
    patch_stride: int = 16
    n_heads: int = 6
    n_layers: int = 4
    ffn_mult: int = 4
    max_patches: int = 64
    pos_encoding: str = "sincos"  # sincos | learned
    reconstruction_head: bool = True
    conv_stem: bool = True
    encoder_type: str = "torch"  # torch | gated
    stochastic_depth: float = 0.0


@dataclass
class SSLConfig:
    """Self-supervised pretraining objective."""

    objective: str = "masked"  # masked | contrastive | next_window
    mask_ratio: float = 0.5
    mask_span: int = 2  # consecutive patches per mask span
    contrastive_temp: float = 0.2
    epochs: int = 8


@dataclass
class TrainingConfig:
    """Optimization / loop settings (shared by all deep models)."""

    epochs: int = 12
    batch_size: int = 64
    lr: float = 3.0e-4
    weight_decay: float = 1.0e-4
    warmup_ratio: float = 0.05
    scheduler: str = "cosine"  # cosine | onecycle | none
    grad_clip: float = 1.0
    early_stopping_patience: int = 6
    amp: bool = True  # mixed precision (auto-disabled on CPU)
    num_workers: int = 0
    device: str = "auto"  # auto | cpu | cuda | mps
    label_smoothing: float = 0.0
    log_every: int = 10
    monitor: str = "val_f1_macro"
    monitor_mode: str = "max"  # max | min


@dataclass
class EvalConfig:
    """Evaluation + representation analysis."""

    probe_max_iter: int = 1000
    embedding_method: str = "pca"  # pca | umap
    umap_neighbors: int = 15
    roc_auc: bool = True
    make_figures: bool = True


@dataclass
class TrackingConfig:
    """Experiment tracking backend."""

    backend: str = "local"  # local | mlflow | wandb
    experiment: str = "neuro-llm-research-lab"
    run_name: str | None = None
    tags: dict[str, str] = field(default_factory=dict)


@dataclass
class Config:
    """Root configuration object."""

    seed: int = 1337
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    ssl: SSLConfig = field(default_factory=SSLConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Config:
        """Build a Config from a (possibly partial) nested dict."""
        return _from_dict(cls, data or {})

    @classmethod
    def load(
        cls,
        path: str | Path | None = None,
        overrides: list[str] | None = None,
    ) -> Config:
        """Load a config from YAML and apply ``key.subkey=value`` overrides."""
        raw: dict[str, Any] = {}
        if path is not None:
            with open(path, encoding="utf-8") as fh:
                raw = yaml.safe_load(fh) or {}
            if not isinstance(raw, dict):  # pragma: no cover - defensive
                raise ValueError(f"Config root must be a mapping, got {type(raw)}")
        for ov in overrides or []:
            _apply_override(raw, ov)
        cfg = cls.from_dict(raw)
        cfg.validate()
        return cfg

    # ------------------------------------------------------------------ #
    # Serialization / validation
    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict[str, Any]:
        return _to_dict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False)

    def validate(self) -> None:
        """Fail fast on internally inconsistent configurations."""
        s = self.data.split
        if abs(sum(s) - 1.0) > 1e-6:
            raise ValueError(f"data.split must sum to 1.0, got {s} (sum={sum(s)})")
        if len(self.data.class_weights) != self.data.n_classes:
            raise ValueError("data.class_weights length must equal number of classes")
        if self.preprocess.window_size > self.data.n_samples:
            raise ValueError(
                f"preprocess.window_size ({self.preprocess.window_size}) exceeds "
                f"trial length ({self.data.n_samples} samples)"
            )
        if self.model.kind not in {"baseline", "cnn", "transformer"}:
            raise ValueError(f"Unknown model.kind: {self.model.kind}")
        if self.model.encoder_type not in {"torch", "gated"}:
            raise ValueError(f"Unknown model.encoder_type: {self.model.encoder_type}")
        if self.data.storage_format not in {"hdf5", "npz", "parquet", "torch"}:
            raise ValueError(f"Unknown data.storage_format: {self.data.storage_format}")


# --------------------------------------------------------------------------- #
# Helpers (dataclass <-> dict, dotted overrides)
# --------------------------------------------------------------------------- #


def _from_dict(cls: type, data: dict[str, Any]) -> Any:
    """Recursively instantiate nested dataclasses, ignoring unknown keys.

    ``from __future__ import annotations`` turns field annotations into strings,
    so we resolve them to real types with ``get_type_hints`` to detect nested
    dataclasses and tuple fields.
    """
    kwargs: dict[str, Any] = {}
    type_hints = get_type_hints(cls)
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        ftype = type_hints.get(f.name, f.type)
        if is_dataclass(ftype) and isinstance(value, dict):
            kwargs[f.name] = _from_dict(ftype, value)
        elif isinstance(value, list) and _annotation_is_tuple(ftype):
            kwargs[f.name] = tuple(value)
        else:
            kwargs[f.name] = value
    unknown = set(data) - {f.name for f in fields(cls)}
    if unknown:
        # Surface typos loudly but don't crash on extension fields.
        import warnings

        warnings.warn(
            f"Ignoring unknown config keys for {cls.__name__}: {sorted(unknown)}",
            stacklevel=2,
        )
    return cls(**kwargs)


def _annotation_is_tuple(annotation: Any) -> bool:
    return "tuple" in str(annotation).lower()


def _to_dict(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _to_dict(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, tuple):
        return list(obj)
    if isinstance(obj, list):
        return [_to_dict(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _to_dict(v) for k, v in obj.items()}
    return obj


def _coerce_scalar(text: str) -> Any:
    """Best-effort YAML-style coercion of an override value."""
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:  # pragma: no cover - defensive
        return text


def _apply_override(raw: dict[str, Any], override: str) -> None:
    if "=" not in override:
        raise ValueError(f"Override must be 'key.subkey=value', got: {override!r}")
    key, value = override.split("=", 1)
    parts = key.strip().split(".")
    node = raw
    for part in parts[:-1]:
        node = node.setdefault(part, {})
        if not isinstance(node, dict):  # pragma: no cover - defensive
            raise ValueError(f"Cannot descend into non-mapping at {part!r} in {override!r}")
    node[parts[-1]] = _coerce_scalar(value.strip())


def replace(cfg: Config, **section_overrides: Any) -> Config:
    """Return a shallow copy of ``cfg`` with whole sections replaced."""
    return dataclasses.replace(cfg, **section_overrides)

"""Synthetic neural-style time-series generation.

The generator produces a multi-channel, trial-structured dataset that mimics
the statistics of non-invasive motor-imagery BCI recordings (think EEG/ECoG):

* **Oscillatory rhythms** in the mu (8-13 Hz) and beta (13-30 Hz) bands whose
  amplitude is modulated *per channel and per class*. This emulates
  event-related desynchronization (ERD): imagining a left-hand movement
  suppresses sensorimotor rhythm power over the contralateral (right)
  hemisphere. ERD is the canonical feature real BCIs decode.
* **1/f (pink) background** activity, the hallmark spectral shape of neural LFP.
* **Spike-like events** modelled as a Poisson process with biphasic waveforms.
* **Line noise** at the mains frequency (50/60 Hz).
* **Artifacts** — blink-like transients and slow drifts injected on a fraction
  of trials, with a per-sample ground-truth mask for artifact-detection eval.

Everything is driven by a single seed for reproducibility, and the spatial
class patterns are deterministic so the decoding problem is well-posed but
non-trivial (a classical baseline gets it partly; deep models do better).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from neuro_llm_lab.config import DataConfig
from neuro_llm_lab.logging_utils import get_logger
from neuro_llm_lab.seed import new_rng

logger = get_logger(__name__)


@dataclass
class RawDataset:
    """Container for a generated raw dataset.

    Attributes
    ----------
    X:
        Float32 array of shape ``(n_trials, n_channels, n_samples)``.
    y:
        Int64 class labels of shape ``(n_trials,)``.
    splits:
        Array of strings (``train``/``val``/``test``) of shape ``(n_trials,)``.
    metadata:
        Trial-level table (one row per trial).
    artifact_mask:
        Bool array ``(n_trials, n_samples)`` — True where an artifact is present.
    """

    X: np.ndarray
    y: np.ndarray
    splits: np.ndarray
    metadata: pd.DataFrame
    artifact_mask: np.ndarray
    fs: float
    classes: list[str]
    channel_names: list[str]

    @property
    def n_trials(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_channels(self) -> int:
        return int(self.X.shape[1])

    @property
    def n_samples(self) -> int:
        return int(self.X.shape[2])

    def split_indices(self, name: str) -> np.ndarray:
        return np.where(self.splits == name)[0]

    def subset(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        idx = self.split_indices(name)
        return self.X[idx], self.y[idx]


# --------------------------------------------------------------------------- #
# Channel topography & class-conditional spatial patterns
# --------------------------------------------------------------------------- #


def _channel_names(n_channels: int) -> list[str]:
    """Pseudo 10-20 style names spread left -> center -> right."""
    base = ["F", "FC", "C", "CP", "P"]
    names: list[str] = []
    i = 0
    while len(names) < n_channels:
        row = base[i % len(base)]
        hemi = i % 3
        suffix = {0: "L", 1: "z", 2: "R"}[hemi]
        names.append(f"{row}{suffix}{i}")
        i += 1
    return names[:n_channels]


def _hemisphere_index(n_channels: int) -> np.ndarray:
    """0 = left, 1 = center, 2 = right for each channel."""
    return np.arange(n_channels) % 3


def class_spatial_gains(
    classes: list[str], n_channels: int, rng: np.random.Generator
) -> dict[int, dict[str, np.ndarray]]:
    """Per-class, per-channel amplitude gains for mu and beta bands.

    Gains < 1 model ERD (power suppression). The mapping is intentionally
    physiologically flavoured: contralateral suppression for hand classes,
    central suppression for feet, near-baseline for rest.
    """
    hemi = _hemisphere_index(n_channels)
    gains: dict[int, dict[str, np.ndarray]] = {}
    for ci, name in enumerate(classes):
        mu = np.ones(n_channels)
        beta = np.ones(n_channels)
        if name == "rest":
            pass  # baseline rhythm everywhere
        elif name in ("left_hand", "left"):
            mu[hemi == 2] *= 0.45  # contralateral (right hemisphere) ERD
            beta[hemi == 2] *= 0.6
            mu[hemi == 0] *= 1.1  # mild ipsilateral ERS
        elif name in ("right_hand", "right"):
            mu[hemi == 0] *= 0.45
            beta[hemi == 0] *= 0.6
            mu[hemi == 2] *= 1.1
        elif name in ("feet", "foot"):
            mu[hemi == 1] *= 0.4
            beta[hemi == 1] *= 0.55
        else:  # generic distinct pattern for any extra class
            pick = rng.choice(np.arange(n_channels), size=max(1, n_channels // 3), replace=False)
            mu[pick] *= 0.5
            beta[pick] *= 0.65
        # small deterministic jitter so channels aren't identical within a region
        mu *= 1.0 + 0.05 * rng.standard_normal(n_channels)
        beta *= 1.0 + 0.05 * rng.standard_normal(n_channels)
        gains[ci] = {"mu": np.clip(mu, 0.1, 2.0), "beta": np.clip(beta, 0.1, 2.0)}
    return gains


# --------------------------------------------------------------------------- #
# Signal primitives
# --------------------------------------------------------------------------- #


def _pink_noise(n_channels: int, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """1/f background via spectral shaping of white noise."""
    white = rng.standard_normal((n_channels, n_samples))
    spec = np.fft.rfft(white, axis=1)
    freqs = np.fft.rfftfreq(n_samples, d=1.0)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.sqrt(freqs[1:])  # amplitude ~ 1/sqrt(f) -> power ~ 1/f
    shaped = spec * scale[None, :]
    out = np.fft.irfft(shaped, n=n_samples, axis=1)
    out /= out.std(axis=1, keepdims=True) + 1e-8
    return out


def _band_oscillation(
    band: tuple[float, float],
    gain: np.ndarray,
    n_samples: int,
    fs: float,
    rng: np.random.Generator,
    n_components: int = 3,
) -> np.ndarray:
    """Narrowband oscillation per channel as a sum of jittered sinusoids."""
    n_channels = gain.shape[0]
    t = np.arange(n_samples) / fs
    sig = np.zeros((n_channels, n_samples))
    for _ in range(n_components):
        f = float(rng.uniform(band[0], band[1]))
        phase: np.ndarray = np.asarray(rng.uniform(0, 2 * np.pi, size=n_channels))
        # slow amplitude envelope makes the rhythm wax and wane like real ERD
        env: np.ndarray = np.asarray(
            1.0
            + 0.3
            * np.sin(2 * np.pi * float(rng.uniform(0.5, 1.5)) * t + float(rng.uniform(0, np.pi)))
        )
        sig += np.cos(2 * np.pi * f * t[None, :] + phase[:, None]) * env[None, :]
    sig /= n_components
    return sig * gain[:, None]


def _spike_train(
    n_channels: int, n_samples: int, fs: float, rate_hz: float, rng: np.random.Generator
) -> np.ndarray:
    """Sparse biphasic spike events (Poisson arrivals)."""
    out = np.zeros((n_channels, n_samples))
    if rate_hz <= 0:
        return out
    width = max(3, int(0.004 * fs))  # ~4 ms
    tw = np.linspace(-1.5, 1.5, 2 * width)
    waveform = tw * np.exp(-(tw**2))  # biphasic
    waveform /= np.abs(waveform).max()
    expected = rate_hz * (n_samples / fs)
    for ch in range(n_channels):
        n_spikes = rng.poisson(expected)
        for _ in range(int(n_spikes)):
            t0 = rng.integers(0, n_samples)
            amp = rng.uniform(1.5, 3.0)
            s = slice(t0 - width, t0 + width)
            seg = out[ch, max(0, t0 - width) : min(n_samples, t0 + width)]
            wf = waveform[: seg.shape[0]] if t0 - width >= 0 else waveform[-seg.shape[0] :]
            out[ch, max(0, t0 - width) : min(n_samples, t0 + width)] += amp * wf
            _ = s
    return out


def _inject_artifact(
    trial: np.ndarray, fs: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Add a blink-like transient or slow drift; return (signal, sample_mask)."""
    n_channels, n_samples = trial.shape
    mask = np.zeros(n_samples, dtype=bool)
    kind = rng.choice(["blink", "drift", "pop"])
    if kind == "blink":
        center = rng.integers(int(0.1 * n_samples), int(0.9 * n_samples))
        width = max(5, int(0.08 * fs))
        idx = np.arange(n_samples)
        bump = np.exp(-0.5 * ((idx - center) / width) ** 2)
        affected = rng.choice(n_channels, size=max(1, n_channels // 4), replace=False)
        trial[affected] += rng.uniform(4, 8) * bump[None, :]
        mask[np.abs(bump) > 0.05] = True
    elif kind == "drift":
        start = rng.integers(0, n_samples // 2)
        ramp = np.zeros(n_samples)
        ramp[start:] = np.linspace(0, rng.uniform(3, 6), n_samples - start)
        ch = rng.integers(0, n_channels)
        trial[ch] += ramp
        mask[start:] = True
    else:  # electrode "pop": brief saturation on one channel
        t0 = rng.integers(0, n_samples - 5)
        ch = rng.integers(0, n_channels)
        trial[ch, t0 : t0 + 4] += rng.uniform(6, 10)
        mask[t0 : t0 + 4] = True
    return trial, mask


# --------------------------------------------------------------------------- #
# Stratified splitting
# --------------------------------------------------------------------------- #


def stratified_split(
    y: np.ndarray, fractions: tuple[float, float, float], rng: np.random.Generator
) -> np.ndarray:
    """Return per-trial split labels, stratified by class."""
    splits = np.empty(y.shape[0], dtype=object)
    f_train, f_val, _ = fractions
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_tr = int(round(f_train * n))
        n_va = int(round(f_val * n))
        splits[idx[:n_tr]] = "train"
        splits[idx[n_tr : n_tr + n_va]] = "val"
        splits[idx[n_tr + n_va :]] = "test"
    return splits.astype("<U5")


# --------------------------------------------------------------------------- #
# Top-level generator
# --------------------------------------------------------------------------- #


def generate_dataset(cfg: DataConfig) -> RawDataset:
    """Generate a full :class:`RawDataset` from a :class:`DataConfig`."""
    rng = new_rng(cfg.seed)
    n_ch = cfg.n_channels
    n_s = cfg.n_samples
    fs = cfg.fs
    classes = list(cfg.classes)
    ch_names = _channel_names(n_ch)
    gains = class_spatial_gains(classes, n_ch, new_rng(cfg.seed + 1))

    weights = np.asarray(cfg.class_weights, dtype=float)
    probs = weights / weights.sum()
    y = rng.choice(len(classes), size=cfg.n_trials, p=probs)

    # Assign a subject per trial and precompute per-subject channel-gain offsets
    # (a fixed spatial "fingerprint" per subject) to inject cross-subject
    # heterogeneity, the way real montages/anatomy differ across people.
    n_subjects = max(1, cfg.n_subjects)
    subjects = rng.integers(0, n_subjects, size=cfg.n_trials)
    subj_rng = new_rng(cfg.seed + 3)
    subject_gains = np.clip(
        1.0 + cfg.subject_gain_std * subj_rng.standard_normal((n_subjects, n_ch)), 0.2, 2.5
    )

    X = np.zeros((cfg.n_trials, n_ch, n_s), dtype=np.float32)
    artifact_mask = np.zeros((cfg.n_trials, n_s), dtype=bool)
    snrs = np.zeros(cfg.n_trials, dtype=np.float32)
    has_artifact = np.zeros(cfg.n_trials, dtype=bool)

    for i in range(cfg.n_trials):
        ci = int(y[i])
        subj_gain = subject_gains[subjects[i]]
        # Per-trial multiplicative jitter on the class ERD template (non-stationarity).
        jitter_mu = 1.0 + cfg.pattern_jitter * rng.standard_normal(n_ch)
        jitter_beta = 1.0 + cfg.pattern_jitter * rng.standard_normal(n_ch)
        mu_gain = np.clip(gains[ci]["mu"] * subj_gain * jitter_mu, 0.05, 3.0)
        beta_gain = np.clip(gains[ci]["beta"] * subj_gain * jitter_beta, 0.05, 3.0)
        mu = _band_oscillation(cfg.mu_band, mu_gain, n_s, fs, rng)
        beta = 0.6 * _band_oscillation(cfg.beta_band, beta_gain, n_s, fs, rng)
        rhythm = mu + beta
        background = cfg.noise_std * _pink_noise(n_ch, n_s, rng)
        spikes = 0.3 * _spike_train(n_ch, n_s, fs, cfg.spike_rate_hz, rng)
        t = np.arange(n_s) / fs
        line = 0.2 * np.sin(2 * np.pi * cfg.line_noise_hz * t)[None, :]

        trial = rhythm + background + spikes + line
        # white sensor noise
        trial += 0.1 * rng.standard_normal((n_ch, n_s))

        # signal vs noise power before artifacts (for SNR metadata)
        sig_p = float(np.mean(rhythm**2))
        noise_p = float(np.mean((background + spikes + line) ** 2)) + 1e-8
        snrs[i] = 10.0 * np.log10(sig_p / noise_p)

        if rng.random() < cfg.artifact_prob:
            trial, mask = _inject_artifact(trial, fs, rng)
            artifact_mask[i] = mask
            has_artifact[i] = True

        X[i] = trial.astype(np.float32)

    splits = stratified_split(y, cfg.split, new_rng(cfg.seed + 2))

    metadata = pd.DataFrame(
        {
            "trial_id": np.arange(cfg.n_trials),
            "label": y,
            "label_name": [classes[int(c)] for c in y],
            "split": splits,
            "subject": subjects.astype(int),
            "session": (rng.integers(0, 2, size=cfg.n_trials)).astype(int),
            "has_artifact": has_artifact,
            "snr_db": snrs,
        }
    )

    logger.info(
        "Generated %d trials | %d ch x %d samples @ %.0f Hz | classes=%s | artifacts=%.0f%%",
        cfg.n_trials,
        n_ch,
        n_s,
        fs,
        classes,
        100 * has_artifact.mean(),
    )
    return RawDataset(
        X=X,
        y=y.astype(np.int64),
        splits=splits,
        metadata=metadata,
        artifact_mask=artifact_mask,
        fs=fs,
        classes=classes,
        channel_names=ch_names,
    )

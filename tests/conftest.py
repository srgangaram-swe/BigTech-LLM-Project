from __future__ import annotations

import pytest

from neuro_llm_lab.config import DataConfig, PreprocessConfig, TrainingConfig


@pytest.fixture
def small_data_config() -> DataConfig:
    return DataConfig(
        name="unit",
        n_trials=36,
        n_channels=4,
        fs=128.0,
        trial_seconds=1.0,
        classes=["rest", "left_hand", "right_hand"],
        class_weights=[1.0, 1.0, 1.0],
        spike_rate_hz=2.0,
        artifact_prob=0.35,
        noise_std=0.3,
        split=(0.6, 0.2, 0.2),
        storage_format="npz",
        seed=123,
    )


@pytest.fixture
def preprocess_config() -> PreprocessConfig:
    return PreprocessConfig(
        bandpass=(1.0, 40.0),
        bandpass_order=2,
        notch_hz=60.0,
        normalize="zscore",
        window_size=32,
        window_stride=16,
    )


@pytest.fixture
def fast_training_config() -> TrainingConfig:
    return TrainingConfig(
        epochs=1,
        batch_size=6,
        lr=1.0e-3,
        scheduler="none",
        grad_clip=1.0,
        early_stopping_patience=2,
        amp=False,
        num_workers=0,
        device="cpu",
    )

from __future__ import annotations

import numpy as np

from neuro_llm_lab.data.io import dataset_fingerprint, load_raw_dataset, save_raw_dataset
from neuro_llm_lab.data.preprocessing import fit_normalizer, preprocess_dataset
from neuro_llm_lab.data.synthetic import generate_dataset
from neuro_llm_lab.data.windowing import window_dataset


def test_synthetic_generation_is_reproducible(small_data_config):
    ds1 = generate_dataset(small_data_config)
    ds2 = generate_dataset(small_data_config)

    assert ds1.X.shape == (36, 4, 128)
    assert ds1.artifact_mask.shape == (36, 128)
    assert ds1.classes == ["rest", "left_hand", "right_hand"]
    assert {"train", "val", "test"}.issubset(set(ds1.splits.tolist()))
    np.testing.assert_allclose(ds1.X, ds2.X)
    np.testing.assert_array_equal(ds1.y, ds2.y)
    assert dataset_fingerprint(small_data_config) == dataset_fingerprint(small_data_config)


def test_raw_dataset_npz_roundtrip(tmp_path, small_data_config):
    ds = generate_dataset(small_data_config)
    save_raw_dataset(ds, tmp_path, fmt="npz", cfg=small_data_config)

    loaded = load_raw_dataset(tmp_path)

    np.testing.assert_allclose(loaded.X, ds.X)
    np.testing.assert_array_equal(loaded.y, ds.y)
    np.testing.assert_array_equal(loaded.splits, ds.splits)
    assert loaded.metadata.columns.tolist() == ds.metadata.columns.tolist()


def test_raw_dataset_torch_roundtrip_uses_safe_loader(tmp_path, small_data_config):
    ds = generate_dataset(small_data_config)
    save_raw_dataset(ds, tmp_path, fmt="torch", cfg=small_data_config)

    loaded = load_raw_dataset(tmp_path)

    np.testing.assert_allclose(loaded.X, ds.X)
    np.testing.assert_array_equal(loaded.y, ds.y)
    np.testing.assert_array_equal(loaded.splits, ds.splits)


def test_preprocessing_normalizes_training_split_and_windows(
    small_data_config,
    preprocess_config,
):
    raw = generate_dataset(small_data_config)
    processed, normalizer = preprocess_dataset(raw, preprocess_config)
    windowed = window_dataset(processed, preprocess_config)

    train_idx = processed.split_indices("train")
    train_flat = processed.X[train_idx].transpose(1, 0, 2).reshape(processed.n_channels, -1)

    np.testing.assert_allclose(train_flat.mean(axis=1), np.zeros(processed.n_channels), atol=1e-5)
    np.testing.assert_allclose(train_flat.std(axis=1), np.ones(processed.n_channels), atol=1e-5)
    assert normalizer.method == "zscore"
    assert windowed.X.shape[1:] == (small_data_config.n_channels, preprocess_config.window_size)
    assert windowed.n_windows == raw.n_trials * 7


def test_fit_normalizer_supports_robust_and_none_methods(small_data_config):
    ds = generate_dataset(small_data_config)

    robust = fit_normalizer(ds.X, method="robust")
    identity = fit_normalizer(ds.X, method="none")

    assert robust.scale.shape == (small_data_config.n_channels,)
    np.testing.assert_allclose(identity.center, 0.0)
    np.testing.assert_allclose(identity.scale, 1.0)

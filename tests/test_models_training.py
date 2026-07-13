from __future__ import annotations

import numpy as np
import torch

from neuro_llm_lab.config import ModelConfig
from neuro_llm_lab.data.dataset import compute_class_weights, make_dataloaders
from neuro_llm_lab.data.windowing import WindowedDataset
from neuro_llm_lab.models.cnn import CNN1D
from neuro_llm_lab.models.factory import build_deep_model, count_parameters
from neuro_llm_lab.models.transformer import TimeSeriesTransformer
from neuro_llm_lab.training.callbacks import Checkpointer, EarlyStopping
from neuro_llm_lab.training.ssl import make_patch_mask, nt_xent_loss
from neuro_llm_lab.training.trainer import SupervisedTrainer


def _toy_windowed() -> WindowedDataset:
    rng = np.random.default_rng(0)
    n = 24
    splits = np.array(["train"] * 15 + ["val"] * 5 + ["test"] * 4)
    y = np.arange(n) % 3
    return WindowedDataset(
        X=rng.normal(size=(n, 4, 32)).astype(np.float32),
        y=y.astype(np.int64),
        splits=splits.astype("<U5"),
        trial_id=np.arange(n),
        is_artifact=np.zeros(n, dtype=bool),
        fs=128.0,
        classes=["rest", "left_hand", "right_hand"],
        channel_names=[f"ch{i}" for i in range(4)],
        window_size=32,
        window_stride=16,
    )


def test_cnn_and_transformer_forward_shapes():
    x = torch.randn(3, 4, 64)

    cnn = CNN1D(
        n_channels=4,
        window_size=64,
        n_classes=3,
        channels=[8],
        kernel=3,
        use_lstm=False,
        d_model=16,
    )
    assert cnn(x).shape == (3, 3)
    assert cnn.embed(x).shape == (3, 16)

    transformer = TimeSeriesTransformer(
        n_channels=4,
        window_size=64,
        n_classes=3,
        d_model=16,
        n_heads=4,
        n_layers=1,
        ffn_mult=2,
        patch_size=16,
        patch_stride=16,
        max_patches=8,
    )
    mask = torch.zeros(3, transformer.n_patches, dtype=torch.bool)
    mask[:, ::2] = True
    recon, target = transformer.masked_reconstruct(x, mask)

    assert transformer(x).shape == (3, 3)
    assert transformer.embed(x).shape == (3, 16)
    assert recon.shape == target.shape == (3, 4, 64)


def test_factory_and_ssl_helpers():
    cfg = ModelConfig(
        kind="transformer",
        d_model=16,
        n_heads=4,
        n_layers=1,
        ffn_mult=2,
        patch_size=8,
        patch_stride=8,
        max_patches=8,
    )
    model = build_deep_model(cfg, n_channels=2, window_size=32, n_classes=3)
    generator = torch.Generator().manual_seed(0)
    mask = make_patch_mask(batch=5, n_patches=4, mask_ratio=0.5, mask_span=1, generator=generator)
    z1 = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
    z2 = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)

    assert count_parameters(model) > 0
    assert mask.shape == (5, 4)
    assert mask.any(dim=1).all()
    assert nt_xent_loss(z1, z2).item() > 0


def test_next_patch_prediction_is_causally_invariant():
    """Changing a future target cannot alter its preceding prediction."""
    torch.manual_seed(11)
    model = TimeSeriesTransformer(
        n_channels=4,
        window_size=64,
        n_classes=3,
        d_model=32,
        n_heads=4,
        n_layers=1,
        patch_size=16,
        patch_stride=16,
        dropout=0.0,
    ).eval()
    original = torch.randn(2, 4, 64)
    changed = original.clone()
    changed[:, :, -16:] += 100.0

    with torch.no_grad():
        original_prediction, _ = model.next_window_predict(original)
        changed_prediction, _ = model.next_window_predict(changed)

    # This prediction is emitted by the penultimate patch and targets the
    # modified final patch. Causal attention makes it independent of the target.
    torch.testing.assert_close(original_prediction[:, -1], changed_prediction[:, -1])


def test_supervised_trainer_runs_one_epoch(tmp_path, fast_training_config):
    windowed = _toy_windowed()
    loaders = make_dataloaders(windowed, batch_size=fast_training_config.batch_size)
    model = CNN1D(
        n_channels=4,
        window_size=32,
        n_classes=3,
        channels=[6],
        kernel=3,
        use_lstm=False,
        d_model=12,
    )
    weights = compute_class_weights(windowed.split("train").y, n_classes=3)
    trainer = SupervisedTrainer(
        model,
        fast_training_config,
        torch.device("cpu"),
        n_classes=3,
        class_weights=weights,
        ckpt_dir=tmp_path,
    )

    state = trainer.fit(loaders)
    metrics = trainer.evaluate(loaders["test"])

    assert state.history
    assert (tmp_path / "last.pt").exists()
    assert "test_accuracy" in metrics


def test_callbacks_track_improvement(tmp_path):
    early = EarlyStopping(patience=2, mode="max")
    assert early.step(0.1) is True
    assert early.step(0.1) is False
    assert early.step(0.1) is False
    assert early.should_stop is True

    model = torch.nn.Linear(2, 2)
    ckpt = Checkpointer(tmp_path, monitor="val_accuracy", mode="max")
    assert ckpt.save(model, 1, {"val_accuracy": 0.5}) is True
    assert ckpt.save(model, 2, {"val_accuracy": 0.4}) is False
    assert ckpt.best_path.exists()

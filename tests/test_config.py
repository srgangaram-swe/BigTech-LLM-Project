from __future__ import annotations

import pytest

from neuro_llm_lab.config import Config


def test_config_loads_yaml_and_dotted_overrides(tmp_path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        """
seed: 7
data:
  n_trials: 20
  n_channels: 4
  fs: 128.0
  trial_seconds: 1.0
  classes: [rest, left_hand]
  class_weights: [1.0, 1.0]
preprocess:
  window_size: 32
model:
  kind: transformer
""",
        encoding="utf-8",
    )

    cfg = Config.load(
        cfg_path,
        overrides=["training.epochs=2", "model.d_model=32", "ssl.mask_ratio=0.25"],
    )

    assert cfg.seed == 7
    assert cfg.training.epochs == 2
    assert cfg.model.d_model == 32
    assert cfg.ssl.mask_ratio == 0.25
    assert cfg.data.n_classes == 2


def test_config_validation_rejects_inconsistent_splits():
    cfg = Config.from_dict({"data": {"split": [0.8, 0.3, 0.1]}})

    with pytest.raises(ValueError, match="sum to 1.0"):
        cfg.validate()


def test_dorkllm_config_loads_gated_transformer():
    cfg = Config.load("configs/dorkllm.yaml")

    assert cfg.data.n_trials == 2400
    assert cfg.model.encoder_type == "gated"
    assert cfg.model.stochastic_depth == 0.08
    assert cfg.ssl.objective == "next_window"

from __future__ import annotations

import pytest

from neuro_llm_lab.telemetry.config import TelemetryExperimentConfig


def test_telemetry_config_loads_nested_sections() -> None:
    config = TelemetryExperimentConfig.load("configs/telemetry_smoke.yaml")

    assert config.seed == 7
    assert config.data.n_trials == 54
    assert config.model.hidden_dim == 16
    assert config.training.epochs == 2
    assert config.evaluation.corruption_levels == (0.0, 0.2)


def test_telemetry_config_rejects_unknown_keys(tmp_path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("seed: 1\ndata:\n  typo: true\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unknown TelemetryDataConfig"):
        TelemetryExperimentConfig.load(path)

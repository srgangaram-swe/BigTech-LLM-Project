from __future__ import annotations

from dataclasses import replace

from neuro_llm_lab.telemetry.config import TelemetryExperimentConfig
from neuro_llm_lab.telemetry.pipeline import run_telemetry_experiment


def test_telemetry_pipeline_writes_machine_readable_evidence(tmp_path) -> None:
    base = TelemetryExperimentConfig.load("configs/telemetry_smoke.yaml")
    config = replace(
        base,
        output_dir=str(tmp_path / "evidence"),
        evaluation=replace(
            base.evaluation,
            bootstrap_samples=10,
            latency_warmup=1,
            latency_repeats=2,
        ),
    )

    summary = run_telemetry_experiment(config)
    output = tmp_path / "evidence"

    assert summary["scope"].startswith("simulated")
    assert summary["dataset"]["split_subjects"]["test"]
    assert "skill_vs_baseline" in summary["metrics"]["forecast"]
    assert (output / "summary.json").stat().st_size > 0
    assert (output / "benchmark.csv").stat().st_size > 0
    assert "Simulation only" not in (output / "report.md").read_text(encoding="utf-8")
    assert "not evidence of clinical performance" in (output / "report.md").read_text(
        encoding="utf-8"
    )
    assert len(list((output / "figures").glob("*.png"))) == 11

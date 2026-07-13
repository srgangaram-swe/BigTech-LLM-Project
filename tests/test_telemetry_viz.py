"""Smoke and validation tests for headless telemetry figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pytest

from neuro_llm_lab.telemetry.metrics import reliability_bin_data, selective_risk_curve
from neuro_llm_lab.telemetry.viz import (
    plot_2d_embedding,
    plot_channel_importance,
    plot_command_confusions,
    plot_confidence_interval_forest,
    plot_corruption_robustness,
    plot_forecast_fan,
    plot_forecast_psd,
    plot_latency_distribution,
    plot_learning_curves,
    plot_reliability_diagram,
    plot_selective_risk,
)


def _assert_nonempty_png(path: Path) -> None:
    assert path.exists()
    assert path.suffix == ".png"
    assert path.stat().st_size > 1_000
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_agg_backend_is_active() -> None:
    assert matplotlib.get_backend().lower() == "agg"


def test_curve_and_forecast_figures_create_pngs(tmp_path: Path) -> None:
    outputs = [
        plot_learning_curves(
            {"train_loss": [1.0, 0.6, 0.4], "validation_loss": [1.1, 0.8, 0.7]},
            tmp_path / "learning.png",
        ),
        plot_forecast_fan(
            [0.0, 0.01, 0.02, 0.03],
            [0.0, 0.2, -0.1, 0.1],
            [0.0, 0.1, 0.0, 0.05],
            [0.1, 0.1, 0.15, 0.12],
            tmp_path / "fan.png",
        ),
    ]
    time = np.arange(64) / 128.0
    observed = np.sin(2.0 * np.pi * 10.0 * time)
    outputs.append(
        plot_forecast_psd(
            observed,
            observed + 0.02 * np.cos(2.0 * np.pi * 4.0 * time),
            128.0,
            tmp_path / "psd.png",
            max_frequency=40.0,
        )
    )

    for output in outputs:
        _assert_nonempty_png(output)


def test_calibration_and_selective_risk_figures_create_pngs(tmp_path: Path) -> None:
    labels = np.array([0, 1, 0, 1])
    probabilities = np.array([[0.9, 0.1], [0.2, 0.8], [0.4, 0.6], [0.3, 0.7]])
    outputs = [
        plot_reliability_diagram(
            reliability_bin_data(labels, probabilities, n_bins=4),
            tmp_path / "reliability.png",
        ),
        plot_selective_risk(
            selective_risk_curve(labels, probabilities),
            tmp_path / "selective_risk.png",
        ),
    ]

    for output in outputs:
        _assert_nonempty_png(output)


def test_interpretability_and_round_trip_figures_create_pngs(tmp_path: Path) -> None:
    outputs = [
        plot_command_confusions(
            [[8, 1], [2, 7]],
            [[7, 2], [1, 8]],
            ["rest", "move"],
            tmp_path / "confusions.png",
        ),
        plot_channel_importance(
            ["C3", "Cz", "C4"],
            [0.6, -0.2, 0.8],
            tmp_path / "importance.png",
            uncertainty=[0.1, 0.05, 0.1],
        ),
        plot_2d_embedding(
            [[-1.0, -0.8], [-0.7, -1.1], [1.0, 0.9], [0.8, 1.2]],
            [0, 0, 1, 1],
            ["rest", "move"],
            tmp_path / "embedding.png",
        ),
    ]

    for output in outputs:
        _assert_nonempty_png(output)


def test_engineering_and_headline_figures_create_pngs(tmp_path: Path) -> None:
    outputs = [
        plot_latency_distribution(
            [0.001, 0.0015, 0.002, 0.0024],
            tmp_path / "latency.png",
            budget_ms=3.0,
        ),
        plot_corruption_robustness(
            [0.0, 0.1, 0.2],
            [0.8, 0.7, 0.5],
            tmp_path / "robustness.png",
            uncertainty=[0.02, 0.03, 0.04],
            baseline_score=[0.4, 0.3, 0.1],
        ),
        plot_confidence_interval_forest(
            ["forecast skill", "round-trip accuracy"],
            [0.55, 0.82],
            [0.42, 0.74],
            [0.66, 0.89],
            tmp_path / "headline.png",
            reference=0.0,
        ),
    ]

    for output in outputs:
        _assert_nonempty_png(output)


@pytest.mark.parametrize(
    ("function", "args", "match"),
    [
        (plot_learning_curves, ({}, Path("unused.png")), "at least one curve"),
        (
            plot_forecast_fan,
            ([0.0, 1.0], [0.0], [0.0, 1.0], [0.1, 0.1], Path("unused.png")),
            "matching lengths",
        ),
        (
            plot_command_confusions,
            ([[1, 0]], [[1]], ["rest"], Path("unused.png")),
            "must be square",
        ),
    ],
)
def test_visualizations_fail_clearly_on_invalid_arrays(function, args, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        function(*args)

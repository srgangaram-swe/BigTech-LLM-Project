from __future__ import annotations

import json

import numpy as np

from neuro_llm_lab.evaluation.metrics import (
    aggregate_trial_predictions,
    classification_metrics,
    confusion,
    reconstruction_metrics,
    spectral_distance,
    trial_level_metrics,
)
from neuro_llm_lab.evaluation.probe import class_separability, linear_probe, reduce_embeddings
from neuro_llm_lab.reports.generator import ReportContext, generate_report


def test_classification_and_reconstruction_metrics():
    y_true = np.array([0, 1, 1, 2])
    y_pred = np.array([0, 1, 0, 2])
    proba = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.6, 0.3, 0.1],
            [0.1, 0.1, 0.8],
        ]
    )

    metrics = classification_metrics(y_true, y_pred, proba, n_classes=3, prefix="test_")
    rec = reconstruction_metrics(np.ones((2, 3)), np.zeros((2, 3)))

    assert metrics["test_accuracy"] == 0.75
    assert confusion(y_true, y_pred, 3).shape == (3, 3)
    assert rec["mse"] == 1.0


def test_trial_level_probability_pooling():
    proba = np.array(
        [
            [0.8, 0.2],
            [0.6, 0.4],
            [0.4, 0.6],
            [0.2, 0.8],
            [0.7, 0.3],
        ]
    )
    trial_ids = np.array([10, 10, 11, 11, 12])
    labels = np.array([0, 0, 1, 1, 0])

    pooled_ids, y_true, y_pred, pooled = aggregate_trial_predictions(proba, trial_ids, labels)
    metrics, metric_y_true, metric_y_pred = trial_level_metrics(
        proba, trial_ids, labels, n_classes=2, prefix="test_trial_"
    )

    np.testing.assert_array_equal(pooled_ids, np.array([10, 11, 12]))
    np.testing.assert_array_equal(y_true, np.array([0, 1, 0]))
    np.testing.assert_array_equal(y_pred, np.array([0, 1, 0]))
    np.testing.assert_allclose(pooled[0], np.array([0.7, 0.3]))
    np.testing.assert_array_equal(metric_y_true, y_true)
    np.testing.assert_array_equal(metric_y_pred, y_pred)
    assert metrics["test_trial_accuracy"] == 1.0


def test_representation_metrics_and_reduction():
    rng = np.random.default_rng(0)
    train_emb = np.vstack([rng.normal(0, 0.1, (8, 4)), rng.normal(2, 0.1, (8, 4))])
    train_y = np.array([0] * 8 + [1] * 8)
    test_emb = np.vstack([rng.normal(0, 0.1, (4, 4)), rng.normal(2, 0.1, (4, 4))])
    test_y = np.array([0] * 4 + [1] * 4)

    probe = linear_probe(train_emb, train_y, test_emb, test_y, max_iter=100, seed=0)
    emb2d = reduce_embeddings(test_emb, method="pca", seed=0)
    sep = class_separability(test_emb, test_y)

    assert probe["probe_accuracy"] == 1.0
    assert emb2d.shape == (8, 2)
    assert sep["fisher_ratio"] > 0


def test_spectral_distance_is_finite():
    fs = 128.0
    x = np.random.default_rng(0).normal(size=(2, 128))

    assert spectral_distance(x, x, fs) == 0.0


def test_report_generation_writes_markdown_html_and_summary(tmp_path):
    ctx = ReportContext(
        config={
            "seed": 0,
            "preprocess": {
                "bandpass": [1.0, 40.0],
                "bandpass_order": 4,
                "notch_hz": 60.0,
                "notch_q": 30.0,
                "normalize": "zscore",
                "window_size": 64,
                "window_stride": 32,
            },
        },
        hardware={"device": "cpu"},
        dataset={"name": "unit", "n_trials": 12},
        runtime_sec=1.2,
    )
    ctx.add_result("baseline", {"test_accuracy": 0.75, "test_f1_macro": 0.7}, params=None)
    ctx.representation = {"probe_accuracy": 0.7}

    written = generate_report(ctx, tmp_path, fmt="both")
    summary = json.loads((tmp_path / "summary.json").read_text())

    assert written["md"].exists()
    assert written["html"].exists()
    assert "baseline" in written["md"].read_text()
    assert summary["dataset"]["name"] == "unit"

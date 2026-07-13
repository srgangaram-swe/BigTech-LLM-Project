from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from neuro_llm_lab.telemetry import TelemetryDataset, simulate_telemetry


@pytest.fixture
def telemetry() -> TelemetryDataset:
    return simulate_telemetry(
        n_trials=36,
        n_channels=6,
        fs=100.0,
        context_seconds=0.4,
        future_seconds=0.5,
        n_subjects=6,
        seed=41,
    )


def test_simulated_telemetry_contract_and_determinism(telemetry: TelemetryDataset) -> None:
    repeated = simulate_telemetry(
        n_trials=36,
        n_channels=6,
        fs=100.0,
        context_seconds=0.4,
        future_seconds=0.5,
        n_subjects=6,
        seed=41,
    )

    assert telemetry.context.shape == (36, 6, 40)
    assert telemetry.future.shape == (36, 6, 50)
    assert telemetry.response_envelope is not None
    assert telemetry.response_envelope.shape == (36, 50)
    assert telemetry.context.dtype == telemetry.future.dtype == np.float32
    assert telemetry.command.dtype == np.int64
    assert telemetry.subject_id.dtype == telemetry.session_id.dtype == np.int64
    assert telemetry.splits.dtype.kind == "U"
    assert telemetry.n_trials == 36
    assert telemetry.n_channels == 6
    assert telemetry.n_context_samples == 40
    assert telemetry.n_future_samples == 50
    np.testing.assert_array_equal(telemetry.context, repeated.context)
    np.testing.assert_array_equal(telemetry.future, repeated.future)
    np.testing.assert_array_equal(telemetry.command, repeated.command)
    np.testing.assert_array_equal(telemetry.splits, repeated.splits)


def test_splits_hold_out_complete_subjects(telemetry: TelemetryDataset) -> None:
    split_subjects = {
        split: set(telemetry.subjects_for_split(split).tolist())
        for split in ("train", "val", "test")
    }

    assert all(split_subjects.values())
    assert split_subjects["train"].isdisjoint(split_subjects["val"])
    assert split_subjects["train"].isdisjoint(split_subjects["test"])
    assert split_subjects["val"].isdisjoint(split_subjects["test"])
    assert sum(len(subjects) for subjects in split_subjects.values()) == 6
    assert telemetry.split("test").n_trials == len(telemetry.split_indices("test"))


def test_dataset_validation_rejects_leakage_and_wrong_signal_dtype(
    telemetry: TelemetryDataset,
) -> None:
    leaking_splits = telemetry.splits.copy()
    subject_indices = np.flatnonzero(telemetry.subject_id == telemetry.subject_id[0])
    leaking_splits[subject_indices[0]] = "train"
    leaking_splits[subject_indices[1]] = "test"

    with pytest.raises(ValueError, match="multiple splits"):
        replace(telemetry, splits=leaking_splits)
    with pytest.raises(TypeError, match="float32"):
        replace(telemetry, context=telemetry.context.astype(np.float64))
    with pytest.raises(ValueError, match="split must be one of"):
        telemetry.split("holdout")


def test_active_commands_have_a_post_command_response(telemetry: TelemetryDataset) -> None:
    assert telemetry.response_envelope is not None
    rest_index = telemetry.command_names.index("rest")
    rest = telemetry.response_envelope[telemetry.command == rest_index]
    active = telemetry.response_envelope[telemetry.command != rest_index]

    np.testing.assert_array_equal(rest, np.zeros_like(rest))
    assert float(active.mean()) > 0.15
    # The onset is continuous: modulation is exactly zero at the boundary.
    np.testing.assert_array_equal(telemetry.response_envelope[:, 0], 0.0)

    # Active commands produce observable rhythm suppression, not just metadata.
    variance_ratio = telemetry.future.var(axis=(1, 2)) / (telemetry.context.var(axis=(1, 2)) + 1e-8)
    rest_ratio = variance_ratio[telemetry.command == rest_index].mean()
    active_ratio = variance_ratio[telemetry.command != rest_index].mean()
    assert active_ratio < rest_ratio - 0.08


def test_corruptions_are_deterministic_and_fully_captured() -> None:
    kwargs = {
        "n_trials": 16,
        "n_channels": 4,
        "fs": 100.0,
        "context_seconds": 0.25,
        "future_seconds": 0.25,
        "n_subjects": 4,
        "artifact_probability": 1.0,
        "packet_loss_probability": 1.0,
        "seed": 7,
    }
    first = simulate_telemetry(**kwargs)
    second = simulate_telemetry(**kwargs)

    assert first.clean_future is not None
    assert first.artifact_mask is not None and first.artifact_mask.any()
    assert first.packet_loss_mask is not None and first.packet_loss_mask.any()
    assert np.any(first.future != first.clean_future)
    np.testing.assert_array_equal(first.future, second.future)
    np.testing.assert_array_equal(first.artifact_mask, second.artifact_mask)
    np.testing.assert_array_equal(first.packet_loss_mask, second.packet_loss_mask)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_subjects": 2}, "at least 3"),
        ({"n_trials": 3, "n_subjects": 4}, "at least n_subjects"),
        ({"n_channels": 0}, "positive integer"),
        ({"fs": 50.0}, "greater than 60"),
        ({"context_seconds": 0.0}, "positive"),
        ({"split_fractions": (0.8, 0.2, 0.2)}, "summing to 1.0"),
        ({"artifact_probability": 1.1}, "between 0 and 1"),
        ({"command_names": ("rest", "rest")}, "unique"),
    ],
)
def test_simulator_rejects_invalid_inputs(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        simulate_telemetry(**kwargs)  # type: ignore[arg-type]

"""Checkpoint I/O, shape validation, portable paths and temporal availability."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fl_downlink import checkpoints as ck
from fl_downlink.reference_mlp import NumpyReferenceMLP


def _record(cutoff, name=None):
    return ck.CheckpointRecord(checkpoint_id=name or f"c{cutoff}", path=Path("x.npz"), sha256="0",
                               cutoff_tti=cutoff, model="mlp", seed=7, experiment="t", condition="updated")


def test_reads_both_key_layouts_in_numeric_order(tmp_path):
    arrays = [np.arange(i + 1, dtype=np.float32) for i in range(12)]
    np.savez_compressed(tmp_path / "a.npz", *arrays)  # arr_0 .. arr_11
    np.savez_compressed(tmp_path / "b.npz", **{f"parameter_{i}": a for i, a in enumerate(arrays)})
    for name in ("a.npz", "b.npz"):
        loaded = ck.read_checkpoint_arrays(tmp_path / name)
        assert [a.size for a in loaded] == list(range(1, 13))  # 10 and 11 after 9, not after 1


def test_rejects_gaps_mixed_keys_and_non_finite_values(tmp_path):
    np.savez(tmp_path / "gap.npz", arr_0=np.zeros(1), arr_2=np.zeros(1))
    np.savez(tmp_path / "mixed.npz", arr_0=np.zeros(1), parameter_1=np.zeros(1))
    np.savez(tmp_path / "nan.npz", arr_0=np.array([np.nan]))
    for name in ("gap.npz", "mixed.npz", "nan.npz"):
        with pytest.raises(ck.CheckpointError):
            ck.read_checkpoint_arrays(tmp_path / name)


def test_expected_shapes_follow_the_flower_configuration():
    assert ck.expected_parameter_shapes("ridge") == [(5,), (1,)]
    assert ck.expected_parameter_shapes("mlp") == [(64, 5), (64,), (32, 64), (32,), (1, 32), (1,)]
    shapes = ck.expected_parameter_shapes("mlp")
    assert sum(int(np.prod(s)) for s in shapes) == 2497


@pytest.mark.parametrize("recorded", [
    r"C:\Users\someone\fl-redes-moveis\results\flower_nonlinear\runs\x\global_model.npz",
    "/home/someone/fl-redes-moveis/results/flower_nonlinear/runs/x/global_model.npz",
])
def test_portable_results_path(recorded, tmp_path):
    assert ck.portable_results_path(recorded, tmp_path) == tmp_path / "results/flower_nonlinear/runs/x/global_model.npz"


def test_schedule_never_selects_a_checkpoint_before_its_cutoff():
    schedule = ck.CheckpointSchedule([_record(3650), _record(3500), _record(3800)])
    assert schedule.select(3500).cutoff_tti == 3500
    assert schedule.select(3649).cutoff_tti == 3500
    assert schedule.select(3650).cutoff_tti == 3650
    assert schedule.select(4247).cutoff_tti == 3800
    with pytest.raises(ck.AvailabilityError):
        schedule.select(3499)
    origins = np.arange(3500, 3900)
    index = schedule.assign(origins)
    cutoffs = np.array([r.cutoff_tti for r in schedule.records])[index]
    assert np.all(cutoffs <= origins)


def test_schedule_rejects_duplicate_cutoffs_and_mixed_models():
    with pytest.raises(ck.CheckpointError):
        ck.CheckpointSchedule([_record(3500, "a"), _record(3500, "b")])
    other = ck.CheckpointRecord("z", Path("z"), "0", 3650, "ridge", 7, "t", "updated")
    with pytest.raises(ck.CheckpointError):
        ck.CheckpointSchedule([_record(3500), other])


def test_build_predictor_ridge_matches_manual_linear_prediction():
    arrays = [np.array([0.1, 0.2, 0.3, 0.4, 0.5]), np.array([0.25])]
    model = ck.build_predictor("ridge", arrays, backend="numpy")
    X = np.array([[1, 2, 3, 4, 5], [0, 0, 0, 0, 0]], dtype=float)
    expected = (X / 20.0) @ arrays[0] + 0.25
    np.testing.assert_allclose(model.predict_mean(X), expected)


def test_build_predictor_rejects_wrong_shapes():
    with pytest.raises(ck.CheckpointError):
        ck.build_predictor("ridge", [np.zeros(4), np.zeros(1)], backend="numpy")


def test_numpy_reference_mlp_forward_pass():
    rng = np.random.default_rng(0)
    arrays = [rng.normal(size=(4, 5)), rng.normal(size=4), rng.normal(size=(1, 4)), rng.normal(size=1)]
    mlp = NumpyReferenceMLP(arrays, window_size=5, input_scale=20.0)
    X = rng.integers(0, 10, size=(7, 5)).astype(float)
    x = (X / 20.0).astype(np.float32)
    hidden = np.maximum(x @ arrays[0].astype(np.float32).T + arrays[1].astype(np.float32), 0)
    expected = (hidden @ arrays[2].astype(np.float32).T + arrays[3].astype(np.float32))[:, 0]
    np.testing.assert_allclose(mlp.predict_mean(X), expected, rtol=1e-6)
    assert mlp.n_parameters == 4 * 5 + 4 + 4 + 1
    with pytest.raises(ValueError):
        mlp.predict_mean(-X)


@pytest.mark.requires_torch
def test_numpy_reference_matches_torch_mlp_on_random_parameters():
    from pytorchexample.models.mlp import MLPConfig, MLPModel

    torch_model = MLPModel(MLPConfig(window_size=5, hidden_sizes=(64, 32), input_scale=20.0, seed=3))
    reference = NumpyReferenceMLP(torch_model.get_parameters(), window_size=5, input_scale=20.0)
    X = np.random.default_rng(1).integers(0, 15, size=(2000, 5)).astype(float)
    np.testing.assert_allclose(reference.predict_mean(X), torch_model.predict_mean(X), rtol=0, atol=2e-6)

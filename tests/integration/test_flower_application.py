"""Pre-Flower checks of the frozen application (pytest port of smoke_test_fl.py).

These need PyTorch (``pytorchexample.task`` imports the MLP module) and run
in the official WSL2 environment. ``smoke_test_fl.py`` itself is kept because
notebook 06 executes it.
"""

from __future__ import annotations

import numpy as np
import pytest

from fl_downlink import checkpoints as ck
from fl_downlink import config

pytestmark = [pytest.mark.integration, pytest.mark.requires_torch]

COMMON = {"model": "ridge", "window-size": 5, "input-scale": 20.0, "ridge-degree": 1, "ridge-l2": 0.001,
          "dataset-seed": 42, "model-seed": 42, "mlp-hidden-sizes": "64,32", "mlp-l2": 0.0}


def test_partition_mapping_and_local_dataset_shapes():
    from pytorchexample.task import STATION_IDS, load_station_data, station_from_partition

    assert STATION_IDS == config.STATION_IDS
    for index, station in enumerate(STATION_IDS):
        assert station_from_partition(index, 3) == station
        local = load_station_data(station, COMMON)
        assert local.train.X.shape == (10485, 5) and local.validation.X.shape == (2250, 5)
    with pytest.raises(ValueError):
        station_from_partition(0, 2)


def test_parameter_exchange_round_trip_for_both_models():
    from pytorchexample.task import check_exchange, create_model, load_station_data

    local = load_station_data("BS1", COMMON)
    for model_name, n_parameters in (("ridge", 6), ("mlp", 2497)):
        cfg = dict(COMMON, model=model_name)
        model = create_model(cfg)
        assert sum(p.size for p in model.get_parameters()) == n_parameters
        model.fit_local(local.train.X[:128], local.train.y[:128], epochs=1, seed=42)
        check_exchange(model, model.get_parameters())
        clone = create_model(cfg)
        clone.set_parameters(model.get_parameters())
        np.testing.assert_array_equal(model.predict_mean(local.validation.X[:50]),
                                      clone.predict_mean(local.validation.X[:50]))
        with pytest.raises(ValueError):
            check_exchange(model, [np.full_like(p, np.nan) for p in model.get_parameters()])


def test_loaded_checkpoint_reproduces_its_recorded_final_validation_mae():
    from pytorchexample.metrics import calculate_metrics
    from pytorchexample.task import create_model, load_station_data

    import json

    for model_name in config.FEDERATED_MODELS:
        record = ck.frozen_checkpoint(42, model_name)
        metadata = json.loads((record.path.parent / "execution.json").read_text())
        model = create_model(dict(COMMON, model=model_name))
        model.set_parameters(ck.read_checkpoint_arrays(record.path))
        cfg = dict(COMMON, model=model_name, **{"data-generator": "linear"})
        errors, n = 0.0, 0
        for station in config.STATION_IDS:
            local = load_station_data(station, cfg)
            scores = calculate_metrics(local.validation.y, model.predict_mean(local.validation.X),
                                       model.predict_counts(local.validation.X))
            errors += scores["mae-integer"] * len(local.validation.y)
            n += len(local.validation.y)
        assert errors / n == pytest.approx(metadata["final_mae"], abs=1e-12)


def test_numpy_reference_matches_pytorch_on_every_frozen_mlp_checkpoint():
    from pytorchexample.task import create_model

    X = np.random.default_rng(0).integers(0, 20, size=(5000, 5)).astype(float)
    for seed in config.DATASET_SEEDS:
        arrays = ck.read_checkpoint_arrays(ck.frozen_checkpoint(seed, "mlp").path)
        torch_model = create_model(dict(COMMON, model="mlp"))
        torch_model.set_parameters(arrays)
        reference = ck.build_predictor("mlp", arrays, backend="numpy")
        np.testing.assert_allclose(reference.predict_mean(X), torch_model.predict_mean(X), rtol=0, atol=5e-6)

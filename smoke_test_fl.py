
"""Pre-Flower sanity checks (legacy script; needs PyTorch).

Run from the project root:
    python smoke_test_fl.py

Notebook 06 executes this file and expects the line "All smoke tests passed";
keep that message unchanged. The maintained pytest version of these checks is
tests/integration/test_flower_application.py.
"""

import numpy as np

from pytorchexample.metrics import (
    calculate_metrics,
)

from pytorchexample.task import (
    STATION_IDS,
    check_exchange,
    create_model,
    load_station_data,
    station_from_partition,
)


COMMON = {
    "model": "ridge",
    "window-size": 5,
    "input-scale": 20.0,

    "ridge-degree": 1,
    "ridge-l2": 0.001,

    "dataset-seed": 42,
    "model-seed": 42,

    "mlp-hidden-sizes": "64,32",
    "mlp-l2": 0.0,
}


if __name__ == "__main__":

    # Validate the three local datasets
    for idx, expected_station in enumerate(
        STATION_IDS
    ):

        station_id = station_from_partition(
            idx, 3
        )

        assert station_id == expected_station

        local = load_station_data(
            station_id, COMMON
        )

        assert local.train.X.shape == (
            10485, 5
        )

        assert local.validation.X.shape == (
            2250, 5
        )

        # Test Ridge creation and parameter exchange
        ridge = create_model(COMMON)

        initial = ridge.get_parameters()

        check_exchange(
            ridge, initial
        )

        ridge.fit_local(
            local.train.X[:128],
            local.train.y[:128],
            epochs=1,
            seed=42,
        )

        restored = create_model(COMMON)

        restored.set_parameters(
            ridge.get_parameters()
        )

        np.testing.assert_array_equal(
            ridge.predict_counts(
                local.validation.X[:20]
            ),
            restored.predict_counts(
                local.validation.X[:20]
            ),
        )

        # Validate evaluation metrics
        scores = calculate_metrics(
            local.validation.y,
            ridge.predict_mean(
                local.validation.X
            ),
            ridge.predict_counts(
                local.validation.X
            ),
        )

        assert all(
            np.isfinite(value)
            for value in scores.values()
        )

        print(
            f"{station_id}: "
            f"n_train={len(local.train.y)}, "
            f"n_val={len(local.validation.y)}, "
            "Ridge parameter exchange OK"
        )

    # Validate MLP parameter exchange
    config_mlp = dict(
        COMMON,
        model="mlp",
    )

    mlp = create_model(
        config_mlp
    )

    assert mlp.n_parameters == 2497

    mlp_clone = create_model(
        config_mlp
    )

    mlp_clone.set_parameters(
        mlp.get_parameters()
    )

    samples = local.train.X[:20]

    np.testing.assert_array_equal(
        mlp.predict_mean(samples),
        mlp_clone.predict_mean(samples),
    )

    print(
        "MLP parameter exchange OK "
        "(2,497 scalars)"
    )

    print(
        "All smoke tests passed. "
        "Test partition was not used."
    )

"""Model and station-local dataset factories for Flower's Message API.

A SuperNode recreates ONLY its assigned BS's synthetic time series.
Reproducibility follows the original dataset generator.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from pytorchexample.data.dataset import (
    DEFAULT_STATIONS,
    BaseStationDataset,
    build_federated_datasets,
)

from pytorchexample.models.mlp import (
    MLPConfig,
    MLPModel,
)

from pytorchexample.models.polynomial import (
    PolynomialRidgeConfig,
    PolynomialRidgeModel,
)


from pytorchexample.data.dataset import (
    DEFAULT_STATIONS,
    BaseStationDataset,
    StationConfig,
    build_federated_datasets,
)

STATION_IDS = ("BS1", "BS2", "BS3")


# Controlled traffic heterogeneity scenarios

SCENARIO_MEANS = {
    "homogeneous": (4.0, 4.0, 4.0),
    "moderate": (3.0, 4.0, 5.0),
    "high": (1.0, 4.0, 7.0),
}


def station_configs_for_scenario(
    scenario: str,
) -> dict[str, StationConfig]:
    """Return station configurations for a selected scenario."""

    scenario = str(scenario).strip().lower()

    # Preserve the original experimental configuration
    if scenario == "baseline":
        return dict(DEFAULT_STATIONS)

    if scenario not in SCENARIO_MEANS:
        raise ValueError(
            f"Unknown traffic scenario: {scenario!r}. "
            "Choose baseline, homogeneous, moderate, or high."
        )

    alpha = 0.30
    beta = 0.50

    configs = {}

    for station_id, target_mean in zip(
        STATION_IDS,
        SCENARIO_MEANS[scenario],
    ):
        omega = target_mean * (1.0 - alpha - beta)

        configs[station_id] = StationConfig(
            omega=omega,
            alpha=alpha,
            beta=beta,
            n_users=3,
            n_ttis=5000,
            min_user_load=0.8,
            max_user_load=1.2,
        )

    return configs

def station_from_partition(
    partition_id: int,
    num_partitions: int,
) -> str:
    """Require exactly three virtual SuperNodes."""

    if num_partitions != len(STATION_IDS):
        raise ValueError(
            f"Expected {len(STATION_IDS)} SuperNodes, "
            f"received {num_partitions}. "
            "Run with --federation-config "
            "'num-supernodes=3'."
        )

    if partition_id not in range(num_partitions):
        raise ValueError(
            f"Invalid partition-id: {partition_id}"
        )

    return STATION_IDS[partition_id]



def load_station_data(
    station_id: str,
    run_config: Mapping,
) -> BaseStationDataset:
    """Load only the assigned station for the selected scenario."""

    if station_id not in STATION_IDS:
        raise ValueError(
            f"Unknown station: {station_id}"
        )

    scenario = str(
        run_config.get("scenario", "baseline")
    )

    station_configs = station_configs_for_scenario(
        scenario
    )

    # EXPERIMENTO 10: generator selection, without changing the original linear path.
    generator = str(run_config.get("data-generator", "linear")).strip().lower()
    if generator not in ("linear", "nonlinear"):
        raise ValueError(f"Unsupported data-generator: {generator}")
    if generator == "nonlinear":
        from pytorchexample.data.nonlinear_experiment import build_nonlinear_federated_datasets
        return build_nonlinear_federated_datasets(
            stations={station_id: DEFAULT_STATIONS[station_id]},
            window_size=int(run_config["window-size"]),
            train_fraction=0.70, validation_fraction=0.15,
            burn_in=200, seed=int(run_config["dataset-seed"]),
            gamma=float(run_config.get("nonlinear-gamma", 0.90)),
        )[station_id]
    # Existing linear path remains unchanged.
    return build_federated_datasets(
        stations={
            station_id: station_configs[station_id]
        },
        window_size=int(
            run_config["window-size"]
        ),
        train_fraction=0.70,
        validation_fraction=0.15,
        burn_in=200,
        seed=int(
            run_config["dataset-seed"]
        ),
    )[station_id]


def create_model(run_config: Mapping):
    """Create the Ridge or MLP model."""

    name = str(
        run_config["model"]
    ).strip().lower()

    window_size = int(
        run_config["window-size"]
    )

    input_scale = float(
        run_config["input-scale"]
    )

    if name == "ridge":

        return PolynomialRidgeModel(
            PolynomialRidgeConfig(
                window_size=window_size,
                degree=int(
                    run_config["ridge-degree"]
                ),
                l2=float(
                    run_config["ridge-l2"]
                ),
                input_scale=input_scale,
            )
        )

    if name == "mlp":

        hidden_sizes = tuple(
            int(value.strip())
            for value in str(
                run_config["mlp-hidden-sizes"]
            ).split(",")
        )

        return MLPModel(
            MLPConfig(
                window_size=window_size,
                hidden_sizes=hidden_sizes,
                input_scale=input_scale,
                l2=float(
                    run_config["mlp-l2"]
                ),
                seed=int(
                    run_config["model-seed"]
                ),
            )
        )

    raise ValueError(
        f"Unknown model {name!r}; "
        "choose 'ridge' or 'mlp'."
    )


def check_exchange(
    model,
    parameters: list[np.ndarray],
) -> None:
    """Validate incoming model parameter arrays."""

    own = model.get_parameters()

    if len(own) != len(parameters):
        raise ValueError(
            "Received incorrect number "
            "of parameter arrays."
        )

    for expected, incoming in zip(
        own, parameters
    ):

        if (
            expected.shape != incoming.shape
            or not np.all(np.isfinite(incoming))
        ):
            raise ValueError(
                "Received incompatible "
                "model parameters."
            )
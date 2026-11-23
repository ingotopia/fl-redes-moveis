
"""Flower ServerApp: sample-weighted FedAvg with three BSs."""

from __future__ import annotations

import csv

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from flwr.app import (
    ArrayRecord,
    ConfigRecord,
    Context,
)

from flwr.serverapp import (
    Grid,
    ServerApp,
)

from flwr.serverapp.strategy import FedAvg

from pytorchexample.task import create_model


app = ServerApp()


@app.main()
def main(
    grid: Grid,
    context: Context,
) -> None:
    """Run federated training and save global results."""

    settings = context.run_config

    model = create_model(settings)

    model_name = str(
        settings["model"]
    ).lower()

    print(
        f"[SERVER] model={model_name}, "
        f"rounds={settings['num-server-rounds']}, "
        "clients=3, evaluation=validation only",
        flush=True,
    )

    # Sample-count-weighted FedAvg
    strategy = FedAvg(
        fraction_train=1.0,
        fraction_evaluate=1.0,
        min_train_nodes=3,
        min_evaluate_nodes=3,
        min_available_nodes=3,
        weighted_by_key="num-examples",
    )

    # Start federated training
    result = strategy.start(
        grid=grid,
        initial_arrays=ArrayRecord(
            numpy_ndarrays=model.get_parameters()
        ),
        num_rounds=int(
            settings["num-server-rounds"]
        ),
        train_config=ConfigRecord({
            "local-epochs": int(
                settings["local-epochs"]
            ),
            "learning-rate": float(
                settings["learning-rate"]
            ),
        }),
    )

    # Retrieve global model
    if result.arrays is None:
        raise RuntimeError(
            "Flower did not return final model parameters."
        )

    parameters = (
        result.arrays
        .to_numpy_ndarrays()
    )

    model.set_parameters(parameters)

    # Output directory
    output_dir = (
        Path.cwd()
        / "results"
        / f"flower_{model_name}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save final global weights
    np.savez_compressed(
        output_dir / "global_model.npz",
        **{
            f"parameter_{index}": values
            for index, values in enumerate(parameters)
        },
    )

    # Extract aggregated validation metrics
    rows = []

    for round_number, metrics in sorted(
        result.evaluate_metrics_clientapp.items()
    ):

        if metrics is None:
            continue

        values = dict(metrics)

        mse_int = float(
            values.get(
                "mse-integer",
                float("nan"),
            )
        )

        mse_cont = float(
            values.get(
                "mse-continuous",
                float("nan"),
            )
        )

        rows.append({
            "round": int(round_number),

            "global_mae_integer": values.get(
                "mae-integer"
            ),

            "global_rmse_integer": float(
                np.sqrt(mse_int)
            ),

            "global_mae_continuous": values.get(
                "mae-continuous"
            ),

            "global_rmse_continuous": float(
                np.sqrt(mse_cont)
            ),

            "global_bias_continuous": values.get(
                "bias-continuous"
            ),

            "timestamp_utc": datetime.now(
                timezone.utc
            ).isoformat(),
        })

    # Save validation metrics by round
    if rows:

        csv_path = (
            output_dir
            / "validation_by_round.csv"
        )

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as handle:

            writer = csv.DictWriter(
                handle,
                fieldnames=list(rows[0]),
            )

            writer.writeheader()
            writer.writerows(rows)

        print(
            "[SERVER] Validation summary:",
            rows[-1],
            flush=True,
        )

        print(
            f"[SERVER] CSV: {csv_path.resolve()}",
            flush=True,
        )

    else:
        print(
            "[SERVER] No aggregated validation "
            "metrics found.",
            flush=True,
        )

    print(
        "[SERVER] Final model:",
        (
            output_dir / "global_model.npz"
        ).resolve(),
        flush=True,
    )
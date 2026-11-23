
"""Flower ClientApp: one virtual SuperNode per base station.

Only model parameters and numeric metrics leave client handlers.
The test partition is not referenced.
"""

from __future__ import annotations

from time import perf_counter

from flwr.app import (
    ArrayRecord,
    Context,
    Message,
    MetricRecord,
    RecordDict,
)

from flwr.clientapp import ClientApp

from pytorchexample.metrics import calculate_metrics

from pytorchexample.task import (
    check_exchange,
    create_model,
    load_station_data,
    station_from_partition,
)


app = ClientApp()


def _local_setup(context: Context):
    """Load the dataset assigned to this client."""

    node_config = context.node_config

    station_id = station_from_partition(
        int(node_config["partition-id"]),
        int(node_config["num-partitions"]),
    )

    dataset = load_station_data(
        station_id,
        context.run_config,
    )

    return station_id, dataset


@app.train()
def train(
    msg: Message,
    context: Context,
) -> Message:
    """Train on local samples and return updated parameters."""

    station_id, dataset = _local_setup(context)

    model = create_model(
        context.run_config
    )

    # Receive global model parameters
    received = (
        msg.content["arrays"]
        .to_numpy_ndarrays()
    )

    check_exchange(model, received)
    model.set_parameters(received)

    # Read federated training configuration
    config = msg.content["config"]

    local_epochs = int(
        config["local-epochs"]
    )

    learning_rate = float(
        config["learning-rate"]
    )

    server_round = int(
        config.get("server-round", 0)
    )

    seed = (
        int(context.run_config["train-seed"])
        + 100 * server_round
        + int(
            context.node_config["partition-id"]
        )
    )

    # Execute local training
    started = perf_counter()

    fit = model.fit_local(
        dataset.train.X,
        dataset.train.y,
        epochs=local_epochs,
        batch_size=int(
            context.run_config["batch-size"]
        ),
        learning_rate=learning_rate,
        seed=seed,
        gradient_clip=float(
            context.run_config["gradient-clip"]
        ),
    )

    duration = perf_counter() - started

    print(
        f"[TRAIN] {station_id}: "
        f"n={fit['n_samples']} "
        f"epochs={local_epochs} "
        f"mse={fit['mse']:.5f} "
        f"duration={duration:.2f}s",
        flush=True,
    )

    # Local training metrics
    metrics = MetricRecord({
        "num-examples": int(
            fit["n_samples"]
        ),
        "train-mse": float(
            fit["mse"]
        ),
        "train-objective": float(
            fit["objective"]
        ),
        "train-seconds": float(duration),
    })

    # Return updated parameters and metrics
    return Message(
        content=RecordDict({
            "arrays": ArrayRecord(
                numpy_ndarrays=model.get_parameters()
            ),
            "metrics": metrics,
        }),
        reply_to=msg,
    )


@app.evaluate()
def evaluate(
    msg: Message,
    context: Context,
) -> Message:
    """Evaluate the global model on local validation data."""

    station_id, dataset = _local_setup(context)

    model = create_model(
        context.run_config
    )

    received = (
        msg.content["arrays"]
        .to_numpy_ndarrays()
    )

    check_exchange(model, received)
    model.set_parameters(received)

    # Continuous and integer predictions
    y_pred_mean = model.predict_mean(
        dataset.validation.X
    )

    y_pred_int = model.predict_counts(
        dataset.validation.X
    )

    # Validation metrics
    scores = calculate_metrics(
        dataset.validation.y,
        y_pred_mean,
        y_pred_int,
    )

    print(
        f"[VALIDATION] {station_id}: "
        f"n={len(dataset.validation.y)} "
        f"mae={scores['mae-integer']:.5f} "
        f"bias={scores['bias-continuous']:.5f}",
        flush=True,
    )

    metrics = MetricRecord({
        "num-examples": len(
            dataset.validation.y
        ),
        **scores,
    })

    return Message(
        content=RecordDict({
            "metrics": metrics,
        }),
        reply_to=msg,
    )
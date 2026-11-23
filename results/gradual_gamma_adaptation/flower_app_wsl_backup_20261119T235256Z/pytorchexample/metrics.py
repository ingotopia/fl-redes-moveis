
"""Count-forecast validation metrics.

Test data is never read here.
"""

from __future__ import annotations

import numpy as np


def calculate_metrics(
    y_true: np.ndarray,
    continuous_prediction: np.ndarray,
    integer_prediction: np.ndarray,
) -> dict[str, float]:
    """Calculate continuous and integer forecast metrics."""

    truth = np.asarray(
        y_true, dtype=np.float64
    )

    cont = np.asarray(
        continuous_prediction,
        dtype=np.float64,
    )

    ints = np.asarray(
        integer_prediction,
        dtype=np.float64,
    )

    if (
        truth.ndim != 1
        or len(truth) == 0
        or cont.shape != truth.shape
        or ints.shape != truth.shape
    ):
        raise ValueError(
            "Expected nonempty 1D arrays "
            "with matching lengths."
        )

    if not all(
        np.all(np.isfinite(array))
        for array in (truth, cont, ints)
    ):
        raise ValueError(
            "Metric inputs must be finite."
        )

    if (
        np.any(truth < 0)
        or np.any(ints < 0)
        or np.any(ints != np.rint(ints))
    ):
        raise ValueError(
            "Count targets and integer predictions "
            "must be non-negative integers."
        )

    error_int = ints - truth
    error_cont = cont - truth

    return {
        "mae-integer": float(
            np.mean(np.abs(error_int))
        ),
        "mse-integer": float(
            np.mean(error_int ** 2)
        ),
        "mae-continuous": float(
            np.mean(np.abs(error_cont))
        ),
        "mse-continuous": float(
            np.mean(error_cont ** 2)
        ),
        "bias-continuous": float(
            np.mean(error_cont)
        ),
    }
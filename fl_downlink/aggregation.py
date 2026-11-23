"""Reference implementation of sample-weighted FedAvg (McMahan et al., 2017).

Flower performs the aggregation in the historical runs. This independent
implementation exists so that the weighting rule can be tested and reused by
analyses that recombine stored client parameters:

.. math:: \\theta^{(r)} = \\sum_{k \\in S_r} \\frac{n_k}{\\sum_{j \\in S_r} n_j}\\, \\theta_k^{(r)}.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def fedavg(client_parameters: Sequence[Sequence[np.ndarray]], num_examples: Sequence[int]) -> list[np.ndarray]:
    """Average parameter lists with weights proportional to local sample counts.

    The arithmetic is done in float64 and cast back to each array's original
    dtype, which mirrors averaging float32 MLP tensors.
    """

    if len(client_parameters) == 0 or len(client_parameters) != len(num_examples):
        raise ValueError("Need one sample count per client and at least one client.")
    weights = np.asarray(num_examples, dtype=np.float64)
    if np.any(weights <= 0) or not np.all(np.isfinite(weights)):
        raise ValueError("Sample counts must be finite and positive.")
    reference = [np.asarray(array) for array in client_parameters[0]]
    for parameters in client_parameters[1:]:
        if len(parameters) != len(reference) or any(
            np.asarray(a).shape != b.shape for a, b in zip(parameters, reference)
        ):
            raise ValueError("All clients must share the same parameter structure.")
    total = weights.sum()
    averaged = []
    for index, template in enumerate(reference):
        stacked = np.stack([np.asarray(parameters[index], dtype=np.float64) for parameters in client_parameters])
        mean = np.tensordot(weights / total, stacked, axes=(0, 0))
        averaged.append(mean.astype(template.dtype, copy=False))
    return averaged

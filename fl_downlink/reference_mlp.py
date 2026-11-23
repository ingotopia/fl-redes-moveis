"""NumPy reference forward pass for the frozen Flower MLP checkpoints.

``pytorchexample.models.mlp.MLPModel`` is the authoritative implementation
and requires PyTorch. This class reproduces only its *inference* path so that
checkpoints can be verified and used where PyTorch is unavailable (for
example, a future optimisation environment):

* inputs are validated exactly as ``MLPModel._prepare_X`` does;
* features are divided by ``input_scale`` in float64 and cast to float32;
* each hidden layer computes ``ReLU(x @ W.T + b)`` in float32;
* the output layer is linear and the result is returned as float64.

Matrix products may accumulate in a different order from PyTorch, so values
can differ by a few float32 ulps; integer counts can then differ only when a
prediction lies within that distance of a ``.5`` rounding boundary. The
consistency tests quantify this against the stored historical predictions.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


class NumpyReferenceMLP:
    """Inference-only MLP with the ``predict_mean``/``predict_counts`` interface."""

    def __init__(self, arrays: Sequence[np.ndarray], *, window_size: int, input_scale: float):
        if len(arrays) < 2 or len(arrays) % 2:
            raise ValueError("Expected alternating weight and bias arrays.")
        if not np.isfinite(input_scale) or input_scale <= 0:
            raise ValueError("input_scale must be finite and positive.")
        self.window_size = int(window_size)
        self.input_scale = float(input_scale)
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        expected_inputs = self.window_size
        for weight, bias in zip(arrays[0::2], arrays[1::2]):
            weight = np.asarray(weight, dtype=np.float32)
            bias = np.asarray(bias, dtype=np.float32)
            if weight.ndim != 2 or bias.shape != (weight.shape[0],) or weight.shape[1] != expected_inputs:
                raise ValueError("Incompatible MLP layer shapes.")
            if not (np.all(np.isfinite(weight)) and np.all(np.isfinite(bias))):
                raise ValueError("MLP parameters must be finite.")
            self.weights.append(np.ascontiguousarray(weight))
            self.biases.append(np.ascontiguousarray(bias))
            expected_inputs = weight.shape[0]
        if expected_inputs != 1:
            raise ValueError("The final layer must have a single output.")

    @property
    def n_parameters(self) -> int:
        return int(sum(w.size + b.size for w, b in zip(self.weights, self.biases)))

    def _prepare(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.window_size:
            raise ValueError(f"X must have shape (n_samples, {self.window_size}).")
        if not np.all(np.isfinite(X)) or np.any(X < 0):
            raise ValueError("Packet-arrival inputs must be finite and non-negative.")
        return (X / self.input_scale).astype(np.float32)

    def predict_mean(self, X: np.ndarray) -> np.ndarray:
        hidden = self._prepare(X)
        last = len(self.weights) - 1
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            hidden = hidden @ weight.T + bias
            if index < last:
                np.maximum(hidden, np.float32(0.0), out=hidden)
        return hidden[:, 0].astype(np.float64)

    def predict_counts(self, X: np.ndarray) -> np.ndarray:
        return np.maximum(0, np.rint(self.predict_mean(X))).astype(np.int64)

"""MLP regression for one-step-ahead downlink packet-arrival forecasting.

Inputs are the last ``window_size`` observed packet counts for one user.
The network is shared across base stations; data and gradient computation
remain local. Parameter exchange is designed for a later Flower FedAvg client.

This module does not implement Flower communication or aggregation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class MLPConfig:
    """Architecture and preprocessing shared by federated participants."""

    window_size: int = 5
    hidden_sizes: tuple[int, ...] = (32, 16)
    input_scale: float = 20.0
    l2: float = 0.0
    seed: int = 42
    max_parameters: int = 100_000


class MLPModel:
    """Feedforward neural regressor with local training and parameter exchange.

    Loss = mean((target - prediction)**2)/2 + l2 * sum(weight**2)/2.
    Bias vectors are excluded from the L2 penalty. No rounding during training.
    """

    def __init__(self, config: MLPConfig):
        if not isinstance(config.window_size, int) or config.window_size < 1:
            raise ValueError("window_size must be a positive integer.")
        if (
            not isinstance(config.hidden_sizes, tuple)
            or not config.hidden_sizes
            or any(not isinstance(h, int) or h < 1 for h in config.hidden_sizes)
        ):
            raise ValueError("hidden_sizes must be a nonempty tuple of positive integers.")
        if not np.isfinite(config.input_scale) or config.input_scale <= 0:
            raise ValueError("input_scale must be finite and positive.")
        if not np.isfinite(config.l2) or config.l2 < 0:
            raise ValueError("l2 must be finite and non-negative.")
        if not isinstance(config.seed, int) or config.seed < 0:
            raise ValueError("seed must be a non-negative integer.")
        if not isinstance(config.max_parameters, int) or config.max_parameters < 1:
            raise ValueError("max_parameters must be a positive integer.")

        layer_sizes = (config.window_size, *config.hidden_sizes, 1)
        parameter_count = sum(
            (n_in + 1) * n_out
            for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:])
        )

        if parameter_count > config.max_parameters:
            raise ValueError(
                f"MLP would have {parameter_count} parameters "
                f"(limit={config.max_parameters})."
            )

        self.config = config
        self.device = torch.device("cpu")  # Explicitly CPU for initial reproducible tests.

        # Build and initialize all layers inside the RNG context so that
        # model creation does not change the caller's PyTorch RNG state.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            layers: list[nn.Module] = []
            for n_in, n_out in zip(layer_sizes[:-2], layer_sizes[1:-1]):
                layers.extend((nn.Linear(n_in, n_out), nn.ReLU()))
            layers.append(nn.Linear(layer_sizes[-2], layer_sizes[-1]))
            self.network = nn.Sequential(*layers)

        self.network.to(self.device)

    @property
    def n_parameters(self) -> int:
        """Total number of trainable scalars, including biases."""
        return sum(param.numel() for param in self.network.parameters())

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Stable order required for weighted parameter averaging."""
        return tuple(self.network.state_dict().keys())

    def _prepare_X(self, X: np.ndarray) -> torch.Tensor:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.config.window_size:
            raise ValueError(
                f"X must have shape (n_samples, {self.config.window_size})."
            )
        if not np.all(np.isfinite(X)) or np.any(X < 0):
            raise ValueError("Packet-arrival inputs must be finite and non-negative.")
        scaled = X / self.config.input_scale
        if not np.all(np.isfinite(scaled)):
            raise ValueError("Scaled features must be finite.")
        values = scaled.astype(np.float32)
        if not np.all(np.isfinite(values)):
            raise ValueError("Features exceed float32 numerical range.")
        return torch.from_numpy(np.ascontiguousarray(values)).to(self.device)

    @staticmethod
    def _prepare_y(y: np.ndarray, n_samples: int) -> torch.Tensor:
        y = np.asarray(y, dtype=np.float64)
        if y.ndim != 1 or len(y) != n_samples or len(y) == 0:
            raise ValueError("y must have one target per sample and be nonempty.")
        if not np.all(np.isfinite(y)) or np.any(y < 0):
            raise ValueError("Targets must be finite and non-negative.")
        if not np.all(y == np.rint(y)):
            raise ValueError("Packet-arrival targets must be integer counts.")
        y32 = y.astype(np.float32)
        if not np.all(np.isfinite(y32)):
            raise ValueError("Targets exceed float32 numerical range.")
        return torch.from_numpy(np.ascontiguousarray(y32))

    def get_parameters(self) -> list[np.ndarray]:
        """Return independent float32 arrays, one per PyTorch parameter tensor."""
        return [
            tensor.detach().cpu().numpy().copy()
            for tensor in self.network.state_dict().values()
        ]

    def set_parameters(self, parameters: list[np.ndarray]) -> None:
        """Load shared network weights; reject mismatched shapes and NaN/Inf."""
        current = self.network.state_dict()
        if len(parameters) != len(current):
            raise ValueError(
                f"Expected {len(current)} parameter arrays, got {len(parameters)}."
            )

        incoming = {}
        for (name, reference), values in zip(current.items(), parameters):
            array = np.asarray(values)
            if array.shape != tuple(reference.shape):
                raise ValueError(f"Incompatible parameter shape for {name}.")
            if not np.issubdtype(array.dtype, np.number) or not np.all(np.isfinite(array)):
                raise ValueError(f"Parameters for {name} must be finite numbers.")
            converted = array.astype(np.float32)
            if not np.all(np.isfinite(converted)):
                raise ValueError(f"Parameters for {name} exceed float32 range.")
            incoming[name] = torch.from_numpy(
                np.ascontiguousarray(converted)
            ).to(self.device)
        self.network.load_state_dict(incoming, strict=True)

    def predict_mean(self, X: np.ndarray, *, batch_size: int = 8192) -> np.ndarray:
        """Return continuous predictions; they can be negative before clipping."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        features = self._prepare_X(X)
        if len(features) == 0:
            return np.empty(0, dtype=np.float64)
        self.network.eval()
        predictions = []
        with torch.no_grad():
            for start in range(0, len(features), batch_size):
                pred = self.network(features[start:start + batch_size]).squeeze(-1)
                predictions.append(pred.cpu().numpy())
        return np.concatenate(predictions).astype(np.float64)

    def predict_counts(self, X: np.ndarray) -> np.ndarray:
        """Round to non-negative integer packet counts at inference only."""
        return np.maximum(0, np.rint(self.predict_mean(X))).astype(np.int64)

    def _l2_penalty(self) -> torch.Tensor:
        """Penalize linear weights, but not bias vectors."""
        return sum(
            layer.weight.square().sum()
            for layer in self.network
            if isinstance(layer, nn.Linear)
        )

    def fit_local(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        epochs: int = 20,
        batch_size: int = 128,
        learning_rate: float = 0.001,
        seed: int = 42,
        gradient_clip: float = 10.0,
    ) -> dict[str, float | int]:
        """Update the CURRENT network locally using mini-batch Adam.

        Parameters are not reinitialized between calls. A fresh Adam optimizer
        is created per call; its momentum state is not exchanged with Flower.
        """
        if (
            not isinstance(epochs, int) or epochs < 1
            or not isinstance(batch_size, int) or batch_size < 1
            or not isinstance(seed, int) or seed < 0
        ):
            raise ValueError("epochs, batch_size and seed must be valid integers.")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")
        if not np.isfinite(gradient_clip) or gradient_clip <= 0:
            raise ValueError("gradient_clip must be finite and positive.")

        features = self._prepare_X(X)
        targets = self._prepare_y(y, len(features)).to(self.device)
        n_samples = len(targets)
        rng = np.random.default_rng(seed)
        optimizer = torch.optim.Adam(self.network.parameters(), lr=learning_rate)
        self.network.train()

        for _ in range(epochs):
            shuffled = rng.permutation(n_samples)
            for start in range(0, n_samples, batch_size):
                indices = torch.as_tensor(
                    shuffled[start:start + batch_size], dtype=torch.long
                )
                batch_x = features[indices]
                batch_y = targets[indices]
                optimizer.zero_grad(set_to_none=True)
                prediction = self.network(batch_x).squeeze(-1)
                loss = 0.5 * (prediction - batch_y).square().mean()
                if self.config.l2:
                    loss = loss + 0.5 * self.config.l2 * self._l2_penalty()
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Local MLP loss became non-finite.")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.network.parameters(), max_norm=gradient_clip,
                    error_if_nonfinite=True,
                )
                optimizer.step()

        self.network.eval()
        with torch.no_grad():
            residual = self.network(features).squeeze(-1) - targets
            mse = float(residual.square().mean().item())
            penalty = float(self._l2_penalty().item()) if self.config.l2 else 0.0
            objective = mse / 2 + self.config.l2 * penalty / 2

        return {
            "n_samples": n_samples,
            "epochs": epochs,
            "mse": mse,
            "objective": float(objective),
        }
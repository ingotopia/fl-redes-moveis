"""Polynomial Ridge regression for downlink packet-arrival forecasting.

The shared feature map and fixed input scaling are identical across base stations.
Local gradient updates can start from global parameters and be aggregated by FedAvg.
"""

from dataclasses import dataclass
from math import comb

import numpy as np
from sklearn.preprocessing import PolynomialFeatures


@dataclass(frozen=True)
class PolynomialRidgeConfig:
    """Shared model configuration for all federated participants."""

    window_size: int = 5
    degree: int = 2
    l2: float = 0.01
    input_scale: float = 20.0
    max_features: int = 5000


class PolynomialRidgeModel:
    """Polynomial count forecaster trained with local mini-batch gradients.

    Objective: mean((y - prediction)**2)/2 + l2 * ||coefficients||**2/2.
    The intercept is excluded from the L2 penalty.
    """

    def __init__(self, config: PolynomialRidgeConfig):
        if config.window_size < 1 or config.degree < 1:
            raise ValueError("window_size and degree must be positive.")
        if not np.isfinite(config.l2) or config.l2 < 0:
            raise ValueError("l2 must be finite and non-negative.")
        if not np.isfinite(config.input_scale) or config.input_scale <= 0:
            raise ValueError("input_scale must be finite and positive.")
        if config.max_features < 1:
            raise ValueError("max_features must be positive.")

        feature_count = comb(config.window_size + config.degree, config.degree) - 1
        if feature_count > config.max_features:
            raise ValueError(
                f"Polynomial expansion would create {feature_count} features "
                f"(limit={config.max_features}). Reduce degree/window_size "
                "or explicitly increase max_features."
            )

        self.config = config
        self._polynomial = PolynomialFeatures(
            degree=config.degree, include_bias=False
        )
        # Feature construction depends only on dimension and degree, not on data.
        self._polynomial.fit(np.zeros((1, config.window_size), dtype=np.float64))
        self.coef_ = np.zeros(feature_count, dtype=np.float64)
        self.intercept_ = 0.0

    @property
    def n_features(self) -> int:
        """Number of features after polynomial expansion."""
        return self.coef_.size

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply the same deterministic feature mapping at every base station."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.config.window_size:
            raise ValueError(
                f"X must have shape (n_samples, {self.config.window_size})."
            )
        if not np.all(np.isfinite(X)) or np.any(X < 0):
            raise ValueError("Packet-arrival inputs must be finite and non-negative.")
        return self._polynomial.transform(X / self.config.input_scale)

    def get_parameters(self) -> list[np.ndarray]:
        """Return copies of model parameters suitable for federated exchange."""
        return [
            self.coef_.copy(),
            np.asarray([self.intercept_], dtype=np.float64),
        ]

    def set_parameters(self, parameters: list[np.ndarray]) -> None:
        """Load coefficients and intercept from a global model."""
        if len(parameters) != 2:
            raise ValueError("Expected [coefficients, intercept].")
        coefficients = np.asarray(parameters[0], dtype=np.float64)
        intercept = np.asarray(parameters[1], dtype=np.float64)
        if coefficients.shape != (self.n_features,) or intercept.shape != (1,):
            raise ValueError("Model parameters have incompatible shapes.")
        if not np.all(np.isfinite(coefficients)) or not np.all(np.isfinite(intercept)):
            raise ValueError("Model parameters must be finite.")
        self.coef_ = coefficients.copy()
        self.intercept_ = float(intercept[0])

    def predict_mean(self, X: np.ndarray) -> np.ndarray:
        """Predict continuous conditional-mean candidates (not packet counts)."""
        Z = self.transform(X)
        return Z @ self.coef_ + self.intercept_

    def predict_counts(self, X: np.ndarray) -> np.ndarray:
        """Convert predictions to non-negative integer packet counts."""
        return np.maximum(0, np.rint(self.predict_mean(X))).astype(np.int64)

    def fit_local(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        epochs: int = 5,
        batch_size: int = 128,
        learning_rate: float = 0.01,
        seed: int = 42,
        gradient_clip: float = 10.0,
    ) -> dict[str, float | int]:
        """Update current model weights using only one station's training data.

        Does not reinitialize parameters: clients should call set_parameters()
        with global weights at the beginning of every federated round.
        """
        if epochs < 1 or batch_size < 1 or seed < 0:
            raise ValueError("epochs, batch_size or seed is invalid.")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")
        if not np.isfinite(gradient_clip) or gradient_clip <= 0:
            raise ValueError("gradient_clip must be finite and positive.")

        Z = self.transform(X)
        y = np.asarray(y, dtype=np.float64)
        if y.ndim != 1 or len(y) != len(Z) or len(y) == 0:
            raise ValueError("y must have one target per sample and be nonempty.")
        if not np.all(np.isfinite(y)) or np.any(y < 0):
            raise ValueError("Targets must be finite and non-negative.")
        if not np.all(y == np.rint(y)):
            raise ValueError("Packet-arrival targets must be integer counts.")

        rng = np.random.default_rng(seed)
        n_samples = len(y)
        for _ in range(epochs):
            indices = rng.permutation(n_samples)
            for start in range(0, n_samples, batch_size):
                batch = indices[start:start + batch_size]
                Z_batch = Z[batch]
                errors = Z_batch @ self.coef_ + self.intercept_ - y[batch]

                # Gradient of mean squared loss / 2 plus L2 penalty / 2.
                gradient_w = (
                    Z_batch.T @ errors / len(batch)
                    + self.config.l2 * self.coef_
                )
                gradient_b = float(np.mean(errors))

                gradient_norm = np.sqrt(
                    np.dot(gradient_w, gradient_w) + gradient_b**2
                )
                if gradient_norm > gradient_clip:
                    scale = gradient_clip / gradient_norm
                    gradient_w *= scale
                    gradient_b *= scale

                self.coef_ -= learning_rate * gradient_w
                self.intercept_ -= learning_rate * gradient_b

        residual = Z @ self.coef_ + self.intercept_ - y
        mse = float(np.mean(residual**2))
        objective = float(mse / 2 + self.config.l2 * np.dot(self.coef_, self.coef_) / 2)
        return {
            "n_samples": n_samples,
            "epochs": epochs,
            "mse": mse,
            "objective": objective,
        }

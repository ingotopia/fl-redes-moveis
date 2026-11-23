"""
Poisson INGARCH(1,1) simulation and parameter estimation.

Based on:
    Diogo Ribeiro - count-time-series
    https://github.com/DiogoRibeiro7/count-time-series

License:
    Apache License, Version 2.0
    SPDX-License-Identifier: Apache-2.0

Modifications:
    Adapted for synthetic packet-arrival modeling
    in a federated learning research project.
    Adjusted imports and validation utilities
    for integration with the project structure.

Original project attribution and license are retained.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import lgamma
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


# ===================================================
# Parameter and data validation
# ===================================================

def _validate_dynamics(
    omega: float,
    alpha: float,
    beta: float,
) -> tuple[float, float, float]:
    """Validate INGARCH(1,1) model parameters."""

    values = (omega, alpha, beta)

    if any(
        isinstance(value, bool) or not isinstance(value, Real)
        for value in values
    ):
        raise TypeError(
            "omega, alpha, and beta must be real numbers."
        )

    omega, alpha, beta = map(float, values)

    if not all(np.isfinite(value) for value in values):
        raise ValueError("INGARCH parameters must be finite.")

    if omega <= 0 or alpha < 0 or beta < 0:
        raise ValueError(
            "Require omega > 0, alpha >= 0, beta >= 0."
        )

    if alpha + beta >= 1:
        raise ValueError(
            "alpha + beta must be strictly smaller than one."
        )

    return omega, alpha, beta


def _as_counts(values: ArrayLike) -> IntArray:
    """Convert observations to valid non-negative integer counts."""

    array = np.asarray(values)

    if array.ndim != 1 or array.size == 0:
        raise ValueError(
            "Counts must be a non-empty one-dimensional array."
        )

    if not (
        np.issubdtype(array.dtype, np.integer)
        or np.issubdtype(array.dtype, np.floating)
    ):
        raise ValueError("Counts must be numeric.")

    if not np.all(np.isfinite(array)):
        raise ValueError("Counts must contain finite values.")

    if np.any(array < 0) or np.any(array != np.floor(array)):
        raise ValueError(
            "Counts must contain non-negative integers."
        )

    return np.array(array, dtype=np.int64, copy=True)


# ===================================================
# Simulation result
# ===================================================

@dataclass(frozen=True, slots=True)
class PoissonINGARCHSimulation:
    """Store simulated packet arrivals and conditional intensities."""

    counts: IntArray
    intensity: FloatArray
    omega: float
    alpha: float
    beta: float

    def __post_init__(self) -> None:
        """Validate and freeze simulation arrays."""

        _validate_dynamics(
            self.omega,
            self.alpha,
            self.beta,
        )

        counts = _as_counts(self.counts)

        intensities = np.array(
            self.intensity,
            dtype=np.float64,
            copy=True,
        )

        if intensities.shape != counts.shape:
            raise ValueError(
                "Counts and intensity must have the same shape."
            )

        if (
            not np.all(np.isfinite(intensities))
            or np.any(intensities <= 0)
        ):
            raise ValueError(
                "Intensity must contain finite positive values."
            )

        counts.setflags(write=False)
        intensities.setflags(write=False)

        object.__setattr__(self, "counts", counts)
        object.__setattr__(self, "intensity", intensities)

    @property
    def nobs(self) -> int:
        """Return the number of retained observations."""
        return int(self.counts.size)


# ===================================================
# INGARCH simulation
# ===================================================

def simulate_poisson_ingarch(
    nobs: int,
    *,
    omega: float,
    alpha: float,
    beta: float,
    burn_in: int = 200,
    initial_intensity: float | None = None,
    rng: np.random.Generator | None = None,
) -> PoissonINGARCHSimulation:
    """Simulate a Poisson INGARCH(1,1) process."""

    if (
        isinstance(nobs, bool)
        or not isinstance(nobs, int)
        or nobs < 1
    ):
        raise ValueError("nobs must be a positive integer.")

    if (
        isinstance(burn_in, bool)
        or not isinstance(burn_in, int)
        or burn_in < 0
    ):
        raise ValueError(
            "burn_in must be a non-negative integer."
        )

    omega, alpha, beta = _validate_dynamics(
        omega,
        alpha,
        beta,
    )

    if initial_intensity is None:
        initial = omega / (1.0 - alpha - beta)
    else:
        initial = float(initial_intensity)

    if not np.isfinite(initial) or initial <= 0:
        raise ValueError(
            "initial_intensity must be finite and positive."
        )

    if rng is not None and not isinstance(
        rng, np.random.Generator
    ):
        raise TypeError(
            "rng must be a numpy.random.Generator or None."
        )

    generator = (
        rng if rng is not None else np.random.default_rng()
    )

    total = nobs + burn_in

    counts = np.empty(total, dtype=np.int64)
    intensity = np.empty(total, dtype=np.float64)

    intensity[0] = initial
    counts[0] = generator.poisson(initial)

    for t in range(1, total):
        intensity[t] = (
            omega
            + alpha * counts[t - 1]
            + beta * intensity[t - 1]
        )

        counts[t] = generator.poisson(intensity[t])

    return PoissonINGARCHSimulation(
        counts=counts[burn_in:],
        intensity=intensity[burn_in:],
        omega=omega,
        alpha=alpha,
        beta=beta,
    )


# ===================================================
# Conditional intensity and likelihood
# ===================================================

def _conditional_intensity(
    counts: IntArray,
    omega: float,
    alpha: float,
    beta: float,
    initial: float,
) -> FloatArray:
    """Compute conditional intensities for observed counts."""

    intensity = np.empty(counts.size, dtype=np.float64)
    intensity[0] = initial

    for t in range(1, counts.size):
        intensity[t] = (
            omega
            + alpha * counts[t - 1]
            + beta * intensity[t - 1]
        )

    return intensity


def _transform_parameters(
    theta: FloatArray,
) -> tuple[float, float, float]:
    """Map optimizer parameters to the stable INGARCH region."""

    omega = float(np.exp(np.clip(theta[0], -100, 100)))

    logits = np.array(
        [0.0, theta[1], theta[2]],
        dtype=np.float64,
    )

    weights = np.exp(logits - np.max(logits))
    weights /= weights.sum()

    alpha = float(weights[1])
    beta = float(weights[2])

    return omega, alpha, beta


def _negative_log_likelihood(
    theta: FloatArray,
    counts: IntArray,
    initial: float,
) -> float:
    """Calculate the negative conditional Poisson log-likelihood."""

    omega, alpha, beta = _transform_parameters(theta)

    intensity = _conditional_intensity(
        counts,
        omega,
        alpha,
        beta,
        initial,
    )

    if (
        np.any(intensity <= 0)
        or not np.all(np.isfinite(intensity))
    ):
        return float("inf")

    log_likelihood = sum(
        float(y) * np.log(lam)
        - lam
        - lgamma(float(y) + 1.0)
        for y, lam in zip(counts[1:], intensity[1:])
    )

    return -float(log_likelihood)


# ===================================================
# Estimation result
# ===================================================

@dataclass(frozen=True, slots=True)
class PoissonINGARCHResult:
    """Store an INGARCH conditional maximum-likelihood fit."""

    omega: float
    alpha: float
    beta: float
    observed_counts: IntArray
    fitted_intensity: FloatArray
    initial_intensity: float
    log_likelihood: float
    aic: float
    bic: float
    converged: bool
    iterations: int
    optimizer_message: str

    def __post_init__(self) -> None:
        """Validate and freeze fitted observations."""

        _validate_dynamics(
            self.omega,
            self.alpha,
            self.beta,
        )

        observed = _as_counts(self.observed_counts)

        intensities = np.array(
            self.fitted_intensity,
            dtype=np.float64,
            copy=True,
        )

        if (
            intensities.shape != observed.shape
            or not np.all(np.isfinite(intensities))
            or np.any(intensities <= 0)
        ):
            raise ValueError(
                "Fitted intensities must match counts and be positive."
            )

        observed.setflags(write=False)
        intensities.setflags(write=False)

        object.__setattr__(
            self, "observed_counts", observed
        )
        object.__setattr__(
            self, "fitted_intensity", intensities
        )

    @property
    def nobs(self) -> int:
        """Return the number of fitted observations."""
        return int(self.observed_counts.size)

    @property
    def unconditional_mean(self) -> float:
        """Return the stationary mean implied by the fitted model."""
        return self.omega / (
            1.0 - self.alpha - self.beta
        )

    def forecast_mean(self, steps: int = 1) -> FloatArray:
        """Forecast expected arrivals over future intervals."""

        if (
            isinstance(steps, bool)
            or not isinstance(steps, int)
            or steps < 1
        ):
            raise ValueError("steps must be a positive integer.")

        forecasts = np.empty(steps, dtype=np.float64)

        forecasts[0] = (
            self.omega
            + self.alpha * self.observed_counts[-1]
            + self.beta * self.fitted_intensity[-1]
        )

        for t in range(1, steps):
            forecasts[t] = (
                self.omega
                + (self.alpha + self.beta) * forecasts[t - 1]
            )

        return forecasts


# ===================================================
# INGARCH parameter estimation
# ===================================================

def fit_poisson_ingarch(
    counts: ArrayLike,
    *,
    initial_intensity: float | None = None,
    max_iterations: int = 1000,
    tolerance: float = 1e-8,
) -> PoissonINGARCHResult:
    """Fit Poisson INGARCH(1,1) by conditional maximum likelihood."""

    y = _as_counts(counts)

    if y.size < 3:
        raise ValueError(
            "At least three observations are required."
        )

    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, int)
        or max_iterations < 1
    ):
        raise ValueError(
            "max_iterations must be a positive integer."
        )

    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError(
            "tolerance must be finite and positive."
        )

    if initial_intensity is None:
        initial = max(float(y.mean()), 0.1)
    else:
        initial = float(initial_intensity)

    if not np.isfinite(initial) or initial <= 0:
        raise ValueError(
            "initial_intensity must be finite and positive."
        )

    alpha_start = 0.1
    beta_start = 0.5

    omega_start = max(
        float(y.mean()) * (
            1.0 - alpha_start - beta_start
        ),
        0.1,
    )

    remainder = 1.0 - alpha_start - beta_start

    theta_start = np.array(
        [
            np.log(omega_start),
            np.log(alpha_start / remainder),
            np.log(beta_start / remainder),
        ],
        dtype=np.float64,
    )

    solution = minimize(
        _negative_log_likelihood,
        theta_start,
        args=(y, initial),
        method="L-BFGS-B",
        options={
            "maxiter": max_iterations,
            "ftol": tolerance,
        },
    )

    omega, alpha, beta = _transform_parameters(
        solution.x
    )

    fitted_intensity = _conditional_intensity(
        y,
        omega,
        alpha,
        beta,
        initial,
    )

    log_likelihood = -_negative_log_likelihood(
        solution.x,
        y,
        initial,
    )

    parameter_count = 3

    aic = (
        2 * parameter_count
        - 2 * log_likelihood
    )

    bic = (
        np.log(y.size - 1) * parameter_count
        - 2 * log_likelihood
    )

    return PoissonINGARCHResult(
        omega=omega,
        alpha=alpha,
        beta=beta,
        observed_counts=y,
        fitted_intensity=fitted_intensity,
        initial_intensity=initial,
        log_likelihood=log_likelihood,
        aic=float(aic),
        bic=float(bic),
        converged=bool(solution.success),
        iterations=int(solution.nit),
        optimizer_message=str(solution.message),
    )
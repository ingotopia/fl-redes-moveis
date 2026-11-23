"""Synthetic downlink packet-arrival datasets for horizontal FL.

Each target is an integer packet count for one user at one TTI.
All model inputs contain past counts only. No ML models are trained here.
"""

from dataclasses import dataclass
from typing import Mapping
import zlib

import numpy as np

from .ingarch import simulate_poisson_ingarch


@dataclass(frozen=True)
class StationConfig:
    """Experimental configuration of one base station."""

    omega: float
    alpha: float
    beta: float
    n_users: int = 3
    n_ttis: int = 5000
    min_user_load: float = 0.8
    max_user_load: float = 1.2

# Illustrative parameters, not calibrated from field measurements.
DEFAULT_STATIONS = {
    "BS1": StationConfig(omega=0.4, alpha=0.25, beta=0.50),
    "BS2": StationConfig(omega=0.8, alpha=0.30, beta=0.50),
    "BS3": StationConfig(omega=1.2, alpha=0.30, beta=0.50),
}


@dataclass(frozen=True)
class DataSplit:
    X: np.ndarray
    y: np.ndarray
    user_ids: np.ndarray
    tti_indices: np.ndarray


@dataclass(frozen=True)
class UserMetadata:
    station_id: str
    user_id: int
    omega: float
    alpha: float
    beta: float
    n_ttis: int
    seed_components: tuple[int, int, int]

@dataclass(frozen=True)
class BaseStationDataset:
    station_id: str
    config: StationConfig
    window_size: int
    train_fraction: float
    validation_fraction: float
    burn_in: int
    seed: int
    train: DataSplit
    validation: DataSplit
    test: DataSplit
    users: tuple[UserMetadata, ...]


def create_sliding_windows(counts: np.ndarray, window_size: int):
    """Forecast count at TTI t using counts from t-window_size to t-1.

    Returned indices are zero-based target indices (converted later to TTI).
    """
    counts = np.asarray(counts)

    if counts.ndim != 1 or not np.issubdtype(counts.dtype, np.integer):
        raise ValueError("counts must be a 1D array of integer values.")
    if np.any(counts < 0):
        raise ValueError("Packet arrivals must be non-negative.")
    if window_size < 1 or window_size >= len(counts):
        raise ValueError("window_size must be between 1 and len(counts)-1.")

    indices = np.arange(window_size, len(counts), dtype=np.int64)
    X = np.stack([counts[t - window_size:t] for t in indices]).astype(
        np.float64, copy=False
    )
    y = counts[indices].astype(np.int64, copy=False)
    return X, y, indices


def _combine(parts: list[DataSplit]) -> DataSplit:
    return DataSplit(
        X=np.concatenate([part.X for part in parts]),
        y=np.concatenate([part.y for part in parts]),
        user_ids=np.concatenate([part.user_ids for part in parts]),
        tti_indices=np.concatenate([part.tti_indices for part in parts]),
    )


def _validate_station(station_id: str, config: StationConfig, window_size: int,
                      train_fraction: float, validation_fraction: float) -> tuple[int, int]:
    if not station_id:
        raise ValueError("Station IDs must be nonempty strings.")
    if config.omega <= 0 or config.alpha < 0 or config.beta < 0:
        raise ValueError(f"Invalid INGARCH parameters for {station_id}.")
    if config.alpha + config.beta >= 1:
        raise ValueError(f"INGARCH must be stationary for {station_id}.")
    if config.n_users < 1 or config.n_ttis <= window_size:
        raise ValueError(f"Invalid number of users or TTIs for {station_id}.")
    if not (0 < config.min_user_load <= config.max_user_load):
        raise ValueError(f"Invalid user load range for {station_id}.")

    train_end = int(config.n_ttis * train_fraction)
    validation_end = int(config.n_ttis * (train_fraction + validation_fraction))
    if not (window_size < train_end < validation_end < config.n_ttis):
        raise ValueError(f"Not enough TTIs for chronological splits in {station_id}.")
    return train_end, validation_end


def build_federated_datasets(
    stations: Mapping[str, StationConfig] | None = None,
    *,
    window_size: int = 5,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    burn_in: int = 200,
    seed: int = 42,
) -> dict[str, BaseStationDataset]:
    """Create independent per-user series and per-BS chronological datasets.

    Features of validation/test samples may contain earlier observed counts
    from the preceding split. Targets never cross a split boundary.
    """

    if stations is None:
        stations = DEFAULT_STATIONS
    if not stations:
        raise ValueError("At least one base station must be configured.")
    if window_size < 1 or burn_in < 0 or seed < 0:
        raise ValueError("window_size, burn_in or seed is invalid.")
    if not (0 < train_fraction < 1 and 0 < validation_fraction < 1
            and train_fraction + validation_fraction < 1):
        raise ValueError("Invalid training/validation fractions.")

    datasets: dict[str, BaseStationDataset] = {}
    for station_id, config in stations.items():
        train_end, validation_end = _validate_station(
            station_id, config, window_size, train_fraction, validation_fraction
        )
        parts: dict[str, list[DataSplit]] = {
            "train": [], "validation": [], "test": []
        }
        user_metadata = []

        load_factors = (
            np.array([1.0]) if config.n_users == 1 else
            np.linspace(config.min_user_load, config.max_user_load, config.n_users)
        )
        # Stable station identifier: Python's built-in hash() changes per run.
        station_seed = zlib.crc32(station_id.encode("utf-8"))

        for user_id, factor in enumerate(load_factors, start=1):
            user_omega = config.omega * float(factor)
            seed_parts = (int(seed), int(station_seed), int(user_id))
            rng = np.random.default_rng(np.random.SeedSequence(seed_parts))
            series = simulate_poisson_ingarch(
                nobs=config.n_ttis,
                omega=user_omega,
                alpha=config.alpha,
                beta=config.beta,
                burn_in=burn_in,
                rng=rng,
            )
            X, y, target_indices = create_sliding_windows(
                series.counts, window_size
            )
            masks = {
                "train": target_indices < train_end,
                "validation": (target_indices >= train_end)
                              & (target_indices < validation_end),
                "test": target_indices >= validation_end,
            }
            for name, mask in masks.items():
                parts[name].append(DataSplit(
                    X=X[mask],
                    y=y[mask],
                    user_ids=np.full(int(np.sum(mask)), user_id, dtype=np.int64),
                    tti_indices=target_indices[mask] + 1,
                ))
            user_metadata.append(UserMetadata(
                station_id=station_id,
                user_id=user_id,
                omega=user_omega,
                alpha=config.alpha,
                beta=config.beta,
                n_ttis=config.n_ttis,
                seed_components=seed_parts,
            ))

        datasets[station_id] = BaseStationDataset(
            station_id=station_id,
            config=config,
            window_size=window_size,
            train_fraction=train_fraction,
            validation_fraction=validation_fraction,
            burn_in=burn_in,
            seed=seed,
            train=_combine(parts["train"]),
            validation=_combine(parts["validation"]),
            test=_combine(parts["test"]),
            users=tuple(user_metadata),
        )
    return datasets
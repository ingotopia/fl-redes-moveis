"""Nonlinear, mean-preserving Poisson INGARCH experiment datasets.

This module reproduces the generator and splits used in 09_nonlinear_ingarch.ipynb.
It does not use any validation or test targets during training.
"""
from __future__ import annotations

from collections.abc import Mapping
import zlib

import numpy as np

from pytorchexample.data.dataset import (
    BaseStationDataset, DataSplit, DEFAULT_STATIONS, StationConfig,
    UserMetadata, create_sliding_windows,
)


def simulate_nonlinear_poisson_ingarch(nobs: int, *, omega: float,
                                       alpha: float, beta: float,
                                       gamma: float = 0.90,
                                       burn_in: int = 200,
                                       rng: np.random.Generator):
    """Returns (counts, latent intensity), matching notebook 09.

    lambda[t] = omega + alpha * ((1-gamma)*Y[t-1] +
                  gamma*Y[t-1]**2/(lambda[t-1]+1)) + beta*lambda[t-1].
    For Poisson Y|lambda, E[Y**2/(lambda+1)|lambda] == lambda.
    Thus the unconditional stationary mean is omega/(1-alpha-beta),
    when the process is stable; dependence and variance need not match.
    """
    if not (nobs > 0 and omega > 0 and alpha >= 0 and beta >= 0
            and alpha + beta < 1 and 0 <= gamma <= 1 and burn_in >= 0):
        raise ValueError("Invalid nonlinear INGARCH parameters")
    total = int(nobs + burn_in)
    y = np.empty(total, dtype=np.int64)
    lam = np.empty(total, dtype=np.float64)
    lam[0] = omega / (1 - alpha - beta)
    y[0] = rng.poisson(lam[0])
    for t in range(1, total):
        previous_intensity = float(lam[t - 1])
        previous_count = float(y[t - 1])
        feedback = ((1 - gamma) * previous_count
                    + gamma * previous_count ** 2 / (previous_intensity + 1))
        lam[t] = omega + alpha * feedback + beta * previous_intensity
        if not np.isfinite(lam[t]) or lam[t] <= 0:
            raise FloatingPointError("Invalid nonlinear INGARCH intensity")
        y[t] = rng.poisson(lam[t])
    return y[burn_in:].copy(), lam[burn_in:].copy()


def _concatenate(parts: list[DataSplit]) -> DataSplit:
    return DataSplit(
        X=np.concatenate([part.X for part in parts]),
        y=np.concatenate([part.y for part in parts]),
        user_ids=np.concatenate([part.user_ids for part in parts]),
        tti_indices=np.concatenate([part.tti_indices for part in parts]),
    )


def build_nonlinear_federated_datasets(
    stations: Mapping[str, StationConfig] | None = None,
    *, window_size: int = 5, train_fraction: float = 0.70,
    validation_fraction: float = 0.15, burn_in: int = 200,
    seed: int = 42, gamma: float = 0.90,
) -> dict[str, BaseStationDataset]:
    if stations is None:
        stations = DEFAULT_STATIONS
    if not (0 < train_fraction < 1 and 0 < validation_fraction < 1
            and train_fraction + validation_fraction < 1):
        raise ValueError("Invalid chronological partition fractions")
    if seed < 0 or burn_in < 0 or not 0 <= gamma <= 1:
        raise ValueError("Invalid seed, burn-in or gamma")
    datasets = {}
    for station_id, cfg in stations.items():
        if not (0 <= cfg.alpha and 0 <= cfg.beta and cfg.alpha + cfg.beta < 1
                and cfg.omega > 0 and cfg.n_users >= 1):
            raise ValueError(f"Invalid station configuration for {station_id}")
        train_end = int(cfg.n_ttis * train_fraction)
        validation_end = int(cfg.n_ttis * (train_fraction + validation_fraction))
        if not window_size < train_end < validation_end < cfg.n_ttis:
            raise ValueError(f"Invalid split lengths for {station_id}")
        loads = (np.array([1.0]) if cfg.n_users == 1 else
                 np.linspace(cfg.min_user_load, cfg.max_user_load, cfg.n_users))
        parts = {split: [] for split in ("train", "validation", "test")}
        metadata = []
        station_seed = zlib.crc32(station_id.encode("utf-8"))
        for user_id, load in enumerate(loads, start=1):
            omega = float(cfg.omega * load)
            seed_parts = (int(seed), int(station_seed), int(user_id))
            rng = np.random.default_rng(np.random.SeedSequence(seed_parts))
            counts, _ = simulate_nonlinear_poisson_ingarch(
                nobs=cfg.n_ttis, omega=omega, alpha=cfg.alpha,
                beta=cfg.beta, gamma=gamma, burn_in=burn_in, rng=rng)
            X, y, indices = create_sliding_windows(counts, window_size)
            masks = {
                "train": indices < train_end,
                "validation": (indices >= train_end) & (indices < validation_end),
                "test": indices >= validation_end,
            }
            for name, mask in masks.items():
                parts[name].append(DataSplit(
                    X=X[mask], y=y[mask],
                    user_ids=np.full(int(mask.sum()), user_id, dtype=np.int64),
                    tti_indices=indices[mask] + 1,
                ))
            metadata.append(UserMetadata(
                station_id=station_id, user_id=user_id,
                omega=omega, alpha=cfg.alpha, beta=cfg.beta,
                n_ttis=cfg.n_ttis, seed_components=seed_parts,
            ))
        datasets[station_id] = BaseStationDataset(
            station_id=station_id, config=cfg, window_size=window_size,
            train_fraction=train_fraction, validation_fraction=validation_fraction,
            burn_in=burn_in, seed=seed,
            train=_concatenate(parts["train"]),
            validation=_concatenate(parts["validation"]),
            test=_concatenate(parts["test"]),
            users=tuple(metadata),
        )
    return datasets

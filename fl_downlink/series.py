"""Observed per-user arrival trajectories for training and validation (no test data).

A trajectory joins two sources:

* **training counts** (TTIs 1-3500), regenerated with the frozen generator
  exactly as ``pytorchexample.task.load_station_data`` does for
  ``data-generator = "nonlinear"`` and gamma = 0 (identical to the linear
  generator, as notebook 13 verified); and
* **validation counts** (TTIs 3501-4250) for the stationary, gradual and
  abrupt scenarios, read from the stored forecasts of notebooks 14 and 15A, so
  that the drift paths are the very trajectories used historically.

The generator necessarily simulates all 5,000 TTIs, but only the training
split is kept; validation comes from stored files and test targets are never
loaded. Every training series is checked against the SHA-256 digest recorded
in the training-only INGARCH fit cache of notebook 13.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from fl_downlink import config
from fl_downlink.provenance import sha256_bytes
from pytorchexample.data.dataset import DEFAULT_STATIONS
from pytorchexample.data.nonlinear_experiment import build_nonlinear_federated_datasets

#: Stored forecast tables that contain each validation scenario.
VALIDATION_SOURCES: dict[str, str] = {
    "stationary": "gradual_gamma_drift/full/validation_forecasts.csv",
    "gradual": "gradual_gamma_drift/full/validation_forecasts.csv",
    "abrupt": "abrupt_gamma_drift/full/validation_forecasts.csv",
}


@dataclass(frozen=True)
class UserTrajectory:
    """Observed arrivals of one user; ``counts[i]`` is the arrival count at TTI ``i + 1``."""

    scenario: str
    seed: int
    station: str
    user: int
    counts: np.ndarray

    def __post_init__(self) -> None:
        counts = np.asarray(self.counts)
        if counts.ndim != 1 or not np.issubdtype(counts.dtype, np.integer) or np.any(counts < 0):
            raise ValueError("counts must be a 1-D array of non-negative integers.")
        if counts.size > config.VALIDATION_END_TTI:
            raise ValueError("Trajectories must not extend into the test partition.")
        frozen = np.array(counts, dtype=np.int64, copy=True)
        frozen.setflags(write=False)
        object.__setattr__(self, "counts", frozen)

    @property
    def last_tti(self) -> int:
        return int(self.counts.size)

    @property
    def key(self) -> tuple[str, int, str, int]:
        return (self.scenario, self.seed, self.station, self.user)

    def history(self, origin_tti: int) -> np.ndarray:
        """Arrivals observed up to and including ``origin_tti`` (read-only)."""

        if not 1 <= origin_tti <= self.last_tti:
            raise ValueError(f"origin {origin_tti} outside 1..{self.last_tti}")
        return self.counts[:origin_tti]

    def truncated(self, origin_tti: int) -> "UserTrajectory":
        """Copy that physically excludes every arrival after ``origin_tti``."""

        return UserTrajectory(self.scenario, self.seed, self.station, self.user, self.history(origin_tti))

    def windows(self, origins: np.ndarray, size: int) -> np.ndarray:
        """Lag windows ``(A[t-size+1], ..., A[t])`` for each origin ``t`` (float64)."""

        origins = np.asarray(origins, dtype=np.int64)
        if np.any(origins < size) or np.any(origins > self.last_tti):
            raise ValueError("Origins must satisfy size <= origin <= last observed TTI.")
        offsets = np.arange(-size, 0, dtype=np.int64)
        return self.counts[origins[:, None] + offsets[None, :]].astype(np.float64)

    def at(self, ttis: np.ndarray) -> np.ndarray:
        """Observed arrivals at the given TTIs (all must already be observed)."""

        ttis = np.asarray(ttis, dtype=np.int64)
        if np.any(ttis < 1) or np.any(ttis > self.last_tti):
            raise ValueError("Requested TTIs outside the observed trajectory.")
        return self.counts[ttis - 1]

    @property
    def training_counts(self) -> np.ndarray:
        return self.counts[: config.TRAIN_END_TTI]


@lru_cache(maxsize=64)
def _station_training(seed: int, station: str, gamma: float) -> dict[int, np.ndarray]:
    block = build_nonlinear_federated_datasets(
        stations={station: DEFAULT_STATIONS[station]},
        window_size=int(config.flower_app_config()["window-size"]),
        train_fraction=config.TRAIN_FRACTION,
        validation_fraction=config.VALIDATION_FRACTION,
        burn_in=config.BURN_IN,
        seed=seed,
        gamma=gamma,
    )[station]
    series: dict[int, np.ndarray] = {}
    for user in np.unique(block.train.user_ids):
        index = np.flatnonzero(block.train.user_ids == user)
        index = index[np.argsort(block.train.tti_indices[index])]
        first_window = np.asarray(block.train.X[index[0]], dtype=np.int64)
        counts = np.concatenate([first_window, np.asarray(block.train.y[index], dtype=np.int64)])
        if counts.size != config.TRAIN_END_TTI:
            raise AssertionError("Unexpected training length.")
        counts.setflags(write=False)
        series[int(user)] = counts
    return series


def training_counts(seed: int, station: str, user: int, *, gamma: float = 0.0) -> np.ndarray:
    """Training arrivals (TTIs 1-3500) for one user, regenerated deterministically."""

    return _station_training(int(seed), str(station), float(gamma))[int(user)]


def training_digest(counts: np.ndarray) -> str:
    """Digest used by the historical fit cache: SHA-256 of contiguous int64 bytes."""

    return sha256_bytes(np.ascontiguousarray(np.asarray(counts, dtype=np.int64)).tobytes())


def recorded_training_digest(seed: int, station: str, user: int, root: Path | None = None) -> str:
    results = (root or config.PROJECT_ROOT) / "results"
    path = results / config.INGARCH_FIT_TEMPLATE.format(seed=seed, station=station, user=user, family="linear")
    return json.loads(path.read_text(encoding="utf-8"))["train_digest"]


@lru_cache(maxsize=4)
def _validation_table(relative: str, root: str) -> pd.DataFrame:
    frame = pd.read_csv(Path(root) / "results" / relative,
                        usecols=["seed", "station", "user", "mode", "TTI", "observed"])
    return frame


def validation_counts(scenario: str, root: Path | None = None) -> pd.DataFrame:
    """Observed validation arrivals for one scenario (columns seed, station, user, TTI, observed)."""

    if scenario not in VALIDATION_SOURCES:
        raise ValueError(f"Unknown scenario {scenario!r}")
    table = _validation_table(VALIDATION_SOURCES[scenario], str(root or config.PROJECT_ROOT))
    frame = table[table["mode"] == scenario].drop(columns="mode").reset_index(drop=True)
    if frame["TTI"].min() != config.FIRST_VALIDATION_TTI or frame["TTI"].max() != config.VALIDATION_END_TTI:
        raise AssertionError("Validation table does not span TTIs 3501-4250.")
    return frame


def build_trajectories(scenarios: Iterable[str] = config.SCENARIOS,
                       seeds: Iterable[int] = config.DATASET_SEEDS,
                       root: Path | None = None, *, verify_training: bool = True) -> dict[tuple, UserTrajectory]:
    """Assemble trajectories for every scenario, seed, station and user."""

    root = root or config.PROJECT_ROOT
    seeds = tuple(seeds)
    trajectories: dict[tuple, UserTrajectory] = {}
    for scenario in scenarios:
        table = validation_counts(scenario, root)
        table = table[table["seed"].isin(seeds)]
        for (seed, station, user), group in table.groupby(["seed", "station", "user"], sort=True):
            group = group.sort_values("TTI")
            expected = np.arange(config.FIRST_VALIDATION_TTI, config.VALIDATION_END_TTI + 1)
            if not np.array_equal(group["TTI"].to_numpy(), expected):
                raise AssertionError(f"Incomplete validation path for {scenario}/{seed}/{station}/{user}.")
            train = training_counts(int(seed), str(station), int(user))
            if verify_training and training_digest(train) != recorded_training_digest(int(seed), str(station), int(user), root):
                raise AssertionError(f"Training series differs from the historical fit cache: {seed}/{station}/{user}")
            counts = np.concatenate([train, group["observed"].to_numpy(np.int64)])
            trajectory = UserTrajectory(scenario, int(seed), str(station), int(user), counts)
            trajectories[trajectory.key] = trajectory
    return trajectories

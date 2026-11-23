"""Multi-step forecasting of downlink arrivals with explicit temporal guards.

Origin and horizon
------------------
An origin ``t`` is a TTI whose arrival ``A[t]`` has just been observed. The
``h``-step forecast targets TTI ``t + h``. Forecasts for ``h = 1, 2, 3`` from
the same origin are produced with information available at ``t`` only.

Strategies
----------
* **Window models (Ridge, MLP).** Both use the last five observed counts as
  inputs and apply ``input_scale`` internally. The *recursive* strategy feeds
  each continuous forecast back as the newest lag (Ben Taieb & Hyndman, 2014).
  Because the frozen models reject negative inputs and arrivals cannot be
  negative, the value fed back is ``max(0, forecast)``; the reported forecast
  itself is the raw model output. Rounding is applied to outputs only.
* **INGARCH.** For the linear and the mean-preserving nonlinear recursions
  ``E[Y^2/(lambda+1) | lambda] = lambda`` under a Poisson law, so for both
  families ``E[A[t+h] | F_t] = m_h`` with ``m_1 = lambda[t+1]`` and
  ``m_h = omega + (alpha + beta) m_{h-1}``. These means are exact and use no
  future arrivals. (Plugging the point forecast into the nonlinear recursion
  would be biased because ``lambda^2/(lambda+1) != lambda``.)
* **Persistence** repeats ``A[t]``; the **historical mean** is the user's
  training mean (TTIs 1-3500).

Integer forecasts are ``max(0, rint(forecast))`` (round half to even, as in
``predict_counts`` of the frozen models).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import poisson

from fl_downlink import config
from fl_downlink.checkpoints import CheckpointRecord, CheckpointSchedule
from fl_downlink.series import UserTrajectory, training_digest


class LeakageError(RuntimeError):
    """Raised when a forecast or an interface would expose future information."""


# ---------------------------------------------------------------------------
# Model specifications
# ---------------------------------------------------------------------------

FAMILIES = ("mlp", "ridge", "persistence", "historical_mean", "ingarch_linear", "ingarch_nonlinear")


@dataclass(frozen=True)
class ModelSpec:
    name: str        # label used in exports, e.g. "mlp_fedavg_updated"
    family: str      # one of FAMILIES
    condition: str   # "frozen", "updated" or "not_applicable"

    def __post_init__(self) -> None:
        if self.family not in FAMILIES:
            raise ValueError(f"Unknown family {self.family!r}")
        if self.condition not in ("frozen", "updated", "not_applicable"):
            raise ValueError(f"Unknown condition {self.condition!r}")


STANDARD_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec("mlp_fedavg_frozen", "mlp", "frozen"),
    ModelSpec("mlp_fedavg_updated", "mlp", "updated"),
    ModelSpec("ridge_fedavg_frozen", "ridge", "frozen"),
    ModelSpec("ridge_fedavg_updated", "ridge", "updated"),
    ModelSpec("ingarch_linear_frozen", "ingarch_linear", "frozen"),
    ModelSpec("ingarch_nonlinear_frozen", "ingarch_nonlinear", "frozen"),
    ModelSpec("persistence", "persistence", "not_applicable"),
    ModelSpec("historical_mean", "historical_mean", "not_applicable"),
)


def forecast_origins(first: int = config.FIRST_FORECAST_ORIGIN, last: int = config.LAST_FORECAST_ORIGIN,
                     horizon: int = config.FORECAST_HORIZON) -> np.ndarray:
    """Origins whose ``horizon`` targets all lie in validation (3500..4247 for H = 3)."""

    if first < config.TRAIN_END_TTI:
        raise LeakageError("Origins before TTI 3500 precede the availability of the initial checkpoints.")
    if last + horizon > config.VALIDATION_END_TTI:
        raise LeakageError("Targets beyond TTI 4250 would belong to the reserved test partition.")
    return np.arange(first, last + 1, dtype=np.int64)


# ---------------------------------------------------------------------------
# Window models (Ridge and MLP)
# ---------------------------------------------------------------------------


@dataclass
class RecursiveResult:
    forecasts: np.ndarray        # shape (n_origins, horizon), raw continuous outputs
    negative_feedback: int       # forecasts clipped at zero before being fed back


def recursive_window_forecast(predictor, windows: np.ndarray, horizon: int) -> RecursiveResult:
    """Recursive multi-step forecasts from lag windows (oldest lag first)."""

    if horizon < 1:
        raise ValueError("horizon must be positive.")
    state = np.array(windows, dtype=np.float64, copy=True)
    if state.ndim != 2:
        raise ValueError("windows must be a 2-D array.")
    out = np.empty((state.shape[0], horizon), dtype=np.float64)
    clipped = 0
    for step in range(horizon):
        prediction = np.asarray(predictor.predict_mean(state), dtype=np.float64)
        if prediction.shape != (state.shape[0],) or not np.all(np.isfinite(prediction)):
            raise ValueError("Predictor returned an invalid forecast vector.")
        out[:, step] = prediction
        if step + 1 < horizon:
            feedback = np.maximum(prediction, 0.0)
            clipped += int(np.count_nonzero(prediction < 0))
            state = np.concatenate([state[:, 1:], feedback[:, None]], axis=1)
    return RecursiveResult(out, clipped)


def recursion_fixed_point(predictor, window_size: int, start: float, tol: float = 1e-10,
                          max_iter: int = 2000) -> float:
    """Level ``m`` with ``f(m, ..., m) = m``, reached by iterating the recursion from a constant window.

    For a stable one-step model, recursive forecasts drift towards this level
    as the horizon grows. Starting from several levels shows whether the fixed
    point is unique. Returns NaN if the iteration does not converge.
    """

    level = float(start)
    for _ in range(max_iter):
        window = np.full((1, window_size), max(level, 0.0))
        new = float(np.asarray(predictor.predict_mean(window), dtype=np.float64)[0])
        if not np.isfinite(new):
            return float("nan")
        if abs(new - level) <= tol:
            return new
        level = new
    return float("nan")


def window_model_forecasts(trajectory: UserTrajectory, schedule: CheckpointSchedule, origins: np.ndarray,
                           horizon: int, load_predictor: Callable[[CheckpointRecord], object],
                           window_size: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Forecasts using, at each origin, the latest checkpoint already available.

    Returns ``(forecasts, checkpoint_index, negative_feedback)`` where
    ``checkpoint_index`` points into ``schedule.records``.
    """

    if schedule.seed != trajectory.seed:
        raise ValueError("Checkpoint schedule and trajectory belong to different seeds.")
    origins = np.asarray(origins, dtype=np.int64)
    assignment = schedule.assign(origins)
    forecasts = np.empty((origins.size, horizon), dtype=np.float64)
    clipped = 0
    for index in np.unique(assignment):
        rows = assignment == index
        record = schedule.records[index]
        if np.any(origins[rows] < record.cutoff_tti):  # defensive: assign() already guarantees this
            raise LeakageError(f"{record.checkpoint_id} used before its cutoff.")
        result = recursive_window_forecast(load_predictor(record), trajectory.windows(origins[rows], window_size), horizon)
        forecasts[rows] = result.forecasts
        clipped += result.negative_feedback
    return forecasts, assignment, clipped


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------


def persistence_forecasts(trajectory: UserTrajectory, origins: np.ndarray, horizon: int) -> np.ndarray:
    last = trajectory.at(origins).astype(np.float64)
    return np.repeat(last[:, None], horizon, axis=1)


def historical_mean_forecasts(trajectory: UserTrajectory, origins: np.ndarray, horizon: int) -> np.ndarray:
    if np.any(np.asarray(origins) < config.TRAIN_END_TTI):
        raise LeakageError("The training mean is only available from TTI 3500 onwards.")
    mean = float(trajectory.training_counts.mean())
    return np.full((np.asarray(origins).size, horizon), mean, dtype=np.float64)


# ---------------------------------------------------------------------------
# INGARCH
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IngarchParameters:
    omega: float
    alpha: float
    beta: float
    gamma: float = 0.0

    def __post_init__(self) -> None:
        values = (self.omega, self.alpha, self.beta, self.gamma)
        if not all(np.isfinite(v) for v in values):
            raise ValueError("INGARCH parameters must be finite.")
        if not (self.omega > 0 and self.alpha >= 0 and self.beta >= 0 and self.alpha + self.beta < 1
                and 0 <= self.gamma <= 1):
            raise ValueError("INGARCH parameters outside the stable region.")


def load_ingarch_parameters(seed: int, station: str, user: int, family: str, *,
                            expected_train_digest: str, root: Path | None = None) -> IngarchParameters:
    """Training-only fit from notebook 13's cache, after checking its provenance."""

    kind = {"ingarch_linear": "linear", "ingarch_nonlinear": "nonlinear"}[family]
    path = (root or config.PROJECT_ROOT) / "results" / config.INGARCH_FIT_TEMPLATE.format(
        seed=seed, station=station, user=user, family=kind)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("method") != "conditional_poisson_MLE_v1" or payload.get("family") != kind:
        raise ValueError(f"Unexpected fit cache contents: {path}")
    if payload.get("train_digest") != expected_train_digest:
        raise LeakageError(f"Fit cache was not estimated on this training series: {path}")
    params = [float(v) for v in payload["params"]]
    if len(params) != (3 if kind == "linear" else 4):
        raise ValueError(f"Wrong number of INGARCH parameters in {path}")
    return IngarchParameters(*params[:3], gamma=params[3] if kind == "nonlinear" else 0.0)


def ingarch_intensities(counts: np.ndarray, params: IngarchParameters) -> np.ndarray:
    """Filtered intensities ``lambda[1..T+1]`` from observed counts ``A[1..T]``.

    ``lambda[1]`` is the stationary mean ``omega / (1 - alpha - beta)``; then
    ``lambda[t] = omega + alpha*((1-gamma) A[t-1] + gamma A[t-1]^2 / (lambda[t-1] + 1)) + beta lambda[t-1]``.
    Element ``i`` of the result is ``lambda[i + 1]``, so ``result[t]`` is the
    one-step intensity for TTI ``t + 1`` given arrivals up to ``t``.
    """

    counts = np.asarray(counts, dtype=np.float64)
    omega, alpha, beta, gamma = params.omega, params.alpha, params.beta, params.gamma
    lam = np.empty(counts.size + 1, dtype=np.float64)
    lam[0] = omega / (1.0 - alpha - beta)
    for t in range(1, counts.size + 1):
        y = counts[t - 1]
        previous = lam[t - 1]
        feedback = (1.0 - gamma) * y + gamma * y * y / (previous + 1.0)
        lam[t] = omega + alpha * feedback + beta * previous
    return lam


def ingarch_mean_forecasts(next_intensity: np.ndarray, params: IngarchParameters, horizon: int) -> np.ndarray:
    """Exact conditional means ``E[A[t+h] | F_t]`` for ``h = 1..horizon``."""

    next_intensity = np.asarray(next_intensity, dtype=np.float64)
    out = np.empty((next_intensity.size, horizon), dtype=np.float64)
    out[:, 0] = next_intensity
    persistence = params.alpha + params.beta
    for step in range(1, horizon):
        out[:, step] = params.omega + persistence * out[:, step - 1]
    return out


def ingarch_forecasts(trajectory: UserTrajectory, params: IngarchParameters, origins: np.ndarray,
                      horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(mean forecasts, one-step Poisson medians)`` for each origin."""

    origins = np.asarray(origins, dtype=np.int64)
    lam = ingarch_intensities(trajectory.history(int(origins.max())), params)
    next_intensity = lam[origins]  # lambda[t+1] given A[1..t]
    medians = poisson.median(next_intensity).astype(np.int64)
    return ingarch_mean_forecasts(next_intensity, params, horizon), medians


# ---------------------------------------------------------------------------
# Long-format tables and leakage checks
# ---------------------------------------------------------------------------

OPTIMISER_COLUMNS: tuple[str, ...] = (
    "scenario", "seed", "bs_id", "user_id", "model", "checkpoint_id", "checkpoint_cutoff_tti",
    "origin_tti", "target_tti", "horizon", "forecast", "forecast_count",
)
OBSERVED_COLUMN = "observed_arrivals"
EVALUATION_COLUMNS: tuple[str, ...] = (*OPTIMISER_COLUMNS, OBSERVED_COLUMN)


def to_counts(forecasts: np.ndarray) -> np.ndarray:
    return np.maximum(0, np.rint(np.asarray(forecasts, dtype=np.float64))).astype(np.int64)


def forecast_table(trajectory: UserTrajectory, model: str, origins: np.ndarray, forecasts: np.ndarray,
                   checkpoint_ids: Sequence[str] | np.ndarray, cutoffs: Sequence[int] | np.ndarray) -> pd.DataFrame:
    """Long table with one row per origin and horizon (optimiser columns only)."""

    origins = np.asarray(origins, dtype=np.int64)
    n, horizon = forecasts.shape
    if origins.size != n:
        raise ValueError("One forecast row per origin is required.")
    horizons = np.tile(np.arange(1, horizon + 1, dtype=np.int64), n)
    repeated_origins = np.repeat(origins, horizon)
    values = forecasts.reshape(-1)
    return pd.DataFrame({
        "scenario": trajectory.scenario,
        "seed": np.int64(trajectory.seed),
        "bs_id": trajectory.station,
        "user_id": np.int64(trajectory.user),
        "model": model,
        "checkpoint_id": np.repeat(np.asarray(checkpoint_ids, dtype=object), horizon),
        "checkpoint_cutoff_tti": np.repeat(np.asarray(cutoffs, dtype=np.int64), horizon),
        "origin_tti": repeated_origins,
        "target_tti": repeated_origins + horizons,
        "horizon": horizons,
        "forecast": values,
        "forecast_count": to_counts(values),
    })


def attach_observed(frame: pd.DataFrame, trajectories: Mapping[tuple, UserTrajectory]) -> pd.DataFrame:
    """Evaluation table: add the realised arrivals of each target TTI."""

    if frame["target_tti"].max() > config.VALIDATION_END_TTI:
        raise LeakageError("Evaluation would read test targets beyond TTI 4250.")
    observed = np.empty(len(frame), dtype=np.int64)
    keys = ["scenario", "seed", "bs_id", "user_id"]
    for key, rows in frame.groupby(keys, sort=False).indices.items():
        trajectory = trajectories[(key[0], int(key[1]), key[2], int(key[3]))]
        observed[rows] = trajectory.at(frame["target_tti"].to_numpy()[rows])
    result = frame.copy()
    result[OBSERVED_COLUMN] = observed
    return result


def validate_forecast_frame(frame: pd.DataFrame, horizon: int = config.FORECAST_HORIZON) -> None:
    """Structural checks shared by exports and the optimiser interface."""

    missing = [c for c in OPTIMISER_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing forecast columns: {missing}")
    if not np.array_equal(frame["target_tti"].to_numpy(), (frame["origin_tti"] + frame["horizon"]).to_numpy()):
        raise ValueError("target_tti must equal origin_tti + horizon.")
    if frame["horizon"].min() < 1 or frame["horizon"].max() > horizon:
        raise ValueError(f"horizon must lie in 1..{horizon}.")
    if np.any(frame["checkpoint_cutoff_tti"].to_numpy() > frame["origin_tti"].to_numpy()):
        raise LeakageError("A checkpoint was used before it became available.")
    if not np.all(np.isfinite(frame["forecast"].to_numpy(np.float64))):
        raise ValueError("Forecasts must be finite.")
    if not np.array_equal(frame["forecast_count"].to_numpy(), to_counts(frame["forecast"].to_numpy())):
        raise ValueError("forecast_count must equal max(0, rint(forecast)).")
    if frame["target_tti"].max() > config.VALIDATION_END_TTI:
        raise LeakageError("Forecast targets extend into the reserved test partition.")


_FORBIDDEN = ("observed", "actual", "truth", "realised", "realized", "y_true", "arrivals")


def optimiser_view(frame: pd.DataFrame) -> pd.DataFrame:
    """Forecast-only table for the optimiser: realised arrivals are removed."""

    view = frame.loc[:, list(OPTIMISER_COLUMNS)].copy()
    validate_forecast_frame(view, int(view["horizon"].max()))
    return view


class ForecastProvider:
    """Read-only access to the forecasts issued at a decision epoch.

    The provider refuses tables that contain realised arrivals, so a future
    rolling-horizon optimiser cannot receive future observations through it.
    """

    def __init__(self, frame: pd.DataFrame):
        forbidden = [c for c in frame.columns if any(word in c.lower() for word in _FORBIDDEN)]
        if forbidden:
            raise LeakageError(f"Optimiser input must not contain realised values: {forbidden}")
        validate_forecast_frame(frame, int(frame["horizon"].max()))
        self.horizon = int(frame["horizon"].max())
        self._index = frame.set_index(["scenario", "seed", "model", "bs_id", "origin_tti"]).sort_index()

    def forecasts_at(self, origin_tti: int, *, scenario: str, seed: int, model: str, bs_id: str,
                     users: Sequence[int] = config.USER_IDS) -> "ForecastBlock":
        try:
            block = self._index.loc[(scenario, seed, model, bs_id, origin_tti)]
        except KeyError as error:
            raise KeyError(f"No forecasts issued at origin {origin_tti} for {scenario}/{seed}/{model}/{bs_id}.") from error
        block = block.reset_index().sort_values(["user_id", "horizon"])
        if sorted(block["user_id"].unique()) != sorted(users):
            raise ValueError("Forecasts are not available for every requested user.")
        shape = (len(users), self.horizon)
        ordered = block.set_index(["user_id", "horizon"]).loc[[(u, h) for u in users for h in range(1, self.horizon + 1)]]
        return ForecastBlock(
            origin_tti=int(origin_tti), bs_id=bs_id, users=tuple(users),
            target_ttis=tuple(int(origin_tti + h) for h in range(1, self.horizon + 1)),
            mean=ordered["forecast"].to_numpy(np.float64).reshape(shape),
            counts=ordered["forecast_count"].to_numpy(np.int64).reshape(shape),
            checkpoint_ids=tuple(sorted(set(ordered["checkpoint_id"]))),
        )


@dataclass(frozen=True)
class ForecastBlock:
    origin_tti: int
    bs_id: str
    users: tuple[int, ...]
    target_ttis: tuple[int, ...]
    mean: np.ndarray     # (n_users, horizon) continuous forecasts
    counts: np.ndarray   # (n_users, horizon) non-negative integer forecasts
    checkpoint_ids: tuple[str, ...]


def verify_no_lookahead(forecast_fn: Callable[[UserTrajectory, np.ndarray], np.ndarray],
                        trajectory: UserTrajectory, origins: Iterable[int]) -> int:
    """Recompute forecasts on trajectories physically truncated at each origin.

    ``forecast_fn(trajectory, origins)`` must return an ``(n, H)`` array.
    Both calls use a single origin, so truncation is the only difference
    between them: float32 kernels may round differently for different batch
    sizes, and that numerical effect must not be mistaken for leakage. The
    comparison is exact. Raises :class:`LeakageError` if any forecast changes
    when every arrival after the origin is removed; returns the number of
    origins checked.
    """

    origins = [int(o) for o in origins]
    for origin in origins:
        single = np.asarray([origin], dtype=np.int64)
        full = forecast_fn(trajectory, single)
        truncated = forecast_fn(trajectory.truncated(origin), single)
        if not np.array_equal(truncated, full):
            raise LeakageError(f"Forecast at origin {origin} depends on arrivals after the origin.")
    return len(origins)


def batch_consistency(forecast_fn: Callable[[UserTrajectory, np.ndarray], np.ndarray],
                      trajectory: UserTrajectory, origins: Iterable[int]) -> dict[str, float]:
    """Compare batched forecasts with the same forecasts issued one origin at a time.

    A purely numerical diagnostic (not a leakage test): returns the largest
    absolute difference and the number of integer forecasts that differ.
    """

    origins = np.asarray([int(o) for o in origins], dtype=np.int64)
    batched = np.asarray(forecast_fn(trajectory, origins), dtype=np.float64)
    single = np.vstack([forecast_fn(trajectory, origins[i:i + 1]) for i in range(origins.size)])
    return {"max_abs_difference": float(np.abs(batched - single).max()),
            "integer_differences": int(np.count_nonzero(to_counts(batched) != to_counts(single)))}


# ---------------------------------------------------------------------------
# Historical one-step predictions (for the h = 1 consistency check)
# ---------------------------------------------------------------------------

_DRIFT_SOURCES = {"stationary": "gradual_gamma_drift/full/validation_forecasts.csv",
                  "gradual": "gradual_gamma_drift/full/validation_forecasts.csv",
                  "abrupt": "abrupt_gamma_drift/full/validation_forecasts.csv"}
_ADAPTIVE_SOURCES = {"gradual": "gradual_gamma_adaptation/full/adaptive_flower_predictions.csv",
                     "abrupt": "abrupt_gamma_adaptation/full/adaptive_flower_predictions.csv",
                     "stationary": "stationary_gamma_adaptation/full/adaptive_flower_predictions.csv"}


def historical_one_step(scenario: str, root: Path | None = None) -> pd.DataFrame:
    """Stored one-step integer predictions keyed by seed, station, user and target TTI."""

    results = (root or config.PROJECT_ROOT) / "results"
    drift = pd.read_csv(results / _DRIFT_SOURCES[scenario])
    drift = drift[drift["mode"] == scenario].rename(columns={
        "station": "bs_id", "user": "user_id", "TTI": "target_tti",
        "Flower FedAvg MLP_frozen": "mlp_fedavg_frozen", "Flower FedAvg RIDGE_frozen": "ridge_fedavg_frozen",
        "INGARCH_linear_frozen": "ingarch_linear_frozen", "INGARCH_nonlinear_frozen": "ingarch_nonlinear_frozen",
    })
    keep = ["seed", "bs_id", "user_id", "target_tti", "observed", "mlp_fedavg_frozen", "ridge_fedavg_frozen",
            "ingarch_linear_frozen", "ingarch_nonlinear_frozen", "persistence"]
    table = drift[keep]
    adaptive = pd.read_csv(results / _ADAPTIVE_SOURCES[scenario]).rename(
        columns={"station": "bs_id", "user": "user_id", "TTI": "target_tti"})
    for model in ("mlp", "ridge"):
        part = adaptive[adaptive["model"] == model][["seed", "bs_id", "user_id", "target_tti", "adaptive_prediction"]]
        table = table.merge(part.rename(columns={"adaptive_prediction": f"{model}_fedavg_updated"}),
                            on=["seed", "bs_id", "user_id", "target_tti"], how="left", validate="one_to_one")
    if scenario == "stationary":
        stats = pd.read_csv(results / "statistical_vs_flower/validation_predictions.csv")
        stats = stats[stats["scenario"] == "linear"].rename(
            columns={"station": "bs_id", "user": "user_id", "TTI": "target_tti"})
        table = table.merge(stats[["seed", "bs_id", "user_id", "target_tti", "historical_mean"]],
                            on=["seed", "bs_id", "user_id", "target_tti"], how="left", validate="one_to_one")
    return table.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Experiment orchestration (notebook 17)
# ---------------------------------------------------------------------------


@dataclass
class MultistepRun:
    """Outputs of :func:`run_multistep`."""

    forecasts: pd.DataFrame         # optimiser columns only (no realised arrivals)
    ingarch_medians: pd.DataFrame   # one-step Poisson medians (h = 1 consistency check only)
    diagnostics: pd.DataFrame       # per scenario, seed and model
    checkpoints: pd.DataFrame       # every checkpoint used, with SHA-256 and cutoff


def run_multistep(trajectories: Mapping[tuple, UserTrajectory], *, scenarios: Sequence[str],
                  seeds: Sequence[int], origins: np.ndarray, horizon: int = config.FORECAST_HORIZON,
                  specs: Sequence[ModelSpec] = STANDARD_SPECS, backend: str = "auto",
                  root: Path | None = None) -> MultistepRun:
    """Issue ``horizon``-step forecasts for every scenario, seed, user and model.

    Frozen Flower models use the 30-round gamma = 0 checkpoint; updated models
    follow the lineage of the adaptation experiment that belongs to the
    scenario (14b gradual, 15b abrupt, 16 stationary). At every origin the
    latest checkpoint whose cutoff is not later than the origin is used.
    """

    from fl_downlink import checkpoints as ck

    root = root or config.PROJECT_ROOT
    window = int(config.flower_app_config(root)["window-size"])
    origins = np.asarray(origins, dtype=np.int64)
    tables, medians, diagnostics, used = [], [], [], {}
    predictors: dict[Path, object] = {}

    def load(record):
        if record.path not in predictors:
            predictors[record.path] = ck.build_predictor(record.model, ck.read_checkpoint_arrays(record.path),
                                                         backend=backend)
        used[record.checkpoint_id] = record
        return predictors[record.path]

    for scenario in scenarios:
        for seed in seeds:
            schedules = {}
            for model in config.FEDERATED_MODELS:
                schedules[(model, "frozen")] = ck.CheckpointSchedule([ck.frozen_checkpoint(seed, model, root)])
                schedules[(model, "updated")] = ck.lineage_schedule(scenario, seed, model, root)
            counters: dict[str, dict[str, int]] = {}
            for station in config.STATION_IDS:
                for user in config.USER_IDS:
                    trajectory = trajectories[(scenario, seed, station, user)]
                    digest = training_digest(trajectory.training_counts)
                    for spec in specs:
                        stats = counters.setdefault(spec.name, {"negative_forecasts": 0, "clipped_feedback": 0})
                        if spec.family in ("mlp", "ridge"):
                            schedule = schedules[(spec.family, spec.condition)]
                            values, index, clipped = window_model_forecasts(trajectory, schedule, origins, horizon,
                                                                            load, window)
                            records = [schedule.records[i] for i in index]
                            ids = [r.checkpoint_id for r in records]
                            cutoffs = [r.cutoff_tti for r in records]
                            stats["clipped_feedback"] += clipped
                        elif spec.family in ("ingarch_linear", "ingarch_nonlinear"):
                            params = load_ingarch_parameters(seed, station, user, spec.family,
                                                             expected_train_digest=digest, root=root)
                            values, median = ingarch_forecasts(trajectory, params, origins, horizon)
                            kind = spec.family.split("_")[1]
                            ids = [f"exp13-fit/seed{seed}/{station}/user{user}/{kind}"] * origins.size
                            cutoffs = [config.TRAIN_END_TTI] * origins.size
                            medians.append(pd.DataFrame({
                                "scenario": scenario, "seed": seed, "bs_id": station, "user_id": user,
                                "model": spec.name, "origin_tti": origins, "target_tti": origins + 1,
                                "poisson_median": median}))
                        elif spec.family == "persistence":
                            values = persistence_forecasts(trajectory, origins, horizon)
                            ids, cutoffs = ["none"] * origins.size, origins.tolist()
                        else:
                            values = historical_mean_forecasts(trajectory, origins, horizon)
                            ids = [f"training-mean/seed{seed}/{station}/user{user}"] * origins.size
                            cutoffs = [config.TRAIN_END_TTI] * origins.size
                        stats["negative_forecasts"] += int(np.count_nonzero(values < 0))
                        tables.append(forecast_table(trajectory, spec.name, origins, values, ids, cutoffs))
            for name, stats in counters.items():
                diagnostics.append({"scenario": scenario, "seed": seed, "model": name, **stats})
    from fl_downlink.checkpoints import predictor_backend

    backends = sorted({predictor_backend(p) for p in predictors.values()})
    checkpoints = pd.DataFrame([{"checkpoint_id": r.checkpoint_id, "experiment": r.experiment, "condition": r.condition,
                                 "seed": r.seed, "model": r.model, "cutoff_tti": r.cutoff_tti, "sha256": r.sha256,
                                 "path": r.path.relative_to(root).as_posix()} for r in used.values()])
    frame = pd.concat(tables, ignore_index=True)
    validate_forecast_frame(frame, horizon)
    diag = pd.DataFrame(diagnostics)
    diag["predictor_backends"] = ", ".join(backends)
    return MultistepRun(frame, pd.concat(medians, ignore_index=True) if medians else pd.DataFrame(), diag,
                        checkpoints.sort_values(["seed", "model", "cutoff_tti"]).drop_duplicates().reset_index(drop=True))


def h1_consistency(run: MultistepRun, scenarios: Sequence[str], root: Path | None = None) -> pd.DataFrame:
    """Compare h = 1 integer forecasts with the stored historical one-step predictions."""

    rows = []
    keys = ["seed", "bs_id", "user_id", "target_tti"]
    for scenario in scenarios:
        reference = historical_one_step(scenario, root)
        h1 = run.forecasts[(run.forecasts.scenario == scenario) & (run.forecasts.horizon == 1)]
        for model, part in h1.groupby("model"):
            if model.startswith("ingarch"):
                part = run.ingarch_medians[(run.ingarch_medians.scenario == scenario)
                                           & (run.ingarch_medians.model == model)].rename(
                    columns={"poisson_median": "forecast_count"})
            if model not in reference.columns:
                continue
            merged = part[keys + ["forecast_count"]].merge(reference[keys + [model]], on=keys, how="inner",
                                                           validate="one_to_one")
            rows.append({"scenario": scenario, "model": model,
                         "criterion": "Poisson median" if model.startswith("ingarch") else "max(0, rint(forecast))",
                         "compared": len(merged), "mismatches": int((merged["forecast_count"] != merged[model]).sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Evaluation artefacts
# ---------------------------------------------------------------------------

OBSERVED_KEYS: tuple[str, ...] = ("scenario", "seed", "bs_id", "user_id", "target_tti")


def observed_table(trajectories: Mapping[tuple, UserTrajectory], first_tti: int = config.FIRST_VALIDATION_TTI,
                   last_tti: int = config.VALIDATION_END_TTI) -> pd.DataFrame:
    """Realised arrivals keyed by scenario, seed, station, user and TTI (evaluation only)."""

    if last_tti > config.VALIDATION_END_TTI:
        raise LeakageError("The evaluation table must not contain test targets.")
    ttis = np.arange(first_tti, last_tti + 1, dtype=np.int64)
    frames = [pd.DataFrame({"scenario": t.scenario, "seed": np.int64(t.seed), "bs_id": t.station,
                            "user_id": np.int64(t.user), "target_tti": ttis, OBSERVED_COLUMN: t.at(ttis)})
              for t in trajectories.values()]
    return pd.concat(frames, ignore_index=True)


def join_observed(forecasts: pd.DataFrame, observed: pd.DataFrame) -> pd.DataFrame:
    """Evaluation table (all ``EVALUATION_COLUMNS``) from optimiser forecasts and realised arrivals."""

    merged = forecasts.merge(observed[list(OBSERVED_KEYS) + [OBSERVED_COLUMN]], on=list(OBSERVED_KEYS),
                             how="left", validate="many_to_one")
    if merged[OBSERVED_COLUMN].isna().any():
        raise ValueError("Some forecast targets have no realised arrival in the evaluation table.")
    merged[OBSERVED_COLUMN] = merged[OBSERVED_COLUMN].astype(np.int64)
    return merged[list(EVALUATION_COLUMNS)]


def load_evaluation_table(scenario: str, directory: Path | None = None) -> pd.DataFrame:
    """Rebuild the evaluation table of notebook 17 from its two exported artefacts."""

    directory = directory or config.MULTI_STEP_RESULTS
    forecasts = pd.read_csv(directory / f"optimiser_forecasts_{scenario}.csv.gz")
    observed = pd.read_csv(directory / "evaluation_observed_arrivals.csv.gz")
    return join_observed(forecasts, observed[observed["scenario"] == scenario])

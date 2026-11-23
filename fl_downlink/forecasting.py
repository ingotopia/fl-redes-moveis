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
    Raises :class:`LeakageError` if any forecast changes when every arrival
    after the origin is removed; returns the number of origins checked.
    """

    origins = [int(o) for o in origins]
    full = forecast_fn(trajectory, np.asarray(origins, dtype=np.int64))
    for row, origin in enumerate(origins):
        truncated = forecast_fn(trajectory.truncated(origin), np.asarray([origin], dtype=np.int64))
        if not np.allclose(truncated[0], full[row], rtol=0.0, atol=1e-12):
            raise LeakageError(f"Forecast at origin {origin} depends on arrivals after the origin.")
    return len(origins)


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

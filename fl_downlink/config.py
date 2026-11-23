"""Central configuration: project paths, experimental constants and conventions.

Single sources of truth
-----------------------
* Model and training hyperparameters of the Flower application are read from
  ``[tool.flwr.app.config]`` in ``pyproject.toml`` (never copied by hand).
* Synthetic traffic parameters are imported from the frozen generator module
  ``pytorchexample.data.dataset`` (``DEFAULT_STATIONS``).
* Everything else that the historical notebooks defined locally and that the
  new notebooks reuse (seeds, chronological split points, adaptation windows,
  drift schedules) is defined once here.

Time convention
---------------
TTIs are 1-based integer labels, exactly as ``DataSplit.tti_indices`` in the
frozen dataset module. ``A[t]`` is the number of packets that arrive for a user
in TTI ``t``. A forecast *origin* ``t`` means that arrivals up to and including
TTI ``t`` have been observed; the ``h``-step forecast targets TTI ``t + h``.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from pytorchexample.data.dataset import DEFAULT_STATIONS

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


def find_project_root(start: Path | None = None) -> Path:
    """Return the repository root (folder holding ``pyproject.toml`` and ``pytorchexample/``)."""

    candidates: list[Path] = [Path(__file__).resolve().parents[1]]
    origin = (start or Path.cwd()).resolve()
    candidates.extend([origin, *origin.parents])
    for folder in candidates:
        if (folder / "pyproject.toml").is_file() and (folder / "pytorchexample" / "task.py").is_file():
            return folder
    raise FileNotFoundError("Could not locate the fl-redes-moveis project root.")


PROJECT_ROOT = find_project_root()
RESULTS_ROOT = PROJECT_ROOT / "results"
NOTEBOOKS_ROOT = PROJECT_ROOT / "notebooks"
FIGURES_ROOT = PROJECT_ROOT / "figures"
PROVENANCE_ROOT = PROJECT_ROOT / "provenance"

# New Stage I completion outputs (kept apart from historical result folders).
MULTI_STEP_RESULTS = RESULTS_ROOT / "multi_step_forecasting"
BUFFER_RESULTS = RESULTS_ROOT / "buffer_simulation"
AUDIT_RESULTS = RESULTS_ROOT / "stage1_audit"


@lru_cache(maxsize=4)
def _read_app_config(pyproject: Path) -> Mapping[str, object]:
    with pyproject.open("rb") as stream:
        data = tomllib.load(stream)
    try:
        section = data["tool"]["flwr"]["app"]["config"]
    except KeyError as error:  # pragma: no cover - defensive
        raise KeyError("pyproject.toml has no [tool.flwr.app.config] section.") from error
    return MappingProxyType(dict(section))


def flower_app_config(root: Path | None = None) -> Mapping[str, object]:
    """Read-only view of ``[tool.flwr.app.config]`` (the Flower run configuration)."""

    return _read_app_config((root or PROJECT_ROOT) / "pyproject.toml")


# ---------------------------------------------------------------------------
# Synthetic network layout
# ---------------------------------------------------------------------------

STATION_IDS: tuple[str, ...] = tuple(DEFAULT_STATIONS)
USERS_PER_STATION = 3
USER_IDS: tuple[int, ...] = tuple(range(1, USERS_PER_STATION + 1))
DATASET_SEEDS: tuple[int, ...] = (7, 42, 123, 202, 777)
FEDERATED_MODELS: tuple[str, ...] = ("ridge", "mlp")

# ---------------------------------------------------------------------------
# Chronological splits (identical arithmetic to pytorchexample.data.dataset)
# ---------------------------------------------------------------------------

N_TTIS = 5000
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15
BURN_IN = 200
TRAIN_END_TTI = int(N_TTIS * TRAIN_FRACTION)  # last training target: 3500
VALIDATION_END_TTI = int(N_TTIS * (TRAIN_FRACTION + VALIDATION_FRACTION))  # 4250
FIRST_VALIDATION_TTI = TRAIN_END_TTI + 1  # 3501
TEST_FIRST_TTI = VALIDATION_END_TTI + 1  # 4251 (never read by this package)

# ---------------------------------------------------------------------------
# Drift and adaptation protocol (notebooks 14-16)
# ---------------------------------------------------------------------------

ADAPTATION_WINDOW_TTIS = 150
N_ADAPTATION_WINDOWS = 5
ABRUPT_CHANGE_TTI = 3876  # first TTI with gamma = 1 in the abrupt scenario
SCENARIOS: tuple[str, ...] = ("stationary", "gradual", "abrupt")


def adaptation_window(tti: int) -> int:
    """Validation window (1-5) that contains a target TTI."""

    if not FIRST_VALIDATION_TTI <= tti <= VALIDATION_END_TTI:
        raise ValueError(f"TTI {tti} is outside the validation period.")
    return (tti - FIRST_VALIDATION_TTI) // ADAPTATION_WINDOW_TTIS + 1


def window_cutoff_tti(window: int) -> int:
    """Last TTI observed when the update *after* ``window`` is trained (3650, 3800, ...)."""

    if not 0 <= window <= N_ADAPTATION_WINDOWS:
        raise ValueError("window must be between 0 and 5.")
    return TRAIN_END_TTI + ADAPTATION_WINDOW_TTIS * window


def gamma_schedule(scenario: str, tti: int) -> float:
    """True nonlinearity coefficient of the generator (reference only, never a model input)."""

    if scenario == "stationary" or tti <= TRAIN_END_TTI:
        return 0.0
    if scenario == "gradual":
        return (min(tti, VALIDATION_END_TTI) - FIRST_VALIDATION_TTI) / (VALIDATION_END_TTI - FIRST_VALIDATION_TTI)
    if scenario == "abrupt":
        return 1.0 if tti >= ABRUPT_CHANGE_TTI else 0.0
    raise ValueError(f"Unknown scenario: {scenario!r}")


# ---------------------------------------------------------------------------
# Multi-step forecasting defaults (notebook 17)
# ---------------------------------------------------------------------------

FORECAST_HORIZON = 3
#: First origin for which every horizon target lies in validation and every
#: checkpoint trained up to TTI 3500 is already available.
FIRST_FORECAST_ORIGIN = TRAIN_END_TTI
#: Last origin whose three-step targets stay inside validation (no test targets).
LAST_FORECAST_ORIGIN = VALIDATION_END_TTI - FORECAST_HORIZON


@dataclass(frozen=True)
class AdaptationExperiment:
    """Location of one historical warm-start adaptation experiment."""

    label: str
    scenario: str
    root: Path
    lineage_csv: Path
    update_windows: tuple[int, ...]


ADAPTATION_EXPERIMENTS: Mapping[str, AdaptationExperiment] = MappingProxyType({
    "gradual": AdaptationExperiment(
        label="14b", scenario="gradual",
        root=RESULTS_ROOT / "gradual_gamma_adaptation",
        lineage_csv=RESULTS_ROOT / "gradual_gamma_adaptation" / "full" / "checkpoint_lineage.csv",
        update_windows=(1, 2, 3, 4),
    ),
    "abrupt": AdaptationExperiment(
        label="15b", scenario="abrupt",
        root=RESULTS_ROOT / "abrupt_gamma_adaptation",
        lineage_csv=RESULTS_ROOT / "abrupt_gamma_adaptation" / "full" / "checkpoint_lineage.csv",
        update_windows=(1, 2, 3, 4),
    ),
    "stationary": AdaptationExperiment(
        label="16", scenario="stationary",
        root=RESULTS_ROOT / "stationary_gamma_adaptation",
        lineage_csv=RESULTS_ROOT / "stationary_gamma_adaptation" / "full" / "checkpoint_lineage.csv",
        update_windows=(3, 4),  # windows 1-2 reuse the shared 15b prefix
    ),
})

#: Thirty-round gamma = 0 Flower checkpoints (Experiment 10, linear generator).
FROZEN_CHECKPOINT_TEMPLATE = "flower_nonlinear/runs/linear_{model}_seed{seed}_r30_e3_g0.9/global_model.npz"

#: Training-only INGARCH fits cached by Experiment 13 (gamma = 0 training data).
INGARCH_FIT_TEMPLATE = "gamma_sensitivity/fit_cache/g0_seed{seed}_{station}_user{user}_{family}.json"

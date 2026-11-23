"""The multi-step engine reproduces every stored historical one-step prediction at h = 1."""

from __future__ import annotations

import numpy as np
import pytest

from fl_downlink import checkpoints as ck
from fl_downlink import config, series
from fl_downlink import forecasting as fc

pytestmark = pytest.mark.integration

ORIGINS = np.arange(config.TRAIN_END_TTI, config.VALIDATION_END_TTI)  # all 750 one-step targets


def _compare(seed, scenario, backend):
    trajectories = series.build_trajectories([scenario], [seed])
    reference = fc.historical_one_step(scenario)
    reference = reference[reference["seed"] == seed].set_index(["bs_id", "user_id", "target_tti"]).sort_index()
    schedules = {(cond, m): ck.CheckpointSchedule([ck.frozen_checkpoint(seed, m)]) if cond == "frozen"
                 else ck.lineage_schedule(scenario, seed, m)
                 for cond in ("frozen", "updated") for m in config.FEDERATED_MODELS}
    cache = {}

    def load(record):
        if record.path not in cache:
            cache[record.path] = ck.build_predictor(record.model, ck.read_checkpoint_arrays(record.path), backend=backend)
        return cache[record.path]

    mismatches = {}
    for (scenario_, seed_, station, user), trajectory in trajectories.items():
        expected = reference.loc[(station, user)].loc[ORIGINS + 1]
        for (condition, model), schedule in schedules.items():
            forecasts, _, _ = fc.window_model_forecasts(trajectory, schedule, ORIGINS, 1, load, 5)
            column = f"{model}_fedavg_{condition}"
            bad = int(np.sum(fc.to_counts(forecasts[:, 0]) != expected[column].to_numpy()))
            mismatches[column] = mismatches.get(column, 0) + bad
        for family in ("ingarch_linear", "ingarch_nonlinear"):
            params = fc.load_ingarch_parameters(seed, station, user, family,
                                                expected_train_digest=series.training_digest(trajectory.training_counts))
            _, medians = fc.ingarch_forecasts(trajectory, params, ORIGINS, 1)
            column = f"{family}_frozen"
            mismatches[column] = mismatches.get(column, 0) + int(np.sum(medians != expected[column].to_numpy()))
        persistence = fc.to_counts(fc.persistence_forecasts(trajectory, ORIGINS, 1)[:, 0])
        mismatches["persistence"] = mismatches.get("persistence", 0) + int(
            np.sum(persistence != expected["persistence"].to_numpy()))
        if scenario == "stationary":
            mean = fc.to_counts(fc.historical_mean_forecasts(trajectory, ORIGINS, 1)[:, 0])
            mismatches["historical_mean"] = mismatches.get("historical_mean", 0) + int(
                np.sum(mean != expected["historical_mean"].to_numpy()))
    return mismatches


@pytest.mark.parametrize("scenario", config.SCENARIOS)
@pytest.mark.parametrize("seed", config.DATASET_SEEDS)
def test_h1_forecasts_equal_historical_predictions(seed, scenario):
    mismatches = _compare(seed, scenario, backend="auto")
    assert all(count == 0 for count in mismatches.values()), mismatches


@pytest.mark.requires_torch
@pytest.mark.parametrize("scenario", config.SCENARIOS)
def test_h1_forecasts_with_the_frozen_pytorch_models(scenario):
    mismatches = _compare(42, scenario, backend="torch")
    assert all(count == 0 for count in mismatches.values()), mismatches

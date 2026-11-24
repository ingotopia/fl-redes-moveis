"""Integration checks on the exports of notebook 19 (``results/milp_formulation``).

The stored examples are recomputed with ``fl_downlink.milp``; no solver is needed.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from fl_downlink import config
from fl_downlink import milp as m
from fl_downlink.provenance import sha256_file

pytestmark = pytest.mark.integration
DIRECTORY = config.RESULTS_ROOT / "milp_formulation"


@pytest.fixture(scope="module")
def manifest() -> dict:
    path = DIRECTORY / "manifest.json"
    if not path.is_file():
        pytest.skip("Notebook 19 has not been executed (no manifest.json).")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def examples(manifest) -> dict:
    return json.loads((DIRECTORY / "examples.json").read_text(encoding="utf-8"))


def _instance(spec: dict) -> m.PlanningInstance:
    return m.PlanningInstance(queue=spec["Q"], buffer_capacity=spec["B"], capacity=spec["C"], arrivals=spec["F"])


def test_manifest_hashes_match_the_files(manifest):
    assert manifest["cplex_used"] is False
    for name, info in manifest["files"].items():
        assert sha256_file(DIRECTORY / name) == info["sha256"], name


def test_recorded_validations_found_no_discrepancy(manifest):
    linearisation = pd.read_csv(DIRECTORY / "linearisation_check.csv")
    assert (linearisation["mismatches with tail drop"] == 0).all() and linearisation["feasible points"].gt(0).all()
    assert pd.read_csv(DIRECTORY / "simulator_consistency.csv").result.iloc[0] == "0 mismatching steps"
    assert pd.read_csv(DIRECTORY / "weight_check.csv").same_optimal_set.all()
    if manifest["highs_available"]:
        highs = pd.read_csv(DIRECTORY / "highs_crosscheck.csv")
        assert (highs.status == 0).all() and highs[["D_gap", "S_gap"]].max().max() < 1e-6


def test_stored_examples_are_reproduced(examples):
    hand = examples["hand_example"]
    result = m.solve_by_enumeration(_instance(hand["instance"]))
    assert list(result.best_value) == hand["optimum"]
    assert sorted(list(map(int, p[:, 0])) for p in result.optimal_plans) == hand["optimal_first_decisions"]
    relaxed = examples["relaxed_counterexample"]
    assert list(m.solve_by_enumeration(_instance(relaxed["instance"])).best_value) == relaxed["exact_optimum"]
    weights = examples["equal_weights_counterexample"]
    instance = _instance(weights["instance"])
    assert list(m.solve_by_enumeration(instance).best_value) == weights["lexicographic_optimum"]
    assert m.sufficient_drop_weight(instance) == weights["sufficient_drop_weight"]
    plan = m.rollout(instance, np.asarray(weights["equal_weights_plan"]))
    assert [plan.total_drops, plan.total_queue] == weights["equal_weights_D_S"]
    horizon = examples["horizon_example"]
    three = m.solve_by_enumeration(_instance(horizon["instance"]))
    assert list(three.best_value) == horizon["H3_optimum"]
    assert list(map(int, three.optimal_plans[0][:, 0])) == horizon["H3_first_decision"]


def test_real_epoch_instance_is_consistent(examples):
    real = examples["real_epoch"]
    instance = m.PlanningInstance(queue=real["queue"], buffer_capacity=real["buffers"],
                                  capacity=[real["capacity"]] * len(real["target_ttis"]),
                                  arrivals=real["forecast_counts"], origin_tti=real["origin_tti"])
    assert list(instance.target_ttis) == real["target_ttis"]
    assert m.build_linear_model(instance).summary() == real["model_summary"]
    assert np.all(np.asarray(real["queue"]) <= np.asarray(real["buffers"]))
    assert np.allclose(np.rint(np.maximum(0, real["forecast_mean"])), real["forecast_counts"])

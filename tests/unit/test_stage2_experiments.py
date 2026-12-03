"""Solver protocol, metrics and physical-consistency checks of the notebook 20 experiments.

The physical checks requested for the scenarios are tested here on small
instances solved with HiGHS (CPLEX is the main solver; the same code paths run
with it in WSL2): packet and energy conservation, activation of the buffer and
battery constraints, and the response of the optimum to more harvest, better
channels, a larger battery and smaller packets.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from fl_downlink import ofdma_milp as om
from fl_downlink import ofdma_parameters as op
from fl_downlink import stage2_experiments as ex
from fl_downlink import stage2_scenario as sc

HIGHS = ex.SolverProtocol(solver="highs", time_limit_s=60.0, label="unit test")


@pytest.fixture(scope="module")
def params():
    return sc.load_parameters()


def tiny(**overrides) -> om.Eq40Instance:
    values = {
        "tau_s": 1e-3, "rates_bps": [100_000.0, 300_000.0], "snr_thresholds": [1.0, 4.0],
        "gains": np.full((3, 2, 2), 1e-9), "noise_power_w": 1e-15, "harvest_j": [4e-9, 0.0, 4e-9],
        "battery_capacity_j": 8e-9, "initial_battery_j": 0.0, "packet_size_bits": 100.0,
        "arrivals": [[1, 2], [2, 1], [1, 1]], "buffer_capacity": [2, 2], "initial_queue": [0, 0],
    }
    values.update(overrides)
    return om.Eq40Instance(**values)


def optimum(instance) -> float:
    record = ex.solve(instance, HIGHS, isolate=False)
    assert record.status == "optimal"
    return record.objective


# ---------------------------------------------------------------------------
# Solver protocol
# ---------------------------------------------------------------------------


def test_cplex_protocol_from_configuration(params):
    test = ex.protocol_from_config(params, "cplex", level="test")
    offline = ex.protocol_from_config(params, "cplex", level="offline")
    assert (test.threads, test.mip_rel_gap, test.mip_abs_gap, test.deterministic) == (1, 0.0, 0.0, True)
    assert test.time_limit_s == 60.0 and offline.time_limit_s == 300.0
    assert test.seed == params.data["solver_protocol"]["cplex"]["randomseed"]
    options = test.solver_options()
    assert options == {"time_limit_s": 60.0, "mip_rel_gap": 0.0, "mip_abs_gap": 0.0, "threads": 1,
                       "deterministic": True, "seed": test.seed}


def test_highs_protocol_keeps_only_supported_options(params):
    protocol = ex.protocol_from_config(params, "highs", level="test")
    assert protocol.solver_options() == {"time_limit_s": 60.0, "mip_rel_gap": 0.0}
    with pytest.raises(ValueError):
        ex.protocol_from_config(params, "gurobi", level="test")
    with pytest.raises(ValueError):
        ex.protocol_from_config(params, "cplex", level="forever")


def test_available_solver_falls_back_to_highs_without_cplex(monkeypatch):
    monkeypatch.setattr(ex, "cplex_available", lambda: False)
    assert ex.available_solver("auto") == "highs"
    with pytest.raises(RuntimeError, match="CPLEX"):
        ex.available_solver("cplex")


def test_isolated_solve_matches_the_in_process_solve():
    instance = tiny()
    inline = ex.solve(instance, HIGHS, isolate=False)
    isolated = ex.solve(instance, HIGHS, isolate=True)
    assert isolated.status == inline.status == "optimal"
    assert isolated.objective == pytest.approx(inline.objective)
    assert isolated.peak_rss_mb is not None and isolated.peak_rss_mb > 0
    assert isolated.extra["isolated_process"] is True
    assert om.verify_solution(instance, isolated.solution).ok


# ---------------------------------------------------------------------------
# Conservation and canonical energy accounting
# ---------------------------------------------------------------------------


def test_metrics_conserve_packets_and_energy():
    instance = tiny()
    record = ex.solve(instance, HIGHS, isolate=False)
    row = ex.run_metrics(instance, record)
    assert row["verification_ok"] is True
    assert row["packet_balance_residual"] == 0
    assert abs(row["energy_balance_residual_j"]) <= 1e-6 * instance.battery_capacity_j
    offered = int(instance.arrivals.sum())
    initial = int(instance.initial_queue.sum())
    assert row["served_packets"] + row["drops"] + row["final_queue_total"] == offered + initial
    assert row["served_bits"] == row["served_packets"] * instance.packet_size_bits
    assert row["energy_not_stored_min_j"] <= row["energy_not_stored_solver_j"] + 1e-15


def test_canonical_energy_stores_all_harvest_that_fits():
    instance = tiny(harvest_j=[6e-9, 6e-9, 6e-9], battery_capacity_j=8e-9)
    plan = om.derive_states(instance, np.zeros((3, 2, 2, 2)), np.zeros((3, 2)), omega=[6e-9, 6e-9, 6e-9])
    canonical = ex.canonical_energy(instance, plan)
    np.testing.assert_allclose(canonical["omega"], [0.0, 4e-9, 6e-9])
    np.testing.assert_allclose(canonical["b"], [6e-9, 8e-9, 8e-9])
    assert canonical["omega"].sum() <= plan.omega.sum()


def test_activation_detects_buffer_overflow():
    instance = tiny(arrivals=[[5, 5], [5, 5], [5, 5]])
    record = ex.solve(instance, HIGHS, isolate=False)
    row = ex.run_metrics(instance, record)
    assert row["overflow_events"] > 0 and row["drops"] > 0
    assert row["buffer_full_events"] >= 0


def test_activation_detects_an_energy_limited_horizon():
    instance = tiny(harvest_j=[0.0, 0.0, 0.0])
    record = ex.solve(instance, HIGHS, isolate=False)
    row = ex.run_metrics(instance, record)
    assert row["served_packets"] == 0 and row["energy_used_j"] == 0.0
    assert row["ttis_energy_limited"] == instance.T


def test_leftover_energy_below_the_cheapest_extra_packet_is_energy_limited():
    # One packet costs 1e-9 J at MCS 1 and 1.5e-9 J arrive per TTI. TTI 1: one packet, 0.5e-9 J left, the free
    # RB cannot be paid for (energy). TTI 2: 2e-9 J pay for two packets on both RBs and one still waits (RB).
    # TTI 3: as TTI 1.
    instance = tiny(harvest_j=[1.5e-9, 1.5e-9, 1.5e-9], arrivals=[[2, 0], [2, 0], [2, 0]], buffer_capacity=[6, 6])
    record = ex.solve(instance, HIGHS, isolate=False)
    canonical = ex.canonical_energy(instance, record.solution)
    assert list(ex.binding_resource(instance, record.solution.rounded(), canonical["b"])) == ["energy", "rb", "energy"]
    row = ex.run_metrics(instance, record)
    assert (row["ttis_energy_limited"], row["ttis_rb_limited"]) == (2, 1)
    assert row["ttis_battery_below_1pct"] == 1  # only TTI 2 empties the battery, yet energy binds in TTIs 1 and 3


def test_resource_blocks_can_be_the_binding_resource():
    # One RB carries at most three packets (MCS 2, 4e-9 J); five arrive per TTI and energy is plentiful.
    instance = tiny(gains=np.full((3, 1, 1), 1e-9), arrivals=[[5], [5], [5]], buffer_capacity=[9],
                    initial_queue=[0], harvest_j=[8e-9, 8e-9, 8e-9])
    record = ex.solve(instance, HIGHS, isolate=False)
    row = ex.run_metrics(instance, record)
    assert row["ttis_rb_limited"] == instance.T and row["ttis_energy_limited"] == 0


def test_battery_saturation_is_counted():
    instance = tiny(arrivals=[[0, 0], [0, 0], [0, 0]], harvest_j=[6e-9, 6e-9, 6e-9])
    record = ex.solve(instance, HIGHS, isolate=False)
    row = ex.run_metrics(instance, record)
    assert row["ttis_battery_saturated"] >= 1
    assert row["energy_not_stored_min_j"] == pytest.approx(10e-9)


# ---------------------------------------------------------------------------
# Response of the optimum to channel, harvest, battery and packet size
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(6))
def test_optimum_never_worsens_with_more_resources(seed):
    rng = np.random.default_rng(500 + seed)
    instance = op.random_tiny_fixture(rng, T=2, N=2, J=2, M=2)
    base = optimum(instance)
    assert optimum(sc.perturbed(instance, harvest=2.0)) <= base + 1e-9
    assert optimum(sc.perturbed(instance, gains=2.0)) <= base + 1e-9
    assert optimum(sc.perturbed(instance, battery=2.0)) <= base + 1e-9
    assert optimum(sc.perturbed(instance, packet=0.5)) <= base + 1e-9


def test_scarcer_harvest_can_strictly_increase_drops():
    instance = tiny()
    assert optimum(sc.perturbed(instance, harvest=0.0)) > optimum(instance)


def test_perturbed_keeps_everything_else():
    instance = tiny()
    changed = sc.perturbed(instance, gains=3.0)
    np.testing.assert_allclose(changed.gains, 3 * instance.gains)
    np.testing.assert_array_equal(changed.arrivals, instance.arrivals)
    assert changed.battery_capacity_j == instance.battery_capacity_j
    with pytest.raises(ValueError):
        sc.perturbed(instance, harvest=-1.0)


# ---------------------------------------------------------------------------
# Runs and records
# ---------------------------------------------------------------------------


def test_run_case_records_every_requested_field(params, tmp_path):
    case = sc.ScenarioSpec(seed=42, station="BS1", start_tti=2001, T=2)
    result = ex.run_case(params, case, HIGHS, out_dir=tmp_path, isolate=False, label="unit")
    row = result["row"]
    for field in ex.REQUIRED_ROW_FIELDS:
        assert field in row, field
    assert row["status"] == "optimal" and row["verification_ok"] is True
    assert row["config_digest"] == params.digest and row["partition"] == "exploration"
    trajectory = json.loads((tmp_path / "trajectories" / f"{row['run_id']}.json").read_text())
    assert len(trajectory["battery"]) == 2 and len(trajectory["users"]) == 2 * 3


def test_unservable_users_are_labelled_so_that_csv_readers_keep_them_as_text():
    instance = tiny(gains=np.stack([np.full((3, 2), 1e-9), np.full((3, 2), 1e-30)], axis=2))
    record = ex.solve(instance, HIGHS, isolate=False)
    row = ex.run_metrics(instance, record, presolve=sc.presolve_checks(instance))
    assert row["users_never_servable"] == "u2"


def test_run_grid_writes_table_and_manifest(params, tmp_path):
    cases = [sc.ScenarioSpec(seed=42, station="BS1", start_tti=2001, T=2),
             sc.ScenarioSpec(seed=42, station="BS1", start_tti=2001, T=2, harvest_profile="constant")]
    table = ex.run_grid(params, cases, HIGHS, tmp_path, part="B", isolate=False)
    assert isinstance(table, pd.DataFrame) and len(table) == 2
    stored = pd.read_csv(tmp_path / "runs.csv")
    assert list(stored["harvest_profile"]) == ["iid_uniform", "constant"]
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["config"]["digest"] == params.digest
    assert manifest["config"]["status"] == params.status
    assert manifest["solver_protocol"]["solver"] == "highs"
    assert manifest["part"] == "B" and manifest["n_runs"] == 2
    assert "python" in manifest["environment"]


def test_repeated_solves_of_one_instance_keep_every_trajectory(params, tmp_path):
    case = sc.ScenarioSpec(seed=42, station="BS1", start_tti=2001, T=2)
    table = ex.run_grid(params, [case, case], HIGHS, tmp_path, part="B", isolate=False)
    ids = list(table["run_id"])
    assert len(set(ids)) == 2 and ids[1] == ids[0] + "-r2"
    for run_id in ids:
        document = json.loads((tmp_path / "trajectories" / f"{run_id}.json").read_text())
        assert document["run_id"] == run_id


def test_publication_candidates_are_blocked_before_the_freeze(params, tmp_path):
    case = sc.ScenarioSpec(seed=42, station="BS1", start_tti=3601, T=2, partition="candidates")
    with pytest.raises(sc.PartitionError):
        ex.run_grid(params, [case], HIGHS, tmp_path, part="C", isolate=False)


# ---------------------------------------------------------------------------
# Experimental design of Part B
# ---------------------------------------------------------------------------


def test_incremental_horizon_design_follows_the_configuration(params):
    windows = sc.exploratory_window_starts(params, T=3, count=2)
    specs = ex.design_specs(params, "b1_incremental_horizons", solver="highs")
    expected = {(T, station, start, profile) for T in (3, 6) for station in ("BS1", "BS2", "BS3")
                for start in windows for profile in ("iid_uniform", "constant")}
    assert {(s.T, s.station, s.start_tti, s.harvest_profile) for s in specs} == expected
    assert {s.T for s in ex.design_specs(params, "b1_incremental_horizons", solver="cplex")} == {3, 6, 12}
    assert ex.design_specs(params, "b2_longer_horizons", solver="highs") == []
    assert {s.T for s in ex.design_specs(params, "b2_longer_horizons", solver="cplex")} == {24, 48}


def test_sensitivity_design_changes_one_factor_at_a_time(params):
    baseline = sc.ScenarioSpec(seed=42, station="BS1", start_tti=201, T=3,
                               **params.data["experiment_design"]["part_b"]["baseline"])
    factors = list(params.data["experiment_design"]["part_b"]["baseline"])
    specs = ex.design_specs(params, "b3_one_factor_sensitivity", solver="highs")
    assert specs and all(s.T == 3 and s.seed == 42 for s in specs)
    for spec in specs:
        changed = [f for f in factors if getattr(spec, f) != getattr(baseline, f)]
        assert len(changed) == 1, (spec, changed)
    assert len(specs) == 3 * 13


def test_seed_design_preserves_the_stage1_seeds(params):
    specs = ex.design_specs(params, "b4_stage1_seeds", solver="cplex")
    assert {s.seed for s in specs} == {7, 42, 123, 202, 777} and {s.T for s in specs} == {6}
    assert len(specs) == 5 * 3


def test_block_protocol_uses_the_configured_time_limit(params):
    assert ex.block_protocol(params, "b2_longer_horizons", solver="cplex").time_limit_s == 300.0
    assert ex.block_protocol(params, "b1_incremental_horizons", solver="highs").time_limit_s == 60.0
    with pytest.raises(KeyError):
        ex.design_specs(params, "b9_unknown", solver="cplex")

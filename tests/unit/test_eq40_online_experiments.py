"""Phase A runner (notebook 20b): configuration, cases, energy certificate, policy set and outputs.

These tests read the Stage I training series (exploration partition) through
the scenario builder, never the validation or test partitions. Runs are kept
to a few TTIs with the longest-queue-first policy, or with the MILP on one or
two windows, so the file stays fast.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from fl_downlink import eq40_online as eo
from fl_downlink import eq40_online_experiments as ex
from fl_downlink import stage2_scenario as sc


@pytest.fixture(scope="module")
def params():
    return sc.load_parameters()


@pytest.fixture(scope="module")
def config():
    return ex.load_online_config()


def case(**changes) -> ex.OnlineCase:
    values = dict(seed=42, station="BS3", start_tti=2078, steps=4, lookahead=2, packet_bits=1109.0,
                  buffer_delay_ttis=4.0, energy_factor=1000.0)
    values.update(changes)
    return ex.OnlineCase(**values)


def test_online_config_is_a_draft_that_pins_the_offline_configuration(config, params):
    assert config["protocol_frozen"] is False
    assert config["status"].startswith("draft")
    assert config["base_config"]["version"] == params.version
    assert config["base_config"]["digest"] == params.digest
    assert config["energy"]["level"] == "article_literal"
    assert config["horizons"] == {"main": 3, "complementary": 1}
    assert config["execution_rule"]["main"] == "truncate"
    assert set(config["policies"]) == set(ex.POLICIES)


def test_a_changed_offline_configuration_is_refused(tmp_path, config):
    stale = json.loads(json.dumps(config))
    stale["base_config"]["digest"] = "0" * 64
    path = tmp_path / "online.json"
    path.write_text(json.dumps(stale), encoding="utf-8")
    with pytest.raises(ValueError, match="digest"):
        ex.load_online_config(path)


def test_run_starts_are_reproducible_and_stay_in_the_exploration_partition(params):
    first = ex.online_run_starts(params, max_steps=200, lookahead=2, count=3)
    assert first == ex.online_run_starts(params, max_steps=200, lookahead=2, count=3)
    assert first == sorted(first) and len(set(first)) == 3
    assert all(201 <= s and s + 200 + 2 - 1 <= 3500 for s in first)
    assert ex.online_run_starts(params, max_steps=200, lookahead=2, count=3, stream=1) != first


def test_stage_cases_share_their_starts_across_run_lengths(config, params):
    short = ex.stage_cases(config, params, "s0_timing")
    long = ex.stage_cases(config, params, "s2_value_of_information", stations=["BS3"], packet_bits=[1109.0],
                          buffer_delay_ttis=[4.0])
    assert [c.start_tti for c in short] == [c.start_tti for c in long]
    assert short[0].steps < long[0].steps
    with pytest.raises(ValueError, match="max_steps"):
        ex.stage_cases(config, params, "s0_timing", steps=10_000)


def test_truth_follows_the_case(params):
    c = case()
    truth = ex.build_truth(params, c)
    inst = truth.instance
    assert inst.T == c.steps + c.lookahead
    assert inst.packet_size_bits == 1109.0
    assert np.array_equal(inst.arrivals, sc.window_arrivals(params, 42, "BS3", 2078, inst.T))
    loads = sc.station_loads(params)
    assert inst.buffer_capacity.tolist() == [int(np.ceil(4 * loads[("BS3", u)] - 1e-9)) for u in (1, 2, 3)]
    literal = sc.battery_capacity_j(params, "article_literal")
    assert inst.battery_capacity_j == pytest.approx(1000 * literal)
    assert inst.initial_battery_j == pytest.approx(inst.battery_capacity_j / 2)
    mean = sc.harvest_powers(params, "article_literal")["mean_w"] * float(params.value("tti_tau"))
    assert truth.mean_harvest_j == pytest.approx(1000 * mean)
    assert truth.meta["case"]["energy_factor"] == 1000.0
    assert truth.meta["instance_digest"] == sc.instance_digest(inst)


def test_energy_factor_scales_only_harvest_and_battery(params):
    literal, rich = ex.build_truth(params, case(energy_factor=1.0)), ex.build_truth(params, case())
    assert np.array_equal(literal.instance.arrivals, rich.instance.arrivals)
    assert np.array_equal(literal.instance.gains, rich.instance.gains)
    assert np.allclose(rich.instance.harvest_j, 1000 * literal.instance.harvest_j)
    assert rich.instance.battery_capacity_j == pytest.approx(1000 * literal.instance.battery_capacity_j)


def test_cases_never_read_validation_or_test_tties(params):
    with pytest.raises(sc.PartitionError):
        ex.build_truth(params, case(start_tti=3480, steps=30))


def test_energy_certificate_is_policy_independent_and_monotone_in_the_factor(params):
    literal = ex.energy_certificate(ex.build_truth(params, case(steps=40, energy_factor=1.0)), steps=40)
    rich = ex.energy_certificate(ex.build_truth(params, case(steps=40)), steps=40)
    assert 0.0 <= literal["certified_fraction"] <= rich["certified_fraction"] == 1.0
    assert rich["uncertified_ttis"] == []
    assert literal["worst_full_capacity_j"]["max"] >= literal["cheapest_full_capacity_j"]["max"]


def test_energy_certificate_matches_a_hand_recursion():
    from test_eq40_online import instance

    gains = np.ones((3, 2, 2))
    gains[:, :, 1] = 0.5  # user 2 pays 0.08 J per RB at MCS 2, user 1 pays 0.04 J
    inst = instance(T=3, gains=gains, harvest=[0.2, 0.06, 0.2], battery_capacity=0.2, initial_battery=0.2)
    truth = eo.OnlineTruth.from_instance(inst, large_scale_gain=np.ones(2), mean_harvest_j=0.05)
    # Worst full-capacity allocation: both RBs at MCS 2 for user 2 = 0.16 J per TTI (the cheapest is 0.08 J).
    # TTI 1: min(0.2, 0.2 + 0.2) = 0.2 >= 0.16 -> left 0.04; TTI 2: 0.04 + 0.06 = 0.1 < 0.16 -> fails, left 0;
    # TTI 3: min(0.2, 0 + 0.2) = 0.2 >= 0.16. Without the cap, or with the cheapest allocation, TTI 2 would pass.
    cert = ex.energy_certificate(truth, steps=3)
    assert cert["certified"] == [True, False, True]
    assert cert["certified_fraction"] == pytest.approx(2 / 3)
    assert cert["worst_full_capacity_j"]["max"] == pytest.approx(0.16)
    assert cert["cheapest_full_capacity_j"]["max"] == pytest.approx(0.08)


def test_radio_capacity_in_packets():
    assert ex.radio_capacity_packets(packet_bits=1109.0, resource_blocks=15, top_bits=933.0) == 12
    assert ex.radio_capacity_packets(packet_bits=584.0, resource_blocks=15, top_bits=933.0) == 23


def test_run_case_runs_every_policy_on_the_same_truth(params):
    rows, runs = ex.run_case(params, case(steps=3), policies=("LQF", "B-H1"), solver=eo.highs_solver())
    assert [r["policy"] for r in rows] == ["LQF", "B-H1"]
    assert len({r["truth_digest"] for r in rows}) == 1
    assert len({r["arrivals_total"] for r in rows}) == 1
    for row in rows:
        assert row["station"] == "BS3" and row["packet_bits"] == 1109.0 and row["energy_factor"] == 1000.0
        assert row["radio_capacity_packets"] == 12
        assert row["offered_load"] == pytest.approx(row["arrivals_total"] / 3 / 12)
        assert row["energy_certified_fraction"] == 1.0
    assert set(runs) == {"LQF", "B-H1"}


def test_offline_reference_bounds_the_online_policies_on_the_same_ttis(params):
    c = case(steps=2)
    rows, runs = ex.run_case(params, c, policies=("LQF", "B-H1"), solver=eo.highs_solver(), offline_window=2)
    truth = ex.build_truth(params, c)
    offline = ex.offline_reference(truth, 2, eo.highs_solver())
    assert offline["status"] == "optimal"
    for row in rows:
        assert row["offline_objective"] == offline["objective"]
        assert row["prefix_objective"] >= offline["objective"]


def test_outputs_are_written_with_hashes(tmp_path, params, config):
    rows, runs = ex.run_case(params, case(steps=3), policies=("LQF",), solver=eo.highs_solver())
    out = ex.write_outputs(tmp_path / "run", rows=rows, runs={"case-1": runs}, config=config, params=params,
                           solver_settings={"solver": "highs"}, extra={"stage": "test"})
    runs_csv = pd.read_csv(out / "runs.csv")
    assert len(runs_csv) == 1 and runs_csv.loc[0, "policy"] == "LQF"
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["files"]) >= {"runs.csv", "trajectories.npz", "decisions.csv"}
    assert manifest["online_config"]["digest"] == config["_digest"]
    assert manifest["protocol_frozen"] is False and manifest["stage"] == "test"
    with np.load(out / "trajectories.npz") as data:
        assert "case-1/LQF/drops" in data.files


def test_stored_runs_are_verified_against_rebuilt_realised_data(tmp_path, params, config):
    c = case(steps=3)
    rows, runs = ex.run_case(params, c, policies=("LQF", "B-H1"), solver=eo.highs_solver())
    out = ex.write_outputs(tmp_path / "run", rows=rows, runs={c.label: runs}, config=config, params=params,
                           solver_settings={"solver": "highs"})
    checks = ex.verify_outputs(params, out)
    assert len(checks) == 2
    assert checks["verification_ok"].all() and (checks["n_violations"] == 0).all()
    assert (checks["packet_balance_residual"] == 0).all()
    assert (checks["energy_balance_residual_j"].abs() <= 1e-9 * c.energy_factor).all()
    assert checks["truth_digest_matches"].all()


def test_verification_detects_a_tampered_trajectory(tmp_path, params, config):
    c = case(steps=3)
    rows, runs = ex.run_case(params, c, policies=("LQF",), solver=eo.highs_solver())
    out = ex.write_outputs(tmp_path / "run", rows=rows, runs={c.label: runs}, config=config, params=params,
                           solver_settings={"solver": "highs"})
    with np.load(out / "trajectories.npz") as data:
        arrays = {k: data[k] for k in data.files}
    arrays[f"{c.label}/LQF/served"] = arrays[f"{c.label}/LQF/served"] + 1  # serves packets it never had
    np.savez_compressed(out / "trajectories.npz", **arrays)
    checks = ex.verify_outputs(params, out)
    assert not checks["verification_ok"].any()

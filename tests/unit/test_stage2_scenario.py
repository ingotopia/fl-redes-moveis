"""Experimental parameters of the offline Eq. (40) study (notebook 20) and the scenario builder.

The configuration lives in ``config/stage2/eq40_offline_v1.json``. These tests
check that every parameter is documented (unit, class, references, equations,
justification, sensitivity), that the derived values follow from the cited
sources, that generated sequences are reproducible, and that the builder never
reads the validation or test partitions of Stage I before the protocol freeze.
"""

from __future__ import annotations

import copy
import itertools
import json
import math

import numpy as np
import pytest

from fl_downlink import config as stage1
from fl_downlink import ofdma_milp as om
from fl_downlink import ofdma_parameters as op
from fl_downlink import stage2_scenario as sc


@pytest.fixture(scope="module")
def params():
    return sc.load_parameters()


def spec(**overrides):
    base = {"seed": 42, "station": "BS2", "start_tti": 1001, "T": 3}
    base.update(overrides)
    return sc.ScenarioSpec(**base)


# ---------------------------------------------------------------------------
# Configuration file
# ---------------------------------------------------------------------------


def test_configuration_is_versioned_and_marked_as_draft(params):
    assert params.version.startswith("1.")
    assert "pending supervisor review" in params.status
    assert params.protocol_frozen is False
    assert len(params.digest) == 64 and params.digest == sc.canonical_digest(params.data)


def test_every_parameter_is_documented(params):
    for key, entry in params.data["parameters"].items():
        missing = [f for f in sc.REQUIRED_PARAMETER_FIELDS if f not in entry]
        assert not missing, f"{key} lacks {missing}"
        assert entry["class"] in sc.PARAMETER_CLASSES, key
        assert entry["equations"], key
        assert entry["justification"].strip(), key
        assert isinstance(entry["sensitivity"].get("needed"), bool), key
        for ref in entry["references"]:
            assert ref in params.data["references"], f"{key} cites unknown reference {ref}"


def test_references_are_verifiable(params):
    for key, ref in params.data["references"].items():
        assert ref["citation"].strip(), key
        assert ref.get("doi") or ref.get("url") or ref.get("isbn") or ref.get("internal"), key


def test_hypotheses_are_separated_from_literature(params):
    classes = {key: entry["class"] for key, entry in params.data["parameters"].items()}
    # Printed by the article or by 3GPP, or derived from them without a free choice.
    for key in ("subcarriers_N", "mcs_levels", "snr_thresholds_gamma", "rates_r", "initial_battery_b0"):
        assert classes[key] in ("literature", "derived"), key
    # Our experimental choices.
    for key in ("channel_model", "harvest_profile", "harvest_power_scale", "battery_capacity", "packet_size",
                "buffer_capacity", "initial_queue"):
        assert classes[key] == "hypothesis", key
    assert classes["arrivals"] == "data" and classes["users_J"] == "data"


def test_validation_rejects_an_undocumented_parameter(params):
    data = copy.deepcopy(params.data)
    del data["parameters"]["packet_size"]["justification"]
    data["parameters"]["tti_tau"]["class"] = "guess"
    problems = sc.validate_parameters(data)
    assert any("packet_size" in p for p in problems) and any("tti_tau" in p for p in problems)


def test_digest_changes_with_any_value(params):
    data = copy.deepcopy(params.data)
    data["parameters"]["packet_size"]["value"] += 8
    assert sc.canonical_digest(data) != params.digest


def test_markov_chain_is_not_part_of_the_configuration(params):
    text = json.dumps(params.data["parameters"]["harvest_profile"]).lower()
    assert "transition" not in params.data["parameters"]["harvest_profile"]["value"]
    assert "markov" in text  # it is mentioned only to say that it is not used
    assert set(params.data["parameters"]["harvest_profile"]["levels"]) == {"iid_uniform", "constant"}


# ---------------------------------------------------------------------------
# MCS rates and TTI duration
# ---------------------------------------------------------------------------


def test_rates_are_bits_per_resource_block_pair_and_168_is_the_only_count_that_fits():
    evidence = sc.rate_reading_evidence()
    assert evidence["floor_matches_all"] is True
    assert evidence["matching_counts_floor"] == [168]
    assert evidence["matching_counts_round"] == []  # rounding instead of truncation fails
    assert len(evidence["rows"]) == 15
    assert all(row["floor_168_eff"] == row["r_printed"] for row in evidence["rows"])


def test_rate_reading_fixes_tau_and_bits_per_assignment(params):
    assert params.value("tti_tau") == pytest.approx(1e-3)
    rates, gammas = sc.mcs_table(params)
    printed, printed_gammas = op.article_mcs(rate_unit="as_printed")
    np.testing.assert_allclose(rates * params.value("tti_tau"), printed)  # tau * r = bits per RB per TTI
    np.testing.assert_array_equal(gammas, printed_gammas)
    np.testing.assert_array_equal(params.value("rates_r"), printed)


def test_as_printed_alternative_carries_less_than_one_bit_per_assignment(params):
    alternatives = sc.rate_reading_alternatives(params)
    as_printed = alternatives["as_printed_bit_per_s"]
    assert as_printed["max_bits_per_assignment"] < 1.0
    assert alternatives["bits_per_rb_per_tti"]["max_bits_per_assignment"] == 933


# ---------------------------------------------------------------------------
# Noise
# ---------------------------------------------------------------------------


def test_printed_noise_is_one_15_khz_subcarrier_with_9_db_noise_figure():
    value = sc.thermal_noise_w(15e3, 9.0)
    assert value == pytest.approx(op.ARTICLE_PARAMETERS["noise_power_w"].value, rel=2e-3)


def test_resource_block_noise_is_twelve_subcarriers(params):
    assert sc.noise_power_w(params, "rb") == pytest.approx(12 * sc.thermal_noise_w(15e3, 9.0))
    assert sc.noise_power_w(params, "literal") == op.ARTICLE_PARAMETERS["noise_power_w"].value
    assert params.value("noise_sigma2") == pytest.approx(sc.noise_power_w(params, "rb"), rel=1e-9)
    with pytest.raises(ValueError):
        sc.noise_power_w(params, "per_hertz")


# ---------------------------------------------------------------------------
# Channel gains
# ---------------------------------------------------------------------------


def test_geometry_respects_the_article_cell(params):
    rng = np.random.default_rng(0)
    geo = sc.sample_geometry(rng, 20_000, params)
    assert geo["distance_m"].min() >= 70.0 and geo["distance_m"].max() <= 467.0
    # Uniform in area: the median radius is sqrt((70^2 + 467^2) / 2).
    assert np.median(geo["distance_m"]) == pytest.approx(math.sqrt((70.0 ** 2 + 467.0 ** 2) / 2), rel=0.02)
    assert np.std(geo["shadowing_db"]) == pytest.approx(8.0, rel=0.03)
    np.testing.assert_allclose(geo["path_loss_db"], 128.1 + 37.6 * np.log10(geo["distance_m"] / 1000.0))


def test_tr36814_large_scale_gain_is_mostly_inside_the_printed_range(params):
    rng = np.random.default_rng(1)
    geo = sc.sample_geometry(rng, 20_000, params)
    without_shadowing = 10 ** ((14.0 - geo["path_loss_db"]) / 10)
    inside = np.mean((without_shadowing >= 1e-10) & (without_shadowing <= 1e-8))
    assert inside > 0.7
    assert 1e-10 <= np.median(geo["large_scale_gain"]) <= 1e-8


def test_gains_have_the_expected_shape_and_rayleigh_mean(params):
    rng = np.random.default_rng(2)
    gains, meta = sc.sample_gains(rng, 200, 15, 3, params, model="tr36814_rayleigh")
    assert gains.shape == (200, 15, 3) and np.all(gains > 0)
    fading = gains / meta["large_scale_gain"][None, None, :]
    assert fading.mean() == pytest.approx(1.0, rel=0.03)


def test_printed_range_model_stays_inside_the_printed_range(params):
    rng = np.random.default_rng(3)
    gains, _ = sc.sample_gains(rng, 50, 15, 3, params, model="printed_range_loguniform")
    assert gains.min() >= 1e-10 and gains.max() <= 1e-8
    with pytest.raises(ValueError):
        sc.sample_gains(rng, 5, 15, 3, params, model="free_space")


def test_block_fading_repeats_within_a_block(params):
    rng = np.random.default_rng(4)
    gains, _ = sc.sample_gains(rng, 7, 15, 3, params, model="tr36814_rayleigh", fading_block_ttis=3)
    np.testing.assert_array_equal(gains[0], gains[2])
    assert not np.array_equal(gains[2], gains[3])


# ---------------------------------------------------------------------------
# Energy harvesting and battery
# ---------------------------------------------------------------------------


def test_power_energy_and_capacity_are_kept_apart(params):
    tau = params.value("tti_tau")
    calibrated = sc.harvest_powers(params, "calibrated")
    assert calibrated["peak_w"] == pytest.approx(2 * calibrated["mean_w"])
    assert calibrated["mean_w"] == pytest.approx(params.data["calibration"]["mean_harvest_power_w"])
    literal = sc.harvest_powers(params, "article_literal")
    assert literal["peak_w"] == pytest.approx(0.112) and literal["mean_w"] == pytest.approx(0.056)
    capacity = sc.battery_capacity_j(params, "calibrated")
    assert capacity == pytest.approx((208 / 112) * calibrated["peak_w"] * tau)
    assert sc.battery_capacity_j(params, "article_literal") == pytest.approx(0.208 * tau)
    # The harvest scale changes the environment, not the battery hardware.
    assert sc.battery_capacity_j(params, "rich") == pytest.approx(capacity)
    assert sc.battery_capacity_j(params, "calibrated", factor=4.0) == pytest.approx(4 * capacity)


def test_harvest_profiles_are_exogenous_sequences_in_joules(params):
    tau = params.value("tti_tau")
    rng = np.random.default_rng(5)
    harvest, meta = sc.sample_harvest(rng, 20_000, params, profile="iid_uniform", scale="calibrated")
    peak = sc.harvest_powers(params, "calibrated")["peak_w"] * tau
    assert harvest.shape == (20_000,) and harvest.min() >= 0.0 and harvest.max() <= peak
    assert harvest.mean() == pytest.approx(peak / 2, rel=0.02)
    constant, _ = sc.sample_harvest(rng, 5, params, profile="constant", scale="scarce")
    np.testing.assert_allclose(constant, sc.harvest_powers(params, "scarce")["mean_w"] * tau)
    assert meta["unit"] == "J per TTI"
    with pytest.raises(ValueError):
        sc.sample_harvest(rng, 5, params, profile="markov", scale="calibrated")


# ---------------------------------------------------------------------------
# Energy-limited capacity, packet energy and calibration
# ---------------------------------------------------------------------------


def _brute_energy_limited(gains, sigma2, tau, bits, gammas, budget):
    best = 0.0
    for choice in itertools.product(range(len(bits) + 1), repeat=len(gains)):
        energy = sum(tau * sigma2 * gammas[m - 1] / a for a, m in zip(gains, choice, strict=True) if m)
        if energy <= budget:
            best = max(best, sum(bits[m - 1] for m in choice if m))
    return best


def test_energy_limited_capacity_is_an_upper_bound_and_monotone():
    bits, gammas = np.array([10.0, 25.0, 40.0]), np.array([0.5, 2.0, 6.0])
    gains = np.array([1.0, 0.5])
    previous = -1.0
    for budget in (0.0, 0.3, 1.0, 3.0, 10.0, 100.0):
        lp = sc.energy_limited_bits(gains, sigma2=1.0, tau=1.0, bits=bits, gammas=gammas, budget_j=budget)
        assert lp >= _brute_energy_limited(gains, 1.0, 1.0, bits, gammas, budget) - 1e-9
        assert lp >= previous - 1e-12
        previous = lp
    assert previous == pytest.approx(80.0)  # every RB at the top MCS
    assert sc.energy_limited_bits(gains, sigma2=1.0, tau=1.0, bits=bits, gammas=gammas, budget_j=0.0) == 0.0


def test_minimum_packet_energy_matches_enumeration():
    rng = np.random.default_rng(6)
    bits = np.array([3, 7, 12])
    for _ in range(20):
        energy = rng.uniform(0.1, 2.0, (3, 3)) * np.array([1.0, 2.5, 6.0])
        target = int(rng.integers(1, 30))
        best = math.inf
        for choice in itertools.product(range(4), repeat=3):
            if sum(bits[m - 1] for m in choice if m) >= target:
                best = min(best, sum(energy[n, m - 1] for n, m in enumerate(choice) if m))
        assert sc.min_energy_for_bits(energy, bits, target) == pytest.approx(best)
    assert sc.min_energy_for_bits(np.ones((2, 3)), bits, 100) == math.inf


def test_calibration_reproduces_the_frozen_energy_scale(params):
    result = sc.calibrate_energy_scale(params)
    frozen = params.data["calibration"]
    assert result["e_star_j"] == pytest.approx(frozen["e_star_j"], rel=1e-6)
    assert result["mean_harvest_power_w"] == pytest.approx(frozen["mean_harvest_power_w"], rel=1e-6)
    assert result["capacity_fraction"] == pytest.approx(frozen["target_capacity_fraction"], abs=1e-3)


def test_article_literal_harvest_never_limits_energy_in_the_calibration_curve(params):
    result = sc.calibrate_energy_scale(params)
    literal = sc.harvest_powers(params, "article_literal")["mean_w"] * params.value("tti_tau")
    assert np.interp(literal, result["curve_energy_j"], result["curve_fraction"]) > 0.97


# ---------------------------------------------------------------------------
# Traffic and buffers (training partition only)
# ---------------------------------------------------------------------------


def test_station_loads_come_from_the_training_partition(params):
    loads = sc.station_loads(params)
    assert set(loads) == {(s, u) for s in stage1.STATION_IDS for u in range(1, stage1.USERS_PER_STATION + 1)}
    frozen = params.data["calibration"]["user_mean_arrivals"]
    for (station, user), value in loads.items():
        assert value == pytest.approx(frozen[station][str(user)], rel=1e-9)
    totals = {s: sum(loads[(s, u)] for u in (1, 2, 3)) for s in stage1.STATION_IDS}
    assert totals["BS1"] < totals["BS2"] < totals["BS3"]


def test_packet_size_follows_the_documented_rule(params):
    loads = sc.station_loads(params)
    ell = sc.packet_size_bits(params, loads)
    capacity = 15 * 933  # N * tau * r_max, bits per TTI
    reference = sum(loads[("BS2", u)] for u in (1, 2, 3))
    assert ell == params.value("packet_size")
    assert ell % 8 == 0 and abs(ell - 0.5 * capacity / reference) <= 4
    assert ell <= 933  # one resource block at the top MCS carries one packet


def test_buffer_capacities_hold_d_ttis_of_mean_arrivals(params):
    loads = sc.station_loads(params)
    delay = params.value("buffer_capacity")["delay_ttis"]
    capacities = sc.buffer_capacities(params, "BS3", loads=loads)
    expected = [math.ceil(delay * loads[("BS3", u)]) for u in (1, 2, 3)]
    assert capacities.tolist() == expected
    assert sc.buffer_capacities(params, "BS3", loads=loads, delay_ttis=8).tolist() == [
        math.ceil(8 * loads[("BS3", u)]) for u in (1, 2, 3)]


def test_window_arrivals_preserve_users_stations_and_seeds(params):
    arrivals = sc.window_arrivals(params, seed=42, station="BS2", start_tti=1001, T=4)
    from fl_downlink import series
    for user in (1, 2, 3):
        counts = series.training_counts(42, "BS2", user)
        np.testing.assert_array_equal(arrivals[:, user - 1], counts[1000:1004])


@pytest.mark.parametrize("start, T", [(3498, 5), (3501, 3), (4251, 3), (150, 3)])
def test_windows_outside_the_exploration_range_are_refused(params, start, T):
    with pytest.raises(sc.PartitionError):
        sc.window_arrivals(params, seed=42, station="BS1", start_tti=start, T=T)


def test_validation_windows_need_a_frozen_protocol_and_test_windows_are_never_read(params):
    frozen = sc.ParameterSet.from_data(dict(params.data, protocol_frozen=True), path=params.path)
    with pytest.raises(sc.PartitionError, match="frozen"):
        sc.window_arrivals(params, seed=42, station="BS1", start_tti=3601, T=3, partition="candidates")
    with pytest.raises(sc.PartitionError, match="test"):
        sc.window_arrivals(frozen, seed=42, station="BS1", start_tti=4300, T=3, partition="candidates")


def test_exploratory_window_starts_are_reproducible_and_inside_training(params):
    first = sc.exploratory_window_starts(params, T=12, count=5)
    assert first == sc.exploratory_window_starts(params, T=12, count=5)
    assert all(201 <= s and s + 12 - 1 <= 3500 for s in first)
    assert len(set(first)) == 5


# ---------------------------------------------------------------------------
# Instances
# ---------------------------------------------------------------------------


def test_built_instance_has_the_study_dimensions(params):
    instance, meta = sc.build_instance(params, spec(T=3))
    assert isinstance(instance, om.Eq40Instance)
    assert (instance.T, instance.N, instance.J, instance.M) == (3, 15, 3, 15)
    assert instance.tau_s == pytest.approx(1e-3) and instance.packet_size_bits == params.value("packet_size")
    assert instance.initial_battery_j == 0.0 and instance.initial_queue.tolist() == [0, 0, 0]
    assert meta["instance_digest"] == sc.instance_digest(instance)
    assert meta["config_digest"] == params.digest
    assert meta["partition"] == "exploration"


def test_instances_are_reproducible_and_nested_in_the_horizon(params):
    short, meta_short = sc.build_instance(params, spec(T=3))
    _, meta_again = sc.build_instance(params, spec(T=3))
    assert meta_short["instance_digest"] == meta_again["instance_digest"]
    longer, _ = sc.build_instance(params, spec(T=6))
    np.testing.assert_array_equal(longer.gains[:3], short.gains)
    np.testing.assert_array_equal(longer.harvest_j[:3], short.harvest_j)
    np.testing.assert_array_equal(longer.arrivals[:3], short.arrivals)


def test_streams_differ_across_windows_stations_and_seeds(params):
    base, _ = sc.build_instance(params, spec())
    for other in (spec(start_tti=1002), spec(station="BS1"), spec(seed=7)):
        instance, _ = sc.build_instance(params, other)
        assert not np.array_equal(instance.gains, base.gains)
        assert not np.array_equal(instance.harvest_j, base.harvest_j)


def test_harvest_scale_changes_only_the_harvest(params):
    base, _ = sc.build_instance(params, spec())
    rich, _ = sc.build_instance(params, spec(harvest_scale="rich"))
    np.testing.assert_allclose(rich.harvest_j, 4 * base.harvest_j)
    np.testing.assert_array_equal(rich.gains, base.gains)
    assert rich.battery_capacity_j == base.battery_capacity_j


def test_noise_variant_rescales_every_required_energy(params):
    rb, _ = sc.build_instance(params, spec())
    literal, _ = sc.build_instance(params, spec(noise="literal"))
    ratio = rb.energy_j / literal.energy_j
    np.testing.assert_allclose(ratio[np.isfinite(ratio)], sc.noise_power_w(params, "rb") / op.ARTICLE_PARAMETERS[
        "noise_power_w"].value)


def test_initial_condition_variants(params):
    instance, _ = sc.build_instance(params, spec(initial_queue="half", initial_battery="half"))
    np.testing.assert_array_equal(instance.initial_queue, instance.buffer_capacity // 2)
    assert instance.initial_battery_j == pytest.approx(instance.battery_capacity_j / 2)
    with pytest.raises(ValueError):
        sc.build_instance(params, spec(initial_queue="full_of_hope"))


# ---------------------------------------------------------------------------
# Dimensional report and pre-solve checks
# ---------------------------------------------------------------------------


def test_dimensional_report_passes(params):
    report = sc.dimensional_report(params)
    assert report and all(row["passed"] for row in report), [r for r in report if not r["passed"]]
    names = {row["check"] for row in report}
    for required in ("rate reading (168 resource elements)", "noise of one subcarrier", "bits per assignment",
                     "energy per assignment", "tau invariance", "noise-harvest invariance", "battery ratio"):
        assert required in names


def test_tau_cancels_when_energies_are_powers_times_tau(params):
    instance, _ = sc.build_instance(params, spec())
    scaled = sc.rescale_tau(instance, 2.0)
    np.testing.assert_allclose(scaled.energy_j / scaled.harvest_j[:, None, None, None],
                               instance.energy_j / instance.harvest_j[:, None, None, None])
    np.testing.assert_allclose(scaled.bits_per_assignment, instance.bits_per_assignment)
    assert scaled.battery_capacity_j / scaled.harvest_j.max() == pytest.approx(
        instance.battery_capacity_j / instance.harvest_j.max())


def test_presolve_checks_report_possible_transmissions(params):
    instance, _ = sc.build_instance(params, spec(T=3))
    checks = sc.presolve_checks(instance)
    assert checks["packet_fits_one_rb_at_top_mcs"] is True
    assert checks["packet_fits_all_rbs"] is True
    assert checks["lowest_mcs_able_to_carry_a_packet"] == 2  # 15 x 39 = 585 >= 584 bits
    assert 0.0 <= checks["packet_energy_feasible_fraction"] <= 1.0
    assert len(checks["rbs_per_packet_by_mcs"]) == 15


def test_presolve_checks_flag_an_impossible_packet(params):
    instance, _ = sc.build_instance(params, spec(T=3))
    data = instance.to_dict()
    data["packet_size_bits"] = 20_000.0  # more than 15 RBs at MCS 15 can carry
    checks = sc.presolve_checks(om.Eq40Instance.from_dict(data))
    assert checks["packet_fits_all_rbs"] is False
    assert checks["packet_energy_feasible_fraction"] == 0.0


# ---------------------------------------------------------------------------
# Calibration script
# ---------------------------------------------------------------------------


def _calibration_script():
    import importlib.util

    from fl_downlink.config import PROJECT_ROOT

    path = PROJECT_ROOT / "scripts" / "calibrate_stage2_parameters.py"
    spec_ = importlib.util.spec_from_file_location("calibrate_stage2_parameters", path)
    module = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(module)
    return module


def test_calibration_script_accepts_the_stored_configuration(capsys):
    assert _calibration_script().main([]) == 0
    assert "All calibrated values match" in capsys.readouterr().out


def test_calibration_script_detects_and_repairs_a_stale_value(params, tmp_path):
    data = copy.deepcopy(params.data)
    data["parameters"]["packet_size"]["value"] = 600
    data["calibration"]["e_star_j"] *= 1.5
    path = tmp_path / "eq40.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    script = _calibration_script()
    assert script.main(["--config", str(path)]) == 1
    assert script.main(["--config", str(path), "--write"]) == 0
    repaired = json.loads(path.read_text(encoding="utf-8"))
    assert repaired["parameters"]["packet_size"]["value"] == 584
    assert repaired["calibration"]["e_star_j"] == pytest.approx(params.data["calibration"]["e_star_j"])

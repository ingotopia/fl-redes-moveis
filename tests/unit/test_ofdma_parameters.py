"""Parameter registry of the base article (Carvalho et al., 2017) and unit checks."""

from __future__ import annotations

import math

import numpy as np
import pytest

from fl_downlink import ofdma_milp as om
from fl_downlink import ofdma_parameters as op


def test_article_mcs_table_has_sixteen_levels_and_m_plus_has_fifteen():
    assert len(op.ARTICLE_MCS_TABLE) == op.ARTICLE_PARAMETERS["M"].value == 16
    assert op.ARTICLE_MCS_TABLE[0] == (0.0, 0)
    rates, gammas = op.article_mcs(rate_unit="as_printed")
    assert rates.size == gammas.size == 15  # the zero-rate level is "no assignment" in Eq. (40)
    assert np.all(np.diff(rates) > 0) and np.all(np.diff(gammas) > 0)


def test_rate_unit_must_be_chosen_explicitly():
    with pytest.raises(TypeError):
        op.article_mcs()  # no default: the unit of r is a pending decision
    with pytest.raises(ValueError, match="rate_unit"):
        op.article_mcs(rate_unit="bps")
    printed, _ = op.article_mcs(rate_unit="as_printed")
    kbps, _ = op.article_mcs(rate_unit="kbit_per_s_per_resource_block")
    np.testing.assert_allclose(kbps, 1000.0 * printed)


def test_printed_rates_are_floor_of_168_times_the_lte_cqi_efficiency():
    # 168 = 12 subcarriers x 14 OFDM symbols: one LTE resource-block pair in a 1 ms subframe.
    printed, _ = op.article_mcs(rate_unit="as_printed")
    expected = np.floor(op.RESOURCE_ELEMENTS_PER_RB_PAIR * np.asarray(op.LTE_CQI_EFFICIENCY))
    np.testing.assert_array_equal(printed, expected)


def test_snr_thresholds_are_plausible_only_as_linear_ratios():
    _, gammas = op.article_mcs(rate_unit="as_printed")
    in_db = 10.0 * np.log10(gammas)
    assert in_db.min() == pytest.approx(-5.23, abs=0.01) and in_db.max() == pytest.approx(20.40, abs=0.01)
    assert op.ARTICLE_PARAMETERS["gamma_unit"].status == "inferred"


def test_power_printed_in_mw_converts_to_joules_per_tti():
    assert op.energy_per_tti_j(112.0, 1e-3) == pytest.approx(1.12e-4)
    assert op.energy_per_tti_j(208.0, 0.5e-3) == pytest.approx(1.04e-4)
    with pytest.raises(ValueError):
        op.energy_per_tti_j(112.0, 0.0)


def test_pending_parameters_have_no_value_in_the_registry():
    for key in op.PENDING:
        assert key not in op.ARTICLE_PARAMETERS or op.ARTICLE_PARAMETERS[key].value is None
    for key in ("tau_s", "packet_size_bits", "initial_battery_j", "transition_matrix", "channel_model",
                "rate_unit", "buffer_capacity", "arrivals_source"):
        assert key in op.PENDING


def test_every_published_value_carries_its_source_and_unit():
    for key, param in op.ARTICLE_PARAMETERS.items():
        assert param.source and param.unit and param.status in {"published", "inferred", "derived"}, key


def test_markov_harvest_stays_inside_the_state_interval_eq7():
    S, h_max = 7, 0.112
    stay = np.eye(S)
    for k in (1, 4, 7):
        start = np.zeros(S)
        start[k - 1] = 1.0
        states, harvest = op.sample_markov_harvest(stay, start, h_max, 200, np.random.default_rng(k))
        assert np.all(states == k)
        assert np.all(harvest >= (k - 1) * h_max / S) and np.all(harvest <= k * h_max / S)


def test_markov_harvest_follows_the_transition_matrix_eq6():
    S = 3
    cycle = np.roll(np.eye(S), 1, axis=1)  # 1 -> 2 -> 3 -> 1
    states, _ = op.sample_markov_harvest(cycle, np.array([1.0, 0.0, 0.0]), 0.03, 9, np.random.default_rng(0))
    np.testing.assert_array_equal(states, [1, 2, 3, 1, 2, 3, 1, 2, 3])


@pytest.mark.parametrize(
    "matrix, start, message",
    [
        (np.full((2, 2), 0.6), np.array([1.0, 0.0]), "row-stochastic"),
        (np.eye(2), np.array([0.5, 0.6]), "initial_distribution"),
        (np.eye(3)[:2], np.array([1.0, 0.0]), "square"),
    ],
)
def test_markov_harvest_rejects_invalid_chains(matrix, start, message):
    with pytest.raises(ValueError, match=message):
        op.sample_markov_harvest(matrix, start, 0.1, 5, np.random.default_rng(0))


def test_scale_fixture_is_labelled_and_exceeds_the_community_edition_limits():
    inst, info = op.synthetic_scale_fixture(T=3, seed=0)
    assert "NOT AN EXPERIMENTAL SCENARIO" in info["label"]
    assert (inst.N, inst.J, inst.M) == (15, 10, 15)
    model = om.build_eq40_model(inst)
    assert model.n_variables > 1000 and model.n_constraints > 300
    placeholders = {k for k, v in info["choices"].items() if v["status"] == "placeholder"}
    assert {"tau_s", "packet_size_bits", "initial_battery_j", "buffer_capacity", "arrivals", "gains",
            "harvest_j"} <= placeholders
    assert info["choices"]["noise_power_w"]["status"] == "published"
    assert math.isclose(inst.noise_power_w, 4.74e-16)


def test_scale_fixture_is_reproducible_and_energy_scale_only_changes_energy():
    a, _ = op.synthetic_scale_fixture(T=2, seed=5)
    b, _ = op.synthetic_scale_fixture(T=2, seed=5)
    c, info = op.synthetic_scale_fixture(T=2, seed=5, energy_scale=0.05)
    np.testing.assert_array_equal(a.gains, b.gains)
    np.testing.assert_array_equal(a.arrivals, c.arrivals)
    np.testing.assert_allclose(c.harvest_j, 0.05 * a.harvest_j)
    assert c.battery_capacity_j == pytest.approx(0.05 * a.battery_capacity_j)
    assert info["choices"]["energy_scale"]["value"] == 0.05

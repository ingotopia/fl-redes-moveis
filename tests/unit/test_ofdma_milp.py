"""Full Eq. (40a)-(40p) of Document A (OFDMA, MCS, energy harvesting, battery, finite buffers).

Every numerical instance in this file is a synthetic test fixture. None of
them is an experimental scenario and no value here is a parameter of the
base article or of the supervisor's extension.

Structure of the file
---------------------
1. Instance, units and derived quantities (Eqs. (2), (3), (20), (21), (38)).
2. One structural test per row family (40b)-(40l) and per domain (40m)-(40p):
   coefficients, senses and right-hand sides checked by hand.
3. One mutation test per constraint: a feasible point is perturbed so that the
   constraint fails, and both the assembled matrix and the independent
   verifier must report that constraint.
4. Behaviour (solved with HiGHS) and exhaustive enumeration.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from fl_downlink import ofdma_milp as om
from fl_downlink import ofdma_parameters as op

# ---------------------------------------------------------------------------
# Fixtures (synthetic, dimensionally consistent, NOT experimental values)
# ---------------------------------------------------------------------------

TAU = 0.01  # s
RATES = (10_000.0, 20_000.0)  # bit/s -> 100 and 200 bits per subcarrier per TTI
GAMMAS = (1.0, 4.0)  # linear
NOISE = 1.0  # W, so that p = gamma / alpha W
# gains[i, n, j]; alpha[1, 2, 1] = 2 gives p = 1 * 4 / 2 = 2 W for m = 2 and
# e = 0.01 s * 2 W = 0.02 J, the worked example of Document A, Section 2.5.
GAINS = (((1.0, 0.5), (2.0, 1.0)), ((1.0, 1.0), (0.0, 0.5)))


def tiny(**overrides) -> om.Eq40Instance:
    """T = 2, N = 2, J = 2, M = 2; the link (i=2, n=2, j=1) is disabled."""

    values = dict(
        tau_s=TAU,
        rates_bps=RATES,
        snr_thresholds=GAMMAS,
        gains=GAINS,
        noise_power_w=NOISE,
        harvest_j=(0.05, 0.02),
        battery_capacity_j=0.1,
        initial_battery_j=0.0,
        packet_size_bits=100.0,
        arrivals=((1, 2), (2, 0)),
        buffer_capacity=(2, 3),
        initial_queue=(1, 0),
    )
    values.update(overrides)
    return om.Eq40Instance(**values)


# ---------------------------------------------------------------------------
# 1. Instance, units and derived quantities
# ---------------------------------------------------------------------------


def test_dimensions_follow_the_index_sets():
    inst = tiny()
    assert (inst.T, inst.N, inst.J, inst.M) == (2, 2, 2, 2)


def test_required_power_follows_eq2_and_energy_follows_eq3():
    inst = tiny()
    # i=1, n=2, j=1, m=2 (1-based): sigma^2 gamma / alpha = 1 * 4 / 2 = 2 W.
    assert inst.required_power_w[0, 1, 0, 1] == pytest.approx(2.0)
    # Document A, Section 2.5: p = 2 W and tau = 0.01 s give 0.02 J, not 2 J.
    assert inst.energy_j[0, 1, 0, 1] == pytest.approx(0.02)
    expected = NOISE * np.asarray(GAMMAS)[None, None, None, :] / np.asarray(GAINS)[0][None, :, :, None]
    np.testing.assert_allclose(inst.required_power_w[0], expected[0])
    np.testing.assert_allclose(inst.energy_j[0], TAU * expected[0])


def test_disabled_link_is_never_divided_and_is_masked():
    inst = tiny()
    assert not inst.link_enabled[1, 1, 0]
    assert inst.link_enabled.sum() == inst.T * inst.N * inst.J - 1
    assert np.all(np.isnan(inst.required_power_w[1, 1, 0, :]))
    assert np.all(np.isnan(inst.energy_j[1, 1, 0, :]))
    assert np.all(np.isfinite(inst.energy_j[inst.link_enabled]))


def test_capacity_per_assignment_is_tau_times_rate_in_bits():
    np.testing.assert_allclose(tiny().bits_per_assignment, [100.0, 200.0])


def test_drop_weight_is_eq38():
    # Omega = 1 + T * sum_j F_j = 1 + 2 * (2 + 3).
    assert tiny().drop_weight == 11


def test_db_to_linear_conversion():
    assert om.db_to_linear(0.0) == pytest.approx(1.0)
    assert om.db_to_linear(10.0) == pytest.approx(10.0)
    assert om.db_to_linear(-10.0) == pytest.approx(0.1)
    np.testing.assert_allclose(om.db_to_linear([3.010299956639812, 20.0]), [2.0, 100.0])


@pytest.mark.parametrize(
    "override, message",
    [
        (dict(tau_s=0.0), "tau_s"),
        (dict(tau_s=float("nan")), "tau_s"),
        (dict(rates_bps=(10_000.0, 10_000.0)), "increasing"),
        (dict(rates_bps=(0.0, 20_000.0)), "rates_bps"),
        (dict(snr_thresholds=(4.0, 1.0)), "increasing"),
        (dict(snr_thresholds=(0.0, 4.0)), "snr_thresholds"),
        (dict(gains=(((1.0, -0.5), (2.0, 1.0)), ((1.0, 1.0), (0.0, 0.5)))), "gains"),
        (dict(gains=(((1.0, float("nan")), (2.0, 1.0)), ((1.0, 1.0), (0.0, 0.5)))), "gains"),
        (dict(gains=(((1.0, float("inf")), (2.0, 1.0)), ((1.0, 1.0), (0.0, 0.5)))), "gains"),
        (dict(gains=((1.0, 0.5), (2.0, 1.0))), "gains"),
        (dict(noise_power_w=0.0), "noise_power_w"),
        (dict(harvest_j=(0.05, -0.01)), "harvest_j"),
        (dict(harvest_j=(0.05,)), "harvest_j"),
        (dict(battery_capacity_j=0.0), "battery_capacity_j"),
        (dict(initial_battery_j=0.2), "initial_battery_j"),
        (dict(initial_battery_j=-0.1), "initial_battery_j"),
        (dict(packet_size_bits=0.0), "packet_size_bits"),
        (dict(arrivals=((1, 2), (2, -1))), "arrivals"),
        (dict(arrivals=((1, 2), (2, 0.5))), "arrivals"),
        (dict(arrivals=((1, 2),)), "arrivals"),
        (dict(buffer_capacity=(0, 3)), "buffer_capacity"),
        (dict(initial_queue=(3, 0)), "initial_queue"),
        (dict(initial_queue=(-1, 0)), "initial_queue"),
    ],
)
def test_invalid_inputs_are_rejected(override, message):
    with pytest.raises(ValueError, match=message):
        tiny(**override)


# ---------------------------------------------------------------------------
# 2. Model structure: dimensions, objective, one test per row family / domain
# ---------------------------------------------------------------------------


def test_model_size_matches_the_closed_form_counts():
    inst = tiny()
    model = om.build_eq40_model(inst)
    T, N, J, M = inst.T, inst.N, inst.J, inst.M
    assert model.n_variables == T * N * J * M + 4 * T * J + 2 * T == 36
    assert model.n_constraints == T * (N + 9 * J + 3) == 46
    counts = model.family_counts()
    assert counts == {
        "40b": T * N, "40c": T * J, "40d": T * J, "40e": T * J, "40f.lower": T * J, "40f.upper": T * J,
        "40g": T * J, "40h": T * J, "40i": T * J, "40j": T * J, "40k.lower": T, "40k.upper": T, "40l": T,
    }
    assert len(set(model.row_names)) == model.n_constraints
    assert len(set(model.col_names)) == model.n_variables


def test_objective_is_eq40a():
    inst = tiny()
    model = om.build_eq40_model(inst)
    c = model.objective
    idx = model.index
    np.testing.assert_array_equal(c[idx.d.ravel()], inst.drop_weight)
    np.testing.assert_array_equal(c[idx.Q.ravel()], 1.0)
    others = np.setdiff1d(np.arange(model.n_variables), np.concatenate([idx.d.ravel(), idx.Q.ravel()]))
    np.testing.assert_array_equal(c[others], 0.0)


def _coefs(model, label):
    row = model.row(label)
    return {model.col_names[k]: v for k, v in row.coefficients.items()}, row.lower, row.upper


def test_row_40b_subcarrier_exclusivity():
    coefs, lower, upper = _coefs(om.build_eq40_model(tiny()), "40b[i=1,n=1]")
    assert coefs == {f"x[i=1,n=1,j={j},m={m}]": 1.0 for j in (1, 2) for m in (1, 2)}
    assert (lower, upper) == (-math.inf, 1.0)
    # The disabled link (i=2, n=2, j=1) contributes nothing to its row.
    coefs, _, _ = _coefs(om.build_eq40_model(tiny()), "40b[i=2,n=2]")
    assert set(coefs) == {"x[i=2,n=2,j=2,m=1]", "x[i=2,n=2,j=2,m=2]"}


def test_row_40c_radio_capacity_in_bits():
    coefs, lower, upper = _coefs(om.build_eq40_model(tiny()), "40c[i=1,j=1]")
    expected = {"s[i=1,j=1]": 100.0}
    for n in (1, 2):
        expected[f"x[i=1,n={n},j=1,m=1]"] = -100.0
        expected[f"x[i=1,n={n},j=1,m=2]"] = -200.0
    assert coefs == pytest.approx(expected)
    assert (lower, upper) == (-math.inf, 0.0)


def test_row_40d_service_bounded_by_admitted_packets():
    model = om.build_eq40_model(tiny())
    coefs, lower, upper = _coefs(model, "40d[i=1,j=1]")
    assert coefs == {"s[i=1,j=1]": 1.0, "d[i=1,j=1]": 1.0}
    assert (lower, upper) == (-math.inf, 2.0)  # Q0 + A = 1 + 1
    coefs, lower, upper = _coefs(model, "40d[i=2,j=1]")
    assert coefs == {"s[i=2,j=1]": 1.0, "d[i=2,j=1]": 1.0, "Q[i=1,j=1]": -1.0}
    assert (lower, upper) == (-math.inf, 2.0)  # A[2,1]


def test_row_40e_queue_balance():
    model = om.build_eq40_model(tiny())
    coefs, lower, upper = _coefs(model, "40e[i=1,j=1]")
    assert coefs == {"Q[i=1,j=1]": 1.0, "d[i=1,j=1]": 1.0, "s[i=1,j=1]": 1.0}
    assert lower == upper == 2.0
    coefs, lower, upper = _coefs(model, "40e[i=2,j=1]")
    assert coefs == {"Q[i=2,j=1]": 1.0, "Q[i=1,j=1]": -1.0, "d[i=2,j=1]": 1.0, "s[i=2,j=1]": 1.0}
    assert lower == upper == 2.0


def test_row_40f_admission_window_both_sides():
    model = om.build_eq40_model(tiny())
    coefs, lower, upper = _coefs(model, "40f.lower[i=1,j=1]")
    assert coefs == {"d[i=1,j=1]": -1.0}
    assert (lower, upper) == (-2.0, math.inf)  # -(Q0 + A)
    coefs, lower, upper = _coefs(model, "40f.upper[i=1,j=1]")
    assert coefs == {"d[i=1,j=1]": -1.0}
    assert (lower, upper) == (-math.inf, 0.0)  # F - A - Q0 = 2 - 1 - 1
    coefs, lower, upper = _coefs(model, "40f.upper[i=2,j=2]")
    assert coefs == {"Q[i=1,j=2]": 1.0, "d[i=2,j=2]": -1.0}
    assert (lower, upper) == (-math.inf, 3.0)  # F - A = 3 - 0


def test_row_40g_drop_covers_the_excess():
    coefs, lower, upper = _coefs(om.build_eq40_model(tiny()), "40g[i=2,j=1]")
    assert coefs == {"d[i=2,j=1]": 1.0, "Q[i=1,j=1]": -1.0}
    assert (lower, upper) == (0.0, math.inf)  # A - F = 2 - 2


def test_row_40h_drop_only_with_indicator():
    coefs, lower, upper = _coefs(om.build_eq40_model(tiny()), "40h[i=1,j=2]")
    assert coefs == {"d[i=1,j=2]": 1.0, "z[i=1,j=2]": -2.0}  # A[1,2] = 2
    assert (lower, upper) == (-math.inf, 0.0)


def test_row_40i_drop_at_most_the_excess():
    model = om.build_eq40_model(tiny())
    coefs, lower, upper = _coefs(model, "40i[i=2,j=1]")
    assert coefs == {"d[i=2,j=1]": 1.0, "Q[i=1,j=1]": -1.0, "z[i=2,j=1]": 2.0}  # F z
    assert (lower, upper) == (-math.inf, 2.0)  # A
    coefs, lower, upper = _coefs(model, "40i[i=1,j=1]")
    assert coefs == {"d[i=1,j=1]": 1.0, "z[i=1,j=1]": 2.0}
    assert (lower, upper) == (-math.inf, 2.0)  # Q0 + A


def test_row_40j_no_subcarrier_without_service():
    coefs, lower, upper = _coefs(om.build_eq40_model(tiny()), "40j[i=1,j=1]")
    expected = {f"x[i=1,n={n},j=1,m={m}]": 1.0 for n in (1, 2) for m in (1, 2)}
    expected["s[i=1,j=1]"] = -2.0  # -N
    assert coefs == expected
    assert (lower, upper) == (-math.inf, 0.0)


def test_row_40k_storage_window_both_sides():
    model = om.build_eq40_model(tiny())
    u = model.energy_unit_j  # energy rows are written in units of u joules
    coefs, lower, upper = _coefs(model, "40k.lower[i=1]")
    assert coefs == {"omega[i=1]": -1.0}
    assert (lower * u, upper) == (pytest.approx(-0.05), math.inf)  # -(b0 + H1)
    coefs, lower, upper = _coefs(model, "40k.upper[i=1]")
    assert coefs == {"omega[i=1]": -1.0}
    assert (lower, upper * u) == (-math.inf, pytest.approx(0.05))  # Bmax - H1 - b0
    coefs, lower, upper = _coefs(model, "40k.upper[i=2]")
    assert coefs == {"b[i=1]": 1.0, "omega[i=2]": -1.0}
    assert (lower, upper * u) == (-math.inf, pytest.approx(0.08))  # Bmax - H2


def test_row_40l_battery_balance_uses_eq3_energies():
    inst = tiny()
    model = om.build_eq40_model(inst)
    u = model.energy_unit_j
    coefs, lower, upper = _coefs(model, "40l[i=2]")
    assert coefs.pop("b[i=2]") == 1.0
    assert coefs.pop("b[i=1]") == -1.0
    assert coefs.pop("omega[i=2]") == 1.0
    expected = {
        f"x[i=2,n={n},j={j},m={m}]": inst.energy_j[1, n - 1, j - 1, m - 1] / u
        for n in (1, 2) for j in (1, 2) for m in (1, 2) if inst.link_enabled[1, n - 1, j - 1]
    }
    assert coefs == pytest.approx(expected)
    assert "x[i=2,n=2,j=1,m=1]" not in coefs  # disabled link
    assert lower == upper and lower * u == pytest.approx(0.02)  # H2
    coefs, lower, upper = _coefs(model, "40l[i=1]")
    assert lower == upper and lower * u == pytest.approx(0.05)  # b0 + H1


def test_domains_40m_to_40p():
    inst = tiny()
    model = om.build_eq40_model(inst)
    idx = model.index
    lb, ub, integer = model.col_lower, model.col_upper, model.integrality
    # (40m) 0 <= omega_i <= H_i and 0 <= b_i <= Bmax (in units of u joules), continuous (40p).
    u = model.energy_unit_j
    np.testing.assert_allclose(lb[idx.omega], 0.0)
    np.testing.assert_allclose(ub[idx.omega] * u, inst.harvest_j)
    np.testing.assert_allclose(lb[idx.b], 0.0)
    np.testing.assert_allclose(ub[idx.b] * u, inst.battery_capacity_j)
    assert not integer[idx.omega].any() and not integer[idx.b].any()
    # (40n) 0 <= Q <= F, integer; s, d integer and non-negative, no upper bound.
    np.testing.assert_array_equal(lb[idx.Q], 0)
    np.testing.assert_array_equal(ub[idx.Q], np.broadcast_to(inst.buffer_capacity, idx.Q.shape))
    for name in ("s", "d"):
        cols = getattr(idx, name)
        np.testing.assert_array_equal(lb[cols], 0)
        assert np.all(np.isinf(ub[cols]))
    assert integer[idx.Q].all() and integer[idx.s].all() and integer[idx.d].all()
    # (40o) x and z binary; x fixed at 0 on the disabled link.
    for name in ("x", "z"):
        cols = getattr(idx, name)
        assert integer[cols].all()
        np.testing.assert_array_equal(lb[cols], 0)
    np.testing.assert_array_equal(ub[idx.z], 1)
    np.testing.assert_array_equal(ub[idx.x[1, 1, 0, :]], 0)
    assert ub[idx.x].sum() == inst.link_enabled.sum() * inst.M


def test_energy_unit_follows_the_battery_scale():
    # u = 10 ** (floor(log10(max(Bmax, max H))) - 2): Bmax lies in [100, 1000) units.
    assert om.build_eq40_model(tiny()).energy_unit_j == pytest.approx(1e-3)
    assert om.energy_unit_for(microjoule()) == pytest.approx(1e-6)
    assert om.build_eq40_model(tiny(), energy_unit_j=1.0).energy_unit_j == 1.0
    with pytest.raises(ValueError, match="energy_unit_j"):
        om.build_eq40_model(tiny(), energy_unit_j=0.0)


def test_vector_round_trip_converts_energies_back_to_joules():
    inst = tiny()
    model = om.build_eq40_model(inst)
    sol = om.derive_states(inst, *decisions(inst))
    v = model.vector(sol)
    np.testing.assert_allclose(v[model.index.b] * model.energy_unit_j, sol.b)
    back = model.solution(v)
    np.testing.assert_allclose(back.b, sol.b)
    np.testing.assert_allclose(back.omega, sol.omega)


def microjoule(T=1):
    """Two subcarriers, 6e-8 J per allocation and 1e-7 J stored: only one allocation is affordable."""

    return om.Eq40Instance(
        tau_s=1e-3, rates_bps=(400_000.0,), snr_thresholds=(1.0,), gains=np.full((T, 2, 1), 1e-8),
        noise_power_w=6e-13, harvest_j=np.zeros(T), battery_capacity_j=2e-4, initial_battery_j=1e-7,
        packet_size_bits=400.0, arrivals=np.zeros((T, 1)), buffer_capacity=(2,), initial_queue=(2,),
    )


@pytest.mark.parametrize("T", [1, 3])
def test_microjoule_energy_cannot_be_borrowed_within_solver_tolerance(T):
    # Regression: written in joules, HiGHS served both packets with 1.2e-7 J out of 1e-7 J
    # (battery at -2e-8 J, inside its 1e-7 feasibility tolerance) and the verifier accepted it.
    inst = microjoule(T)
    value, _ = om.brute_force_optimum(inst)
    record = om.solve_highs(om.build_eq40_model(inst))
    assert record.objective == pytest.approx(value) == pytest.approx(T * 1.0)
    assert om.verify_solution(inst, record.solution).ok


def test_verifier_rejects_a_microjoule_energy_overdraft():
    inst = microjoule()
    x = np.ones((1, 2, 1, 1))
    overdraft = om.derive_states(inst, x, np.array([[2.0]]))
    assert overdraft.b[0] == pytest.approx(-2e-8)
    assert "40m.b" in om.verify_solution(inst, overdraft).families()
    model = om.build_eq40_model(inst)
    assert "40m.b" in {v.family for v in model.check(model.vector(overdraft))}


def test_verifier_accepts_solver_consistent_near_integer_values():
    # Regression (CPLEX run in WSL2, 2 December 2026): solvers accept integers within their
    # integrality tolerance (CPLEX: 1e-5) and the continuous battery absorbs the slack in (40l).
    # Rounding the integers but not the battery made the verifier report a false (40l) violation.
    inst = op.random_tiny_fixture(np.random.default_rng(10))
    sol = om.solve_highs(om.build_eq40_model(inst)).solution
    i, n, j, m = 0, 1, 0, 0  # a free subcarrier of a served user in this instance
    assert sol.x[i, n].sum() == 0 and sol.s[i, j] >= 1 and inst.link_enabled[i, n, j]
    x = sol.x.copy()
    x[i, n, j, m] = 9e-6
    raw = om.derive_states(inst, x, sol.s, omega=sol.omega)  # (40l) holds with the raw x
    model = om.build_eq40_model(inst)
    assert model.check(model.vector(raw)) == []
    report = om.verify_solution(inst, raw)
    assert report.ok, report.violations
    assert report.totals["max_integrality_deviation"] == pytest.approx(9e-6)
    assert report.totals["integrality_energy_gap_j"] == pytest.approx(-9e-6 * inst.energy_j[i, n, j, m])


def near_integer_energy_instance(harvest):
    # One allocation costs e = 0.01 J (tau = 0.01 s, p = 1 W) and carries the one queued packet.
    return om.Eq40Instance(
        tau_s=0.01, rates_bps=(10_000.0,), snr_thresholds=(1.0,), gains=np.ones((1, 1, 1)), noise_power_w=1.0,
        harvest_j=(harvest,), battery_capacity_j=0.02, initial_battery_j=0.0, packet_size_bits=100.0,
        arrivals=np.zeros((1, 1)), buffer_capacity=(1,), initial_queue=(1,),
    )


@pytest.mark.parametrize("delta, accepted", [(9e-6, True), (2e-5, False)])
def test_integer_plan_energy_is_checked_with_the_rounding_allowance(delta, accepted):
    # x = 1 - delta spends e (1 - delta) and the harvest is exactly that: the raw point is exact,
    # and the integer plan (x = 1) overdraws by delta * e. Within the integrality tolerance this is
    # numerical slack; beyond it, x itself is not integral.
    e = 0.01
    inst = near_integer_energy_instance(e * (1 - delta))
    x = np.full((1, 1, 1, 1), 1 - delta)
    raw = om.derive_states(inst, x, np.array([[1 - delta]]))
    assert abs(raw.b[0]) < 1e-15
    report = om.verify_solution(inst, raw)
    assert report.ok is accepted
    if not accepted:
        assert {"40o.x", "40n.s"} <= report.families()
    assert report.totals["integrality_energy_gap_j"] == pytest.approx(delta * e)


def test_energy_unit_does_not_change_the_solution_of_a_well_scaled_instance():
    inst = tiny()
    joules = om.solve_highs(om.build_eq40_model(inst, energy_unit_j=1.0))
    scaled = om.solve_highs(om.build_eq40_model(inst))
    assert joules.objective == pytest.approx(scaled.objective)
    assert scaled.settings["energy_unit_j"] == pytest.approx(1e-3)


# ---------------------------------------------------------------------------
# 3. A feasible point and one mutation per constraint
# ---------------------------------------------------------------------------
# Decisions of the hand solution (1-based (i, n, j, m)): in TTI 1 user 1 uses
# subcarrier 2 with MCS 2 (2 packets, 0.02 J) and user 2 uses subcarrier 1
# with MCS 1 (1 packet, 0.02 J); in TTI 2 user 1 uses subcarrier 1 with MCS 1
# (0.01 J) and user 2 uses subcarrier 2 with MCS 1 (0.02 J).
HAND_X = ((1, 2, 1, 2), (1, 1, 2, 1), (2, 1, 1, 1), (2, 2, 2, 1))
HAND_S = ((2, 1), (1, 1))


def decisions(inst, entries=HAND_X, service=HAND_S):
    x = np.zeros((inst.T, inst.N, inst.J, inst.M))
    for i, n, j, m in entries:
        x[i - 1, n - 1, j - 1, m - 1] = 1.0
    return x, np.asarray(service, dtype=float)


def rich(**overrides):
    """The tiny instance with energy that never binds (isolates the buffer and radio rows)."""

    values = dict(harvest_j=(0.1, 0.1), battery_capacity_j=1.0)
    values.update(overrides)
    return tiny(**values)


def constraint_families(violations):
    return {v.family for v in violations if v.family.startswith("40") or v.family == "x.disabled"}


def test_hand_point_is_feasible_with_the_expected_states():
    inst = tiny()
    sol = om.derive_states(inst, *decisions(inst))
    np.testing.assert_array_equal(sol.d, 0)
    np.testing.assert_array_equal(sol.z, 0)
    np.testing.assert_array_equal(sol.Q, [[0, 1], [1, 0]])
    np.testing.assert_allclose(sol.b, [0.01, 0.0], atol=1e-12)
    np.testing.assert_allclose(sol.omega, 0.0)
    model = om.build_eq40_model(inst)
    assert model.check(model.vector(sol)) == []
    report = om.verify_solution(inst, sol)
    assert report.ok, report.violations
    assert report.totals["objective"] == pytest.approx(2.0)


def _mutated(inst, mutate):
    sol = om.derive_states(inst, *decisions(inst))
    return mutate(inst, sol)


def _with(sol, **arrays):
    return om.Eq40Solution(**{**sol.as_dict(), **arrays})


def _redo(inst, x, s, omega=None):
    return om.derive_states(inst, x, s, omega)


def m_40b(inst, sol):  # a second (user, MCS) pair on subcarrier 2 of TTI 1
    x, s = decisions(inst)
    x[0, 1, 1, 0] = 1.0
    return _redo(inst, x, s)


def m_40c(inst, sol):  # two packets for user 2 in TTI 1 with only 100 bits
    x, s = decisions(inst)
    s[0, 1], s[1, 1], x[1, 1, 1, 0] = 2, 0, 0.0
    return _redo(inst, x, s)


def m_40d(inst, sol):  # serve 2 packets when 1 is queued (implied by (40e) with Q >= 0)
    x, s = decisions(inst)
    x[1, 1, 1, 0], x[1, 1, 1, 1], s[1, 1] = 0.0, 1.0, 2
    return _redo(inst, x, s)


def m_40e(inst, sol):  # final queue inconsistent with the balance
    Q = sol.Q.copy()
    Q[1, 0] = 0
    return _with(sol, Q=Q)


def m_40f_lower(inst, sol):  # refuse more than queued plus arrived (forces (40h) as well)
    d, z = sol.d.copy(), sol.z.copy()
    d[1, 1], z[1, 1] = 2, 1
    Q = sol.Q.copy()
    Q[1, 1] = sol.Q[0, 1] + inst.arrivals[1, 1] - d[1, 1] - sol.s[1, 1]
    return _with(sol, d=d, z=z, Q=Q)


def _overflow(inst):
    """User 1 keeps one packet after TTI 1, so 1 + 2 arrivals overflow F = 2 in TTI 2."""

    x, s = decisions(inst)
    s[0, 0] = 1
    return _redo(inst, x, s)


def m_overflow_not_refused(inst, sol):  # (40f.upper) and (40g) are the same inequality
    sol = _overflow(inst)
    d, z, Q = sol.d.copy(), sol.z.copy(), sol.Q.copy()
    d[1, 0], z[1, 0] = 0, 0
    Q[1, 0] = sol.Q[0, 0] + inst.arrivals[1, 0] - sol.s[1, 0]
    return _with(sol, d=d, z=z, Q=Q)


def m_40h(inst, sol):  # exact excess refused but indicator left at 0
    sol = _overflow(inst)
    z = sol.z.copy()
    z[1, 0] = 0
    return _with(sol, z=z)


def m_40i(inst, sol):  # voluntary drop: refuse 2 packets when the excess is 1
    sol = _overflow(inst)
    d, Q = sol.d.copy(), sol.Q.copy()
    d[1, 0] = 2
    Q[1, 0] = sol.Q[0, 0] + inst.arrivals[1, 0] - d[1, 0] - sol.s[1, 0]
    return _with(sol, d=d, Q=Q)


def m_40j(inst, sol):  # subcarrier kept for user 2 in TTI 2 while serving nothing
    x, s = decisions(inst)
    s[1, 1] = 0
    return _redo(inst, x, s)


def m_40k_lower(inst, sol):  # discard more than harvested (implied by (40m) with b >= 0)
    x, s = decisions(inst)
    omega = np.array([0.15, 0.0])
    return _redo(inst, x, s, omega)


def m_40l(inst, sol):  # battery level inconsistent with the energy balance
    b = sol.b.copy()
    b[1] += 0.01
    return _with(sol, b=b)


MUTATIONS = {
    # target: (instance factory, mutation, every family that must be reported)
    "40b": (rich, m_40b, {"40b"}),
    "40c": (rich, m_40c, {"40c"}),
    "40d": (rich, m_40d, {"40d", "40n.Q"}),
    "40e": (rich, m_40e, {"40e"}),
    "40f.lower": (rich, m_40f_lower, {"40f.lower", "40d", "40h", "40i", "40n.Q"}),
    "40f.upper": (rich, m_overflow_not_refused, {"40f.upper", "40g"}),
    "40g": (rich, m_overflow_not_refused, {"40f.upper", "40g"}),
    "40h": (rich, m_40h, {"40h"}),
    "40i": (rich, m_40i, {"40i"}),
    "40j": (rich, m_40j, {"40j"}),
    "40k.lower": (rich, m_40k_lower, {"40k.lower", "40m.omega", "40m.b"}),
    "40l": (rich, m_40l, {"40l"}),
}


@pytest.mark.parametrize("target", sorted(MUTATIONS))
def test_each_constraint_detects_its_own_violation(target):
    factory, mutate, expected = MUTATIONS[target]
    inst = factory()
    base = om.derive_states(inst, *decisions(inst))
    model = om.build_eq40_model(inst)
    assert model.check(model.vector(base)) == []
    bad = _mutated(inst, mutate)
    from_matrix = constraint_families(model.check(model.vector(bad)))
    from_formulas = constraint_families(om.verify_solution(inst, bad).violations)
    assert target in from_matrix
    assert from_matrix == expected
    assert from_formulas == from_matrix


def test_40k_upper_storage_limit_applies_before_transmission():
    # Bmax = 0.14 J: after TTI 1, b1 = 0.06 J; 0.06 + 0.1 J harvested exceeds Bmax,
    # so 0.02 J must be discarded even though 0.03 J is spent in TTI 2.
    inst = rich(battery_capacity_j=0.14)
    model = om.build_eq40_model(inst)
    base = om.derive_states(inst, *decisions(inst))
    np.testing.assert_allclose(base.omega, [0.0, 0.02], atol=1e-12)
    assert model.check(model.vector(base)) == []
    x, s = decisions(inst)
    bad = om.derive_states(inst, x, s, omega=np.array([0.0, 0.0]))
    assert bad.b[1] == pytest.approx(0.13)  # still within [0, Bmax] at the end of the TTI
    assert constraint_families(model.check(model.vector(bad))) == {"40k.upper"}
    assert constraint_families(om.verify_solution(inst, bad).violations) == {"40k.upper"}


def test_40m_harvest_discard_cannot_exceed_the_harvest():
    inst = rich(initial_battery_j=0.5)
    x, s = decisions(inst)
    bad = om.derive_states(inst, x, s, omega=np.array([0.11, 0.0]))
    model = om.build_eq40_model(inst)
    assert constraint_families(model.check(model.vector(bad))) == {"40m.omega"}
    assert constraint_families(om.verify_solution(inst, bad).violations) == {"40m.omega"}


def test_40m_energy_causality_no_borrowing_from_the_future():
    # Tight energy: 0.05 J available in TTI 1; MCS 2 for user 2 on subcarrier 1 costs 0.08 J.
    inst = tiny()
    x, s = decisions(inst)
    x[0, 0, 1, 0], x[0, 0, 1, 1], s[0, 1] = 0.0, 1.0, 2
    x[1, 1, 1, 0], s[1, 1] = 0.0, 0
    bad = om.derive_states(inst, x, s)
    assert bad.b[0] == pytest.approx(-0.05)
    model = om.build_eq40_model(inst)
    # The negative battery of TTI 1 also leaves nothing to store from in TTI 2.
    assert constraint_families(model.check(model.vector(bad))) == {"40m.b", "40k.lower"}
    assert constraint_families(om.verify_solution(inst, bad).violations) == {"40m.b", "40k.lower"}


@pytest.mark.parametrize(
    "kind, family",
    [("s", "40n.s"), ("d", "40n.d"), ("Q", "40n.Q"), ("x", "40o.x"), ("z", "40o.z")],
)
def test_40n_40o_integrality_is_checked(kind, family):
    inst = rich()
    model = om.build_eq40_model(inst)
    v = model.vector(om.derive_states(inst, *decisions(inst)))
    col = getattr(model.index, kind).ravel()[0]
    v[col] += 0.5 if v[col] < 0.5 else -0.5
    assert family in {viol.family for viol in model.check(v)}
    sol = model.solution(v)
    assert family in {viol.family for viol in om.verify_solution(inst, sol).violations}


def test_40n_queue_above_buffer_capacity_is_a_bound_violation():
    inst = rich()
    model = om.build_eq40_model(inst)
    sol = om.derive_states(inst, *decisions(inst))
    Q = sol.Q.copy()
    Q[1, 1] = inst.buffer_capacity[1] + 1
    bad = _with(sol, Q=Q)
    assert "40n.Q" in {v.family for v in model.check(model.vector(bad))}
    assert "40n.Q" in {v.family for v in om.verify_solution(inst, bad).violations}


def test_allocation_on_a_disabled_link_is_rejected():
    inst = rich()
    model = om.build_eq40_model(inst)
    x, s = decisions(inst)
    x[1, 1, 0, 0] = 1.0  # (i=2, n=2, j=1) has zero gain
    bad = om.derive_states(inst, x, s)
    assert "x.disabled" in constraint_families(model.check(model.vector(bad)))
    assert "x.disabled" in constraint_families(om.verify_solution(inst, bad).violations)


def test_doc_a_battery_example_does_not_force_consumption():
    # Document A, Section 8.5: b0 = 0, Bmax = 10 J, H1 = H2 = 8 J, no packets.
    inst = om.Eq40Instance(
        tau_s=0.01, rates_bps=(10_000.0,), snr_thresholds=(1.0,), gains=np.ones((2, 1, 1)), noise_power_w=1.0,
        harvest_j=(8.0, 8.0), battery_capacity_j=10.0, initial_battery_j=0.0, packet_size_bits=100.0,
        arrivals=np.zeros((2, 1)), buffer_capacity=(1,), initial_queue=(0,),
    )
    model = om.build_eq40_model(inst)
    x, s = np.zeros((2, 1, 1, 1)), np.zeros((2, 1))
    stored = om.derive_states(inst, x, s, omega=np.array([0.0, 6.0]))
    np.testing.assert_allclose(stored.b, [8.0, 10.0])
    assert model.check(model.vector(stored)) == []
    overfull = om.derive_states(inst, x, s, omega=np.array([0.0, 0.0]))
    assert constraint_families(model.check(model.vector(overfull))) == {"40k.upper", "40m.b"}
    greedy = om.derive_states(inst, x, s)  # omega = None: store as much as fits
    np.testing.assert_allclose(greedy.omega, [0.0, 6.0])


# ---------------------------------------------------------------------------
# 4. Solving: HiGHS, exhaustive enumeration and behaviour
# ---------------------------------------------------------------------------


def test_highs_reaches_the_hand_optimum_of_the_tight_instance():
    inst = tiny()
    record = om.solve_highs(om.build_eq40_model(inst))
    assert record.status == "optimal"
    assert record.objective == pytest.approx(2.0)
    assert record.n_variables == 36 and record.n_constraints == 46
    report = om.verify_solution(inst, record.solution)
    assert report.ok, report.violations
    assert report.totals["drops"] == 0 and report.totals["backlog"] == 2
    value, oracle = om.brute_force_optimum(inst)
    assert value == pytest.approx(2.0)
    assert om.verify_solution(inst, oracle).ok


def single_cell(**overrides):
    values = dict(
        tau_s=0.01, rates_bps=(10_000.0, 20_000.0), snr_thresholds=(1.0, 4.0), gains=np.ones((1, 1, 1)),
        noise_power_w=1.0, harvest_j=(1.0,), battery_capacity_j=2.0, initial_battery_j=0.0,
        packet_size_bits=100.0, arrivals=np.zeros((1, 1)), buffer_capacity=(2,), initial_queue=(2,),
    )
    values.update(overrides)
    return om.Eq40Instance(**values)


def test_one_subcarrier_serves_one_user_per_tti():
    inst = single_cell(gains=np.ones((1, 1, 2)), arrivals=np.zeros((1, 2)), buffer_capacity=(2, 2),
                       initial_queue=(2, 2))
    sol = om.solve_highs(om.build_eq40_model(inst)).solution
    assert sol.x[0, 0].sum() == pytest.approx(1.0)
    assert sorted(np.round(sol.s[0]).tolist()) == [0, 2]


def test_user_without_an_enabled_link_is_never_served():
    gains = np.array([[[1.0, 0.0], [1.0, 0.0]]])  # user 2 disabled on both subcarriers
    inst = single_cell(gains=gains, arrivals=np.zeros((1, 2)), buffer_capacity=(2, 2), initial_queue=(2, 2))
    sol = om.solve_highs(om.build_eq40_model(inst)).solution
    assert sol.x[0, :, 1, :].sum() == 0 and sol.s[0, 1] == 0
    assert sol.s[0, 0] == pytest.approx(2.0)


def test_mcs_choice_follows_the_energy_available():
    # Two packets queued: MCS 2 carries both for 0.04 J, MCS 1 carries one for 0.01 J.
    plenty = om.solve_highs(om.build_eq40_model(single_cell(harvest_j=(0.05,)))).solution
    assert plenty.x[0, 0, 0, 1] == pytest.approx(1.0) and plenty.s[0, 0] == pytest.approx(2.0)
    scarce = om.solve_highs(om.build_eq40_model(single_cell(harvest_j=(0.03,)))).solution
    assert scarce.x[0, 0, 0, 0] == pytest.approx(1.0) and scarce.s[0, 0] == pytest.approx(1.0)


def test_no_subcarrier_and_no_energy_without_packets():
    inst = single_cell(initial_queue=(0,), arrivals=np.zeros((1, 1)))
    record = om.solve_highs(om.build_eq40_model(inst))
    assert record.solution.x.sum() == 0 and record.solution.s.sum() == 0
    assert om.verify_solution(inst, record.solution).totals["energy_used_j"] == 0.0


def test_empty_battery_blocks_transmission_and_overflow_is_dropped():
    inst = single_cell(harvest_j=(0.0,), arrivals=np.array([[1]]))
    record = om.solve_highs(om.build_eq40_model(inst))
    sol = record.solution
    assert sol.x.sum() == 0 and sol.s.sum() == 0
    assert sol.d[0, 0] == pytest.approx(1.0)  # Q0 + A - F = 2 + 1 - 2
    assert record.objective == pytest.approx(inst.drop_weight * 1 + 2)


def test_future_energy_cannot_be_spent_earlier():
    inst = single_cell(gains=np.ones((2, 1, 1)), harvest_j=(0.0, 1.0), arrivals=np.zeros((2, 1)))
    sol = om.solve_highs(om.build_eq40_model(inst)).solution
    assert sol.x[0].sum() == 0 and sol.s[0, 0] == 0
    assert sol.s[1, 0] == pytest.approx(2.0)


def test_energy_balance_eq35_and_packet_conservation_hold():
    inst = tiny()
    report = om.verify_solution(inst, om.solve_highs(om.build_eq40_model(inst)).solution)
    assert abs(report.totals["energy_balance_residual_j"]) < 1e-9
    assert report.totals["packet_balance_residual"] == 0


def lexicographic_instance():
    # One subcarrier per TTI, energy plentiful. User 1 (F = 1) holds one packet and
    # receives one more in TTI 2; user 2 (F = 3) holds three. Serving user 2 first
    # removes more packets but forces one drop of user 1.
    return om.Eq40Instance(
        tau_s=0.01, rates_bps=(10_000.0, 20_000.0), snr_thresholds=(1.0, 4.0), gains=np.ones((2, 1, 2)),
        noise_power_w=1.0, harvest_j=(1.0, 1.0), battery_capacity_j=2.0, initial_battery_j=0.0,
        packet_size_bits=100.0, arrivals=((0, 0), (1, 0)), buffer_capacity=(1, 3), initial_queue=(1, 3),
    )


def test_omega_gives_the_lexicographic_optimum():
    inst = lexicographic_instance()
    model = om.build_eq40_model(inst)
    weighted = om.verify_solution(inst, om.solve_highs(model).solution).totals
    assert (weighted["drops"], weighted["backlog"]) == (0, 5)
    two_stage = om.solve_highs_lexicographic(model)
    staged = om.verify_solution(inst, two_stage.solution).totals
    assert (staged["drops"], staged["backlog"]) == (0, 5)
    # With weight 1 on the drops, the backlog-friendly plan with one drop wins (1 + 3 < 5).
    unit = om.solve_highs(model, drop_weight_override=1.0)
    unit_totals = om.verify_solution(inst, unit.solution).totals
    assert (unit_totals["drops"], unit_totals["backlog"]) == (1, 3)
    assert unit.settings["drop_weight"] == 1.0 and "override" in unit.settings["note"]


def random_instance(rng, *, T=None, N=None, J=None, M=None):
    """Synthetic tiny instance (shared with scripts/validate_eq40.py)."""

    return op.random_tiny_fixture(rng, T=T, N=N, J=J, M=M)


@pytest.mark.parametrize("seed", range(40))
def test_highs_matches_exhaustive_enumeration(seed):
    rng = np.random.default_rng(seed)
    inst = random_instance(rng, T=3 if seed % 5 == 0 else None, N=1 if seed % 5 == 0 else None)
    model = om.build_eq40_model(inst)
    record = om.solve_highs(model)
    value, oracle = om.brute_force_optimum(inst)
    assert record.status == "optimal"
    assert record.objective == pytest.approx(value, abs=1e-6)
    assert om.verify_solution(inst, record.solution).ok
    assert om.verify_solution(inst, oracle).ok
    assert model.check(model.vector(oracle)) == []
    staged = om.verify_solution(inst, om.solve_highs_lexicographic(model).solution).totals
    weighted = om.verify_solution(inst, record.solution).totals
    assert (staged["drops"], staged["backlog"]) == (weighted["drops"], weighted["backlog"])


@pytest.mark.parametrize("seed", range(15))
def test_time_convention_matches_the_buffer_simulator(seed):
    rng = np.random.default_rng(100 + seed)
    inst = random_instance(rng, T=3)
    sol = om.solve_highs(om.build_eq40_model(inst)).solution
    replay = om.replay_with_buffer_simulator(inst, sol)
    assert replay.consistent, replay.mismatches
    assert len(replay.outcomes) == inst.T + 1  # one leading zero-service step


def test_buffer_replay_flags_a_wrong_drop():
    inst = rich()
    sol = _overflow(inst)
    assert om.replay_with_buffer_simulator(inst, sol).consistent
    d = sol.d.copy()
    d[1, 0] = 0
    replay = om.replay_with_buffer_simulator(inst, _with(sol, d=d))
    assert not replay.consistent
    assert any("dropped" in message for message in replay.mismatches)


def test_trajectory_reports_every_tti_and_user():
    inst = tiny()
    sol = om.solve_highs(om.build_eq40_model(inst)).solution
    traj = om.trajectory(inst, sol)
    assert len(traj["users"]) == inst.T * inst.J and len(traj["battery"]) == inst.T
    first = traj["users"][0]
    assert first["queue_start"] == 1 and first["arrivals"] == 1
    assert first["queue_end"] == first["queue_start"] + first["arrivals"] - first["dropped"] - first["served"]
    for row in traj["battery"]:
        assert row["battery_end_j"] == pytest.approx(
            row["battery_start_j"] + row["harvest_j"] - row["not_stored_j"] - row["energy_used_j"])


def test_instance_round_trips_through_a_json_record():
    import json

    inst = tiny()
    again = om.Eq40Instance.from_dict(json.loads(json.dumps(inst.to_dict())))
    for name in ("rates_bps", "snr_thresholds", "gains", "harvest_j", "arrivals", "buffer_capacity",
                 "initial_queue", "energy_j"):
        np.testing.assert_array_equal(getattr(again, name), getattr(inst, name))
    assert again.tau_s == inst.tau_s and again.drop_weight == inst.drop_weight


def test_solve_record_is_json_serialisable():
    import json

    record = om.solve_highs(om.build_eq40_model(tiny()), time_limit_s=10.0, mip_rel_gap=0.0)
    payload = json.loads(json.dumps(record.to_dict()))
    for key in ("solver", "solver_version", "status", "objective", "best_bound", "mip_gap", "wall_time_s",
                "n_variables", "n_constraints", "n_binary", "n_general_integer", "n_continuous", "n_nonzeros",
                "settings", "peak_rss_mb"):
        assert key in payload
    assert payload["settings"]["time_limit_s"] == 10.0 and payload["settings"]["mip_rel_gap"] == 0.0


def test_brute_force_refuses_large_instances():
    rng = np.random.default_rng(0)
    big = random_instance(rng, T=4, N=3, J=3, M=2)
    with pytest.raises(ValueError, match="too large"):
        om.brute_force_optimum(big, max_assignments=10_000)

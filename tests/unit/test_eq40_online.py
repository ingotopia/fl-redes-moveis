"""Online (rolling-horizon) control with the Eq. (40) MILP: timing, information, execution and consistency.

Every numerical instance in this file is a synthetic test fixture, not an
experimental scenario. The fixtures use two resource blocks, two users and two
MCSs: with ``tau = 0.01 s`` the MCSs carry 100 and 200 bits per assignment and,
with ``ell = 100`` bits, one and two packets; with unit gains and unit noise the
assignments cost 0.01 J and 0.04 J (Eqs. (2)-(3)).

Timing under test (supervisor's revision of 6 December 2026): at the end of TTI
``t`` the controller observes ``Q_t`` and ``b_t`` and plans TTIs ``t+1..t+H``;
only TTI ``t+1`` is executed. Inside TTI ``t+1`` the arrivals are admitted
(tail drop) before any transmission, so a transmission during ``t+1`` cannot
recover packets dropped at the start of ``t+1``.
"""

from __future__ import annotations

import numpy as np
import pytest

from fl_downlink import eq40_online as eo
from fl_downlink import ofdma_milp as om

TAU = 0.01  # s
RATES = (10_000.0, 20_000.0)  # bit/s -> 100 and 200 bits per assignment
GAMMAS = (1.0, 4.0)  # linear
NOISE = 1.0  # W
N, J, M = 2, 2, 2


def instance(T: int = 6, *, arrivals=None, gains=None, harvest=None, battery_capacity: float = 1.0,
             initial_battery: float = 0.5, buffer_capacity=(3, 3), initial_queue=(0, 0),
             packet: float = 100.0) -> om.Eq40Instance:
    return om.Eq40Instance(
        tau_s=TAU, rates_bps=RATES, snr_thresholds=GAMMAS,
        gains=np.ones((T, N, J)) if gains is None else np.asarray(gains, dtype=float),
        noise_power_w=NOISE,
        harvest_j=np.full(T, 1.0) if harvest is None else np.asarray(harvest, dtype=float),
        battery_capacity_j=battery_capacity, initial_battery_j=initial_battery, packet_size_bits=packet,
        arrivals=np.zeros((T, J), dtype=int) if arrivals is None else np.asarray(arrivals, dtype=int),
        buffer_capacity=buffer_capacity, initial_queue=initial_queue,
    )


def truth(*, large_scale_gain=(1.0, 1.0), mean_harvest_j: float = 1.0, **kwargs) -> eo.OnlineTruth:
    return eo.OnlineTruth.from_instance(instance(**kwargs), large_scale_gain=np.asarray(large_scale_gain),
                                        mean_harvest_j=mean_harvest_j)


def assignment(*entries) -> np.ndarray:
    """``x`` of one TTI, shape (N, J, M), from 1-based (n, j, m) triples."""

    x = np.zeros((N, J, M), dtype=int)
    for n, j, m in entries:
        x[n - 1, j - 1, m - 1] = 1
    return x


HIGHS = eo.highs_solver(mip_rel_gap=0.0)

# A congested pattern: two RBs carry at most four packets per TTI.
BURSTY = [[2, 1], [3, 0], [0, 4], [1, 1], [3, 3], [0, 2], [2, 0], [1, 3]]


class RecordingPolicy:
    """Transmits nothing and keeps every information set it receives."""

    name = "recording"

    def __init__(self) -> None:
        self.seen: list[eo.InformationSet] = []

    def plan(self, info: eo.InformationSet) -> eo.Plan:
        self.seen.append(info)
        return eo.Plan.idle(info)


class FixedFirstStepPolicy:
    """Always gives every resource block to one user at the top MCS (a deterministic test policy)."""

    name = "fixed"

    def __init__(self, user: int) -> None:
        self.user = user

    def plan(self, info: eo.InformationSet) -> eo.Plan:
        x = np.zeros((1, info.N, info.J, info.M), dtype=int)
        x[0, :, self.user, -1] = 1
        capacity = int(np.floor(info.N * info.tau_s * info.rates_bps[-1] / info.packet_size_bits + 1e-9))
        s = np.zeros((1, info.J), dtype=int)
        s[0, self.user] = min(int(info.queue[self.user]), capacity)
        if s[0, self.user] == 0:
            x[:] = 0
        return eo.Plan(x=x, s=s, record={"policy": "fixed"})


class SpyForecaster:
    name = "spy"

    def __init__(self) -> None:
        self.histories: list[np.ndarray] = []

    def forecast(self, history: np.ndarray, horizon: int) -> np.ndarray:
        self.histories.append(np.array(history, copy=True))
        return np.ones((horizon, history.shape[1]), dtype=int)


# ---------------------------------------------------------------------------
# 1. One TTI of execution: admission before service, truncation, fill, energy
# ---------------------------------------------------------------------------


def test_drops_of_a_tti_are_fixed_before_its_service():
    tr = truth(T=1, arrivals=[[2, 0]], initial_queue=(3, 1))
    idle = (np.zeros((N, J, M), dtype=int), np.zeros(J, dtype=int))
    full = (assignment((1, 1, 2), (2, 1, 2)), np.array([4, 0]))
    outcomes = [eo.execute_tti(tr, 0, queue=np.array([3, 1]), battery_j=0.5, x=x, s=s, rule="truncate")
                for x, s in (idle, full)]
    for out in outcomes:
        assert out.drops.tolist() == [2, 0]  # 3 + 2 - 3, decided before any transmission
        assert out.admitted.tolist() == [3, 1]
        assert out.overflow.tolist() == [1, 0]
    # Four packets of capacity serve the three admitted packets; the two dropped ones are not recovered.
    assert outcomes[1].served.tolist() == [3, 0]
    assert outcomes[1].queue_end.tolist() == [0, 1]


def test_truncation_serves_at_most_the_admitted_queue_and_releases_idle_users():
    tr = truth(T=1, arrivals=[[0, 0]], initial_queue=(1, 0))
    x = assignment((1, 1, 2), (2, 2, 1))
    out = eo.execute_tti(tr, 0, queue=np.array([1, 0]), battery_j=0.5, x=x, s=np.array([2, 1]), rule="truncate")
    assert out.served.tolist() == [1, 0]
    assert out.x[:, 1, :].sum() == 0  # (40j): no resource block for a user with nothing to send
    assert out.x[0, 0, 1] == 1
    assert out.energy_used_j == pytest.approx(0.04)
    assert out.corrections["truncated_users"] == 2
    assert out.corrections["released_users"] == 1


def test_fill_rule_uses_the_allocated_bits_but_never_more_than_admitted():
    tr = truth(T=1, arrivals=[[2, 0]], initial_queue=(3, 0), buffer_capacity=(5, 3))
    x = assignment((1, 1, 2), (2, 1, 2))  # 400 bits: four packets
    common = dict(queue=np.array([3, 0]), battery_j=0.5, x=x, s=np.array([1, 0]))
    assert eo.execute_tti(tr, 0, rule="truncate", **common).served.tolist() == [1, 0]
    filled = eo.execute_tti(tr, 0, rule="fill", **common)
    assert filled.served.tolist() == [4, 0]
    assert filled.corrections["filled_packets"] == 3


def test_energy_correction_removes_the_most_expensive_assignments_first():
    gains = np.array([[[1.0, 1.0], [0.5, 1.0]]])  # RB 2 costs user 1 twice as much
    tr = truth(T=1, gains=gains, harvest=[0.05], initial_battery=0.0, initial_queue=(3, 0))
    x = assignment((1, 1, 2), (2, 1, 2))  # 0.04 J + 0.08 J > 0.05 J available
    out = eo.execute_tti(tr, 0, queue=np.array([3, 0]), battery_j=0.0, x=x, s=np.array([3, 0]), rule="truncate")
    assert out.x[1].sum() == 0 and out.x[0, 0, 1] == 1
    assert out.served.tolist() == [2, 0]
    assert out.energy_used_j == pytest.approx(0.04)
    assert out.battery_end_j == pytest.approx(0.01)
    assert out.corrections["energy_removed_assignments"] == 1


def test_harvest_that_does_not_fit_is_discarded_before_transmission():
    tr = truth(T=1, harvest=[0.8], battery_capacity=1.0, initial_battery=0.5)
    out = eo.execute_tti(tr, 0, queue=np.zeros(J, dtype=int), battery_j=0.5, x=np.zeros((N, J, M), dtype=int),
                         s=np.zeros(J, dtype=int), rule="truncate")
    assert out.discarded_j == pytest.approx(0.3)
    assert out.energy_available_j == pytest.approx(1.0)
    assert out.battery_end_j == pytest.approx(1.0)


@pytest.mark.parametrize("x, s, message", [
    (assignment((1, 1, 1), (1, 2, 1)), [1, 1], "40b"),
    (assignment((1, 1, 1)), [2, 0], "40c"),
    (assignment((1, 1, 1)), [-1, 0], "non-negative"),
])
def test_physically_impossible_plans_are_rejected(x, s, message):
    tr = truth(T=1, initial_queue=(3, 3))
    with pytest.raises(eo.InfeasiblePlan, match=message):
        eo.execute_tti(tr, 0, queue=np.array([3, 3]), battery_j=0.5, x=x, s=np.array(s), rule="truncate")


def test_a_plan_on_a_disabled_link_is_rejected():
    gains = np.array([[[0.0, 1.0], [1.0, 1.0]]])
    tr = truth(T=1, gains=gains, initial_queue=(3, 3))
    with pytest.raises(eo.InfeasiblePlan, match="disabled"):
        eo.execute_tti(tr, 0, queue=np.array([3, 3]), battery_j=0.5, x=assignment((1, 1, 1)), s=np.array([1, 0]),
                       rule="truncate")


def test_unknown_execution_rule_is_rejected():
    tr = truth(T=1)
    with pytest.raises(ValueError, match="rule"):
        eo.execute_tti(tr, 0, queue=np.zeros(J, dtype=int), battery_j=0.5, x=np.zeros((N, J, M), dtype=int),
                       s=np.zeros(J, dtype=int), rule="greedy")


def test_energy_diagnostics_flag_users_that_cannot_send_a_packet():
    gains = np.array([[[1.0, 0.1], [1.0, 0.1]]])  # user 2 needs 0.1 J for one packet at MCS 1
    tr = truth(T=1, gains=gains, harvest=[0.05], initial_battery=0.0, arrivals=[[1, 1]])
    out = eo.execute_tti(tr, 0, queue=np.zeros(J, dtype=int), battery_j=0.0, x=np.zeros((N, J, M), dtype=int),
                         s=np.zeros(J, dtype=int), rule="truncate")
    assert out.min_packet_energy_j[0] == pytest.approx(0.01)
    assert out.min_packet_energy_j[1] == pytest.approx(0.1)
    assert out.user_unavailable.tolist() == [False, True]
    assert out.energy_limited


# ---------------------------------------------------------------------------
# 2. Information sets: what each policy may see at the end of TTI t
# ---------------------------------------------------------------------------


def test_information_set_holds_the_state_at_the_end_of_the_previous_tti():
    tr = truth(T=7, arrivals=BURSTY[:7], initial_queue=(1, 2), initial_battery=0.3)
    policy = RecordingPolicy()
    run = eo.run_online(tr, policy, steps=5, horizon=3, arrival_info="none")
    assert [info.epoch for info in policy.seen] == [0, 1, 2, 3, 4]
    assert policy.seen[0].queue.tolist() == [1, 2]
    assert policy.seen[0].battery_j == pytest.approx(0.3)
    for k in range(1, 5):
        assert policy.seen[k].queue.tolist() == run.trajectory["queue"][k - 1].tolist()
        assert policy.seen[k].battery_j == pytest.approx(run.trajectory["battery_j"][k - 1])


def test_no_information_sees_zero_arrivals_and_perfect_information_sees_the_true_window():
    tr = truth(T=7, arrivals=BURSTY[:7])
    for source, expected in (("none", lambda k: np.zeros((3, J))), ("perfect", lambda k: np.array(BURSTY[k:k + 3]))):
        policy = RecordingPolicy()
        eo.run_online(tr, policy, steps=5, horizon=3, arrival_info=source)
        for k, info in enumerate(policy.seen):
            assert info.arrival_source == source
            assert np.array_equal(info.arrivals, expected(k))
            assert not info.arrivals.flags.writeable


def test_forecasters_receive_only_the_arrivals_already_realised():
    tr = truth(T=7, arrivals=BURSTY[:7])
    spy = SpyForecaster()
    policy = RecordingPolicy()
    eo.run_online(tr, policy, steps=5, horizon=3, arrival_info=spy)
    assert [h.shape for h in spy.histories] == [(k, J) for k in range(5)]
    for k, history in enumerate(spy.histories):
        assert np.array_equal(history, np.array(BURSTY[:k]).reshape(k, J))
    assert all(np.array_equal(info.arrivals, np.ones((3, J))) for info in policy.seen)
    assert policy.seen[0].arrival_source == "forecast:spy"


@pytest.mark.parametrize("bad", [np.full((3, J), -1), np.full((3, J), 0.5), np.zeros((2, J))])
def test_invalid_forecasts_are_rejected(bad):
    class Bad:
        name = "bad"

        def forecast(self, history, horizon):
            return bad

    with pytest.raises(ValueError, match="forecast"):
        eo.run_online(truth(T=7, arrivals=BURSTY[:7]), RecordingPolicy(), steps=5, horizon=3, arrival_info=Bad())


def test_oracle_and_causal_channel_and_energy_information():
    gains = np.random.default_rng(0).uniform(0.5, 2.0, (6, N, J))
    harvest = np.linspace(0.1, 0.6, 6)
    tr = truth(T=6, gains=gains, harvest=harvest, large_scale_gain=(1.5, 0.7), mean_harvest_j=0.25)
    oracle, causal = RecordingPolicy(), RecordingPolicy()
    eo.run_online(tr, oracle, steps=4, horizon=3, arrival_info="none", channel_info="oracle")
    eo.run_online(tr, causal, steps=4, horizon=3, arrival_info="none", channel_info="causal")
    for k in range(4):
        assert np.array_equal(oracle.seen[k].gains, gains[k:k + 3])
        assert np.array_equal(oracle.seen[k].harvest_j, harvest[k:k + 3])
        assert np.allclose(causal.seen[k].gains, np.broadcast_to([1.5, 0.7], (3, N, J)))
        assert np.allclose(causal.seen[k].harvest_j, 0.25)
        assert causal.seen[k].channel_source == "causal"


def test_receding_horizon_needs_lookahead_data_and_shrinking_horizon_does_not():
    tr = truth(T=5, arrivals=BURSTY[:5])
    with pytest.raises(ValueError, match="lookahead"):
        eo.run_online(tr, RecordingPolicy(), steps=5, horizon=3, arrival_info="perfect")
    policy = RecordingPolicy()
    eo.run_online(tr, policy, steps=5, horizon=3, arrival_info="perfect", horizon_mode="shrinking")
    assert [info.horizon for info in policy.seen] == [3, 3, 3, 2, 1]


def test_window_instance_starts_from_the_observed_state():
    tr = truth(T=7, arrivals=BURSTY[:7], initial_queue=(2, 1), initial_battery=0.4)
    policy = RecordingPolicy()
    eo.run_online(tr, policy, steps=1, horizon=3, arrival_info="perfect")
    window = policy.seen[0].window_instance()
    assert window.T == 3
    assert window.initial_queue.tolist() == [2, 1]
    assert window.initial_battery_j == pytest.approx(0.4)
    assert np.array_equal(window.arrivals, np.array(BURSTY[:3]))
    assert window.drop_weight == 1 + 3 * 6  # Eq. (38) of the window


# ---------------------------------------------------------------------------
# 3. Leakage: decisions never depend on data the policy may not see
# ---------------------------------------------------------------------------


def _executed(run):
    return run.trajectory["x"], run.trajectory["served"]


@pytest.mark.parametrize("source, horizon", [("none", 3), ("perfect", 1), ("perfect", 3)])
def test_decisions_do_not_depend_on_arrivals_beyond_the_information_window(source, horizon):
    change = 4  # truths differ from TTI index 4 on
    base = np.array(BURSTY)
    other = base.copy()
    other[change:] = [[3, 3]] * (len(base) - change)
    runs = [eo.run_online(eo.OnlineTruth.from_instance(instance(T=8, arrivals=a), large_scale_gain=np.ones(J),
                                                      mean_harvest_j=1.0),
                          eo.MilpPolicy(HIGHS), steps=8 - horizon + 1, horizon=horizon, arrival_info=source)
            for a in (base, other)]
    # The decision for TTI k is taken at the end of TTI k - 1 from arrivals k..k+H-1 at most (none: nothing).
    last_blind = change if source == "none" else change - horizon
    for (x1, s1), (x2, s2) in [(_executed(runs[0]), _executed(runs[1]))]:
        assert np.array_equal(x1[:last_blind + 1], x2[:last_blind + 1])
        assert np.array_equal(s1[:last_blind + 1], s2[:last_blind + 1])
    assert np.array_equal(runs[0].trajectory["drops"][:change], runs[1].trajectory["drops"][:change])


# ---------------------------------------------------------------------------
# 4. Whole runs: conservation, feasibility, optimality and reproducibility
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def congested():
    return eo.OnlineTruth.from_instance(
        instance(T=8, arrivals=BURSTY, harvest=[0.05, 0.0, 0.08, 0.0, 0.1, 0.0, 0.06, 0.02], battery_capacity=0.1,
                 initial_battery=0.0, buffer_capacity=(2, 3), initial_queue=(1, 0)),
        large_scale_gain=np.ones(J), mean_harvest_j=0.04)


POLICIES = {
    "milp-none": (lambda: eo.MilpPolicy(HIGHS), "none"),
    "milp-perfect": (lambda: eo.MilpPolicy(HIGHS), "perfect"),
    "lqf": (lambda: eo.LongestQueueFirstPolicy(), "none"),
}


@pytest.mark.parametrize("name", sorted(POLICIES))
def test_packets_and_energy_are_conserved(congested, name):
    make, source = POLICIES[name]
    run = eo.run_online(congested, make(), steps=6, horizon=3, arrival_info=source)
    tr = run.trajectory
    q0 = congested.initial_queue
    assert np.array_equal(q0 + tr["arrivals"].sum(axis=0),
                          tr["drops"].sum(axis=0) + tr["served"].sum(axis=0) + tr["queue"][-1])
    b0 = congested.initial_battery_j
    assert b0 + tr["harvest_j"].sum() == pytest.approx(
        tr["discarded_j"].sum() + tr["energy_used_j"].sum() + tr["battery_j"][-1], abs=1e-12)


@pytest.mark.parametrize("name", sorted(POLICIES))
def test_executed_trajectory_is_a_feasible_point_of_eq40_on_the_realised_data(congested, name):
    make, source = POLICIES[name]
    run = eo.run_online(congested, make(), steps=6, horizon=3, arrival_info=source)
    report = om.verify_solution(congested.prefix(6), run.executed_solution())
    assert report.ok, report.violations[:5]


@pytest.mark.parametrize("rule", ["truncate", "fill"])
def test_shrinking_horizon_with_perfect_information_attains_the_offline_optimum(congested, rule):
    """Principle of optimality: re-solving the remaining horizon from the realised state loses nothing."""

    offline = om.solve_highs(om.build_eq40_model(congested.prefix(8)), mip_rel_gap=0.0)
    assert offline.status == "optimal"
    run = eo.run_online(congested, eo.MilpPolicy(HIGHS), steps=8, horizon=8, arrival_info="perfect",
                        horizon_mode="shrinking", execution=rule)
    summary = run.summary()
    assert summary["online_objective"] == round(offline.objective)
    assert summary["corrections_total"] == 0


def test_perfect_information_with_oracle_channel_needs_no_correction(congested):
    run = eo.run_online(congested, eo.MilpPolicy(HIGHS), steps=6, horizon=3, arrival_info="perfect")
    assert run.summary()["corrections_total"] == 0


def test_runs_are_reproducible(congested):
    runs = [eo.run_online(congested, eo.MilpPolicy(HIGHS), steps=6, horizon=3, arrival_info="none")
            for _ in range(2)]
    assert runs[0].digest() == runs[1].digest()
    assert all(np.array_equal(runs[0].trajectory[key], runs[1].trajectory[key]) for key in runs[0].trajectory)


def test_summary_metrics_match_the_trajectory(congested):
    run = eo.run_online(congested, eo.LongestQueueFirstPolicy(), steps=6, horizon=1, arrival_info="none")
    tr, s = run.trajectory, run.summary()
    assert s["arrivals_total"] == int(tr["arrivals"].sum())
    assert s["drops_total"] == int(tr["drops"].sum())
    assert s["served_total"] == int(tr["served"].sum())
    assert s["backlog_sum"] == int(tr["queue"].sum())
    assert s["drop_rate"] == pytest.approx(s["drops_total"] / s["arrivals_total"])
    assert s["backlog_mean"] == pytest.approx(s["backlog_sum"] / 6)
    omega = 1 + 6 * int(congested.buffer_capacity.sum())
    assert s["online_objective"] == omega * s["drops_total"] + s["backlog_sum"]
    assert s["steps"] == 6 and s["horizon"] == 1 and s["policy"] == "lqf"


def test_solver_records_are_kept_for_every_decision(congested):
    run = eo.run_online(congested, eo.MilpPolicy(HIGHS), steps=4, horizon=3, arrival_info="perfect")
    assert len(run.decisions) == 4
    assert all(d["status"] == "optimal" for d in run.decisions)
    assert all(d["wall_time_s"] >= 0 and d["window_digest"] for d in run.decisions)
    s = run.summary()
    assert s["solves"] == 4 and s["solves_not_optimal"] == 0 and s["fallbacks"] == 0


def test_a_failed_solve_falls_back_to_no_transmission_and_is_recorded(congested):
    def failing(model):
        return om.SolveRecord(solver="none", solver_version="", status="limit_no_solution", raw_status="test",
                              objective=None, best_bound=None, mip_gap=None, wall_time_s=0.0, n_variables=0,
                              n_constraints=0, n_binary=0, n_general_integer=0, n_continuous=0, n_nonzeros=0,
                              n_fixed=0, settings={})

    run = eo.run_online(congested, eo.MilpPolicy(failing), steps=3, horizon=2, arrival_info="perfect")
    assert run.trajectory["served"].sum() == 0 and run.trajectory["x"].sum() == 0
    assert run.summary()["fallbacks"] == 3
    assert all(d["fallback"] for d in run.decisions)


# ---------------------------------------------------------------------------
# 5. The longest-queue-first reference on resource blocks
# ---------------------------------------------------------------------------


def _info(queue, *, battery=1.0, harvest=1.0, gains=None) -> eo.InformationSet:
    tr = truth(T=1, initial_queue=tuple(queue), initial_battery=min(battery, 1.0), buffer_capacity=(5, 5),
               gains=None if gains is None else gains[None], harvest=[harvest])
    policy = RecordingPolicy()
    eo.run_online(tr, policy, steps=1, horizon=1, arrival_info="none")
    return policy.seen[0]


def test_lqf_gives_each_resource_block_to_the_longest_remaining_queue():
    plan = eo.LongestQueueFirstPolicy().plan(_info((1, 3)))
    # RB 1 -> user 2 (3 packets; MCS 2 carries 2), then remaining (1, 1): tie -> user 1.
    assert plan.x[0, 0, 1, 1] == 1 and plan.x[0, 1, 0, 1] == 1
    assert plan.s[0].tolist() == [1, 2]


def test_lqf_never_plans_more_than_queued_and_stops_when_queues_are_covered():
    plan = eo.LongestQueueFirstPolicy().plan(_info((1, 0)))
    assert plan.s[0].tolist() == [1, 0]
    assert plan.x[0].sum() == 1  # the second RB stays idle


def test_lqf_respects_the_energy_it_expects_to_have():
    # 0.05 J available: MCS 2 (0.04 J) once, then only MCS 1 (0.01 J) fits.
    plan = eo.LongestQueueFirstPolicy().plan(_info((4, 0), battery=0.0, harvest=0.05))
    assert plan.x[0, 0, 0, 1] == 1 and plan.x[0, 1, 0, 0] == 1
    assert plan.s[0].tolist() == [3, 0]
    assert plan.x[0].sum(axis=(1, 2)).max() <= 1  # (40b)


# ---------------------------------------------------------------------------
# 6. First-decision regret under perfect information (value-of-information diagnostic)
# ---------------------------------------------------------------------------


def test_first_decision_regret_counts_drops_a_blind_decision_makes_unavoidable():
    # One resource block (two packets at MCS 2); a burst for user 1 arrives in TTI 2.
    tr = eo.OnlineTruth.from_instance(
        om.Eq40Instance(tau_s=TAU, rates_bps=RATES, snr_thresholds=GAMMAS, gains=np.ones((3, 1, 2)),
                        noise_power_w=NOISE, harvest_j=np.ones(3), battery_capacity_j=1.0, initial_battery_j=0.5,
                        packet_size_bits=100.0, arrivals=[[0, 0], [2, 0], [0, 0]], buffer_capacity=(2, 2),
                        initial_queue=(1, 1)),
        large_scale_gain=np.ones(2), mean_harvest_j=1.0)
    blind = eo.run_online(tr, FixedFirstStepPolicy(user=1), steps=1, horizon=2, arrival_info="none",
                          regret_horizon=2, regret_solver=HIGHS)
    first = blind.regret[0]
    assert first["optimal_drops"] == 0 and first["fixed_drops"] == 1
    assert first["regret_drops"] == 1 and first["decision_differs"]
    informed = eo.run_online(tr, eo.MilpPolicy(HIGHS), steps=1, horizon=2, arrival_info="perfect",
                             regret_horizon=2, regret_solver=HIGHS)
    assert informed.regret[0]["regret_drops"] == 0 and informed.regret[0]["regret_objective"] == 0
    assert blind.summary()["regret_epochs"] == 1 and informed.summary()["regret_epochs"] == 0


def test_regret_of_a_perfect_information_policy_is_zero_at_every_epoch(congested):
    run = eo.run_online(congested, eo.MilpPolicy(HIGHS), steps=5, horizon=3, arrival_info="perfect",
                        regret_horizon=3, regret_solver=HIGHS)
    assert [r["regret_objective"] for r in run.regret] == [0] * 5


# ---------------------------------------------------------------------------
# 7. CPLEX (WSL2 only): the same consistency with the main solver, and determinism
# ---------------------------------------------------------------------------


@pytest.mark.requires_cplex
def test_cplex_shrinking_horizon_attains_the_offline_optimum_and_repeats_exactly(congested):
    solver = eo.cplex_solver(det_time_limit_ticks=14_000.0)
    offline = om.solve_cplex(om.build_eq40_model(congested.prefix(8)), mip_rel_gap=0.0, mip_abs_gap=0.0, threads=1)
    assert offline.status == "optimal"
    runs = [eo.run_online(congested, eo.MilpPolicy(solver), steps=8, horizon=8, arrival_info="perfect",
                          horizon_mode="shrinking") for _ in range(2)]
    assert runs[0].summary()["online_objective"] == round(offline.objective)
    assert runs[0].digest() == runs[1].digest()
    assert all(d["status"] == "optimal" for d in runs[0].decisions)


# ---------------------------------------------------------------------------
# 8. Proven optimality: CPLEX stops with "optimal_tolerance" at an absolute gap below 1
# ---------------------------------------------------------------------------


def _record(status, objective, bound, solution):
    return om.SolveRecord(solver="test", solver_version="", status=status, raw_status=status, objective=objective,
                          best_bound=bound, mip_gap=None, wall_time_s=0.0, n_variables=0, n_constraints=0, n_binary=0,
                          n_general_integer=0, n_continuous=0, n_nonzeros=0, n_fixed=0, settings={}, solution=solution)


@pytest.mark.parametrize("status, bound, proven", [
    ("optimal", None, True),
    ("optimal_tolerance", "objective - 0.5", True),  # integer objective: a gap below 1 proves optimality
    ("optimal_tolerance", "objective - 1.0", False),
    ("limit_feasible", "objective - 0.5", False),
])
def test_solves_are_counted_as_proven_optimal_only_when_the_gap_proves_it(congested, status, bound, proven):
    def solver(model):
        best = om.solve_highs(model, mip_rel_gap=0.0)
        value = None if bound is None else eval(bound, {"objective": best.objective})
        return _record(status, best.objective, value, best.solution)

    run = eo.run_online(congested, eo.MilpPolicy(solver), steps=2, horizon=2, arrival_info="perfect")
    assert all(d["proven_optimal"] is proven for d in run.decisions)
    assert run.summary()["solves_not_optimal"] == (0 if proven else 2)


def test_online_controller_drives_the_cplex_adapter_with_a_tick_limit(congested, monkeypatch):
    """Data flow only: the CPLEX stand-in (tests/unit/_fake_cplex.py) solves with HiGHS."""

    import _fake_cplex

    _fake_cplex.install(monkeypatch)
    solver = eo.cplex_solver(det_time_limit_ticks=14_000.0)
    run = eo.run_online(congested, eo.MilpPolicy(solver), steps=3, horizon=3, arrival_info="perfect")
    reference = eo.run_online(congested, eo.MilpPolicy(HIGHS), steps=3, horizon=3, arrival_info="perfect")
    assert all(d["solver"] == "cplex" and d["proven_optimal"] for d in run.decisions)
    assert run.summary()["drops_total"] == reference.summary()["drops_total"]
    assert run.settings["solver"]["det_time_limit_ticks"] == 14_000.0
    assert run.settings["solver"]["mip_abs_gap"] == 0.0 and run.settings["solver"]["threads"] == 1


# ---------------------------------------------------------------------------
# 9. Interrupted solves: are the planned drops proven minimal? (rule of 7 December 2026)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("margin, expected", [(0.5, True), (-0.5, False)])
def test_an_interrupted_solve_proves_its_planned_drops_when_the_bound_clears_omega_d_minus_one(congested, margin,
                                                                                              expected):
    """Every solution with fewer drops has an objective of at most Omega*D - 1, so a bound above it rules them out."""

    def interrupted(model):
        best = om.solve_highs(model, mip_rel_gap=0.0)
        planned = round(float(best.solution.d.sum()))
        bound = model.instance.drop_weight * planned - 1 + margin
        return _record("limit_feasible", best.objective, bound, best.solution)

    run = eo.run_online(congested, eo.MilpPolicy(interrupted), steps=3, horizon=3, arrival_info="perfect")
    assert all(not d["proven_optimal"] for d in run.decisions)
    assert all(d["drops_proven"] is expected for d in run.decisions)
    assert all(d["drop_weight"] == 1 + 3 * 5 and d["planned_drops"] >= 0 for d in run.decisions)
    summary = run.summary()
    assert summary["solves_interrupted"] == 3
    assert summary["solves_interrupted_drops_proven"] == (3 if expected else 0)


def test_a_proven_optimal_solve_also_proves_its_drops(congested):
    run = eo.run_online(congested, eo.MilpPolicy(HIGHS), steps=2, horizon=3, arrival_info="perfect")
    assert all(d["proven_optimal"] and d["drops_proven"] for d in run.decisions)
    assert run.summary()["solves_interrupted"] == 0


def test_modules_record_the_source_they_were_imported_from():
    import hashlib
    from pathlib import Path

    from fl_downlink import eq40_online_experiments as ex

    assert eo.SOURCE_SHA256 == hashlib.sha256(Path(eo.__file__).read_bytes()).hexdigest()
    assert ex.stale_modules() == []


def test_a_module_changed_on_disk_after_import_is_reported_stale(monkeypatch):
    from fl_downlink import eq40_online_experiments as ex

    monkeypatch.setattr(eo, "SOURCE_SHA256", "0" * 64)
    assert ex.stale_modules() == ["fl_downlink.eq40_online"]


def test_cplex_deterministic_limit_statuses_are_labelled_as_limits():
    assert om._CPLEX_STATUS[131] == "limit_feasible"
    assert om._CPLEX_STATUS[132] == "limit_no_solution"

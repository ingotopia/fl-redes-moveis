"""Buffer simulator: packet conservation, physical limits, policies and hand-checked examples."""

from __future__ import annotations

import numpy as np
import pytest

from fl_downlink import buffers as b

CFG = b.BufferConfig(n_users=3, buffer_capacity=(5, 5, 5), service_capacity=4)


def test_hand_computed_single_step():
    sim = b.BufferSimulator(CFG, initial_queue=[3, 0, 5])
    out = sim.step([2, 0, 2], [4, 1, 3])
    # user 1: 3 - 2 + 4 = 5 (fits); user 2: 0 + 1; user 3: 5 - 2 + 3 = 6 > 5 -> one packet dropped
    np.testing.assert_array_equal(out.queue_after, [5, 1, 5])
    np.testing.assert_array_equal(out.dropped, [0, 0, 1])
    np.testing.assert_array_equal(out.admitted, [4, 1, 2])
    assert out.next_state.tti == 1


def test_hand_computed_trajectory_with_fixed_priority():
    cfg = b.BufferConfig(n_users=2, buffer_capacity=(3, 3), service_capacity=2)
    arrivals = np.array([[2, 2], [2, 2], [0, 0], [0, 0]])
    trace = b.simulate(cfg, b.FixedPriorityPolicy(order=(0, 1)), arrivals)
    # epoch 0: Q=[0,0], s=[0,0], A=[2,2] -> Q=[2,2]
    # epoch 1: s=[2,0] -> [0,2] + [2,2] = [2,4] -> drop 1 for user 2 -> Q=[2,3]
    # epoch 2: s=[2,0] -> [0,3] -> Q=[0,3]
    # epoch 3: s=[0,2] -> Q=[0,1]
    np.testing.assert_array_equal(trace.queue, [[0, 0], [2, 2], [2, 3], [0, 3], [0, 1]])
    np.testing.assert_array_equal(trace.dropped.sum(axis=0), [0, 1])
    np.testing.assert_array_equal(trace.served.sum(axis=0), [4, 2])
    assert not np.any(b.conservation_residual(trace))


def test_service_cannot_exceed_queue_capacity_or_link_limits():
    sim = b.BufferSimulator(CFG, initial_queue=[1, 1, 1])
    with pytest.raises(b.InfeasibleDecision):
        sim.step([2, 0, 0], [0, 0, 0])  # more than queued: packets that have not arrived
    with pytest.raises(b.InfeasibleDecision):
        b.BufferSimulator(b.BufferConfig(3, (5, 5, 5), 2), initial_queue=[3, 3, 3]).step([1, 1, 1], [0, 0, 0])
    with pytest.raises(b.InfeasibleDecision):
        sim.step([-1, 0, 0], [0, 0, 0])
    capped = b.BufferSimulator(b.BufferConfig(3, (5, 5, 5), 9, per_user_cap=(1, 1, 1)), initial_queue=[3, 3, 3])
    with pytest.raises(b.InfeasibleDecision):
        capped.step([2, 0, 0], [0, 0, 0])


@pytest.mark.parametrize("policy", b.STANDARD_POLICIES, ids=lambda p: p.name)
@pytest.mark.parametrize("load", [0.3, 0.95, 1.6])
def test_invariants_hold_for_every_policy(policy, load):
    cfg = b.BufferConfig(n_users=3, buffer_capacity=(6, 10, 4), service_capacity=7)
    arrivals = b.poisson_arrivals(np.array([0.2, 0.3, 0.5]) * 7 * load, 500, seed=1)
    trace = b.simulate(cfg, policy, arrivals, initial_queue=[2, 0, 4])
    assert np.all(trace.queue >= 0) and np.all(trace.queue <= np.array(cfg.buffer_capacity))
    assert np.all(trace.served <= trace.queue[:-1])
    assert np.all(trace.served.sum(axis=1) <= trace.capacity)
    assert np.all(trace.dropped >= 0) and np.all(trace.dropped <= trace.arrivals)
    assert not np.any(b.conservation_residual(trace))
    # drops happen only when the buffer is full after admission
    full = trace.queue[1:] == np.array(cfg.buffer_capacity)
    assert np.all(full[trace.dropped > 0])
    summary = b.summarise(trace, cfg)
    assert summary["conservation_residual_max"] == 0
    assert summary["transmitted"] + summary["dropped"] + summary["packets_queued_at_end"] == \
        summary["arrived"] + 6


@pytest.mark.parametrize("policy", [b.FixedPriorityPolicy(), b.RoundRobinPolicy(), b.LongestQueueFirstPolicy()],
                         ids=lambda p: p.name)
def test_work_conserving_policies_use_capacity_when_backlogged(policy):
    cfg = b.BufferConfig(n_users=3, buffer_capacity=(50, 50, 50), service_capacity=5)
    arrivals = b.deterministic_arrivals([3.0, 3.0, 3.0], 60)
    trace = b.simulate(cfg, policy, arrivals)
    backlog = trace.queue[:-1].sum(axis=1)
    np.testing.assert_array_equal(trace.served.sum(axis=1), np.minimum(backlog, 5))


def test_no_arrivals_empties_the_queue_and_stays_empty():
    trace = b.simulate(CFG, b.RoundRobinPolicy(), np.zeros((10, 3), dtype=int), initial_queue=[5, 5, 5])
    assert trace.queue[-1].sum() == 0 and trace.dropped.sum() == 0
    assert trace.served.sum() == 15


def test_zero_capacity_serves_nothing_and_drops_overflow():
    cfg = b.BufferConfig(n_users=3, buffer_capacity=(2, 2, 2), service_capacity=0)
    trace = b.simulate(cfg, b.LongestQueueFirstPolicy(), np.ones((5, 3), dtype=int))
    assert trace.served.sum() == 0
    np.testing.assert_array_equal(trace.queue[-1], [2, 2, 2])
    assert trace.dropped.sum() == 15 - 6


def test_saturation_drop_rate_approaches_excess_load():
    cfg = b.BufferConfig(n_users=1, buffer_capacity=(10,), service_capacity=2)
    trace = b.simulate(cfg, b.FixedPriorityPolicy(order=(0,)), b.deterministic_arrivals([4.0], 2000))
    summary = b.summarise(trace, cfg)
    assert summary["drop_rate"] == pytest.approx(0.5, abs=0.01)
    assert summary["capacity_utilisation"] == pytest.approx(1.0, abs=0.002)


def test_policies_are_deterministic():
    cfg = b.BufferConfig(n_users=3, buffer_capacity=(8, 8, 8), service_capacity=5)
    arrivals = b.poisson_arrivals([1.5, 2.0, 2.5], 300, seed=4)
    for policy in b.STANDARD_POLICIES:
        first, second = b.simulate(cfg, policy, arrivals), b.simulate(cfg, policy, arrivals)
        np.testing.assert_array_equal(first.served, second.served)


def test_policy_specific_behaviour():
    state = b.BufferState(tti=0, queue=np.array([5, 1, 3]))
    np.testing.assert_array_equal(b.FixedPriorityPolicy().decide(state, CFG, 4), [4, 0, 0])
    np.testing.assert_array_equal(b.LongestQueueFirstPolicy().decide(state, CFG, 4), [3, 0, 1])
    np.testing.assert_array_equal(b.RoundRobinPolicy().decide(state, CFG, 4), [2, 1, 1])
    np.testing.assert_array_equal(b.StaticEqualSharePolicy().decide(state, CFG, 4), [2, 1, 1])
    np.testing.assert_array_equal(b.StaticEqualSharePolicy().decide(b.BufferState(0, [0, 0, 9]), CFG, 4), [0, 0, 1])


def test_fifo_delay_measurement_by_hand():
    cfg = b.BufferConfig(n_users=1, buffer_capacity=(10,), service_capacity=1)
    sim = b.BufferSimulator(cfg)
    sim.step([0], [2])        # two packets arrive at the end of interval 0 (label 1)
    first = sim.step([1], [0])  # interval 1: one served immediately -> delay 0
    second = sim.step([1], [0])  # interval 2: second packet waited one TTI -> delay 1
    assert first.served_delays == ((0, 0, 1),) and second.served_delays == ((0, 1, 1),)
    trace = b.simulate(cfg, b.FixedPriorityPolicy(order=(0,)), np.array([[2], [0], [0], [0]]))
    summary = b.summarise(trace, cfg)
    assert summary["mean_delay_tti"] == pytest.approx(0.5) and summary["p95_delay_tti"] == 1


def test_resource_block_decisions():
    grid = b.ResourceGrid(n_resource_blocks=4, packets_per_block=(1.0, 0.5, 2.0))
    cfg = b.BufferConfig(n_users=3, buffer_capacity=(9, 9, 9), service_capacity=100, resource_grid=grid)
    sim = b.BufferSimulator(cfg, initial_queue=[5, 5, 1])
    out = sim.step_allocation([1, 2, 1], [0, 0, 0])
    np.testing.assert_array_equal(out.served, [1, 1, 1])  # user 3 limited by its queue
    with pytest.raises(b.InfeasibleDecision):
        sim.step_allocation([2, 2, 1], [0, 0, 0])


def test_deterministic_arrivals_have_exact_long_run_rates():
    arrivals = b.deterministic_arrivals([0.3, 1.25, 2.0], 1000)
    np.testing.assert_array_equal(arrivals.sum(axis=0), [300, 1250, 2000])
    assert arrivals.dtype == np.int64 and np.all(arrivals >= 0)


def test_network_simulator_advances_stations_together():
    net = b.NetworkSimulator({"BS1": CFG, "BS2": CFG})
    outcomes = net.step({"BS1": [0, 0, 0], "BS2": [0, 0, 0]}, {"BS1": [1, 2, 3], "BS2": [0, 0, 1]})
    np.testing.assert_array_equal(outcomes["BS1"].queue_after, [1, 2, 3])
    assert set(net.states()) == {"BS1", "BS2"} and net.states()["BS2"].tti == 1


@pytest.mark.parametrize("policy", b.STANDARD_POLICIES, ids=lambda p: p.name)
@pytest.mark.parametrize("load", [0.5, 1.4])
def test_queue_time_identity_is_exact(policy, load):
    # sum_t Q_t = sum over served packets of (delay + 1) + ages of packets still queued
    cfg = b.BufferConfig(n_users=3, buffer_capacity=(6, 12, 4), service_capacity=6)
    arrivals = b.poisson_arrivals(np.array([0.2, 0.3, 0.5]) * 6 * load, 400, seed=11)
    trace = b.simulate(cfg, policy, arrivals, initial_queue=[3, 0, 4], start_tti=50)
    assert b.queue_time_identity_residual(trace) == 0


def test_queue_time_identity_by_hand():
    cfg = b.BufferConfig(n_users=1, buffer_capacity=(10,), service_capacity=1)
    trace = b.simulate(cfg, b.FixedPriorityPolicy(order=(0,)), np.array([[2], [0], [0]]))
    # Q = 0, 2, 1, 0 at epochs 0..3; delays 0 and 1 -> (0 + 1) + (1 + 1) = 3 = 0 + 2 + 1
    assert trace.queue[:-1].sum() == 3 and b.queue_time_identity_residual(trace) == 0
    censored = b.simulate(cfg, b.FixedPriorityPolicy(order=(0,)), np.array([[3], [0]]))
    # epochs 0..1 hold 0 + 3 packets; one served with delay 0 (counts 1), two still queued with age 1 each
    assert b.queue_time_identity_residual(censored) == 0


def test_user_summaries_add_up_to_the_totals():
    cfg = b.BufferConfig(n_users=3, buffer_capacity=(4, 8, 3), service_capacity=5)
    arrivals = b.poisson_arrivals([1.0, 2.0, 3.0], 300, seed=2)
    trace = b.simulate(cfg, b.FixedPriorityPolicy(), arrivals)
    users = b.summarise_users(trace, cfg, user_ids=(1, 2, 3))
    total = b.summarise(trace, cfg)
    assert [u["user_id"] for u in users] == [1, 2, 3]
    for key in ("arrived", "transmitted", "dropped", "packets_queued_at_end"):
        assert sum(u[key] for u in users) == total[key]
    for u, capacity in zip(users, cfg.buffer_capacity):
        assert u["buffer_capacity"] == capacity and u["max_queue"] <= capacity
        assert u["drop_rate"] == pytest.approx(u["dropped"] / u["arrived"])
    assert users[2]["drop_rate"] > users[0]["drop_rate"]  # the lowest-priority user loses most

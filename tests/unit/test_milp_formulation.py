"""MILP formulation of predictive buffer management (notebook 19), checked without CPLEX.

The reference for every check is the tail-drop dynamics of the simulator
(``fl_downlink.buffers``). Small instances are verified by exhaustive
enumeration; an open-source MILP solver (HiGHS through SciPy) is used only as
an independent cross-check of the matrix form.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from fl_downlink import buffers as b
from fl_downlink import forecasting as fc
from fl_downlink import milp as m
from fl_downlink import rolling_horizon as rh

EXAMPLE_A = dict(queue=[2, 1, 3], buffer_capacity=[3, 3, 3], capacity=[3], arrivals=[[2], [0], [1]])
# Relaxed model plans a voluntary drop: B = 2, empty buffer, C = (1, 1), forecasts (2, 2).
RELAXED_COUNTEREXAMPLE = dict(queue=[0], buffer_capacity=[2], capacity=[1, 1], arrivals=[[2, 2]])


def random_instance(rng, n_users=3, horizon=3, max_buffer=5, max_capacity=4, max_arrival=5, integral=True):
    buffers = rng.integers(1, max_buffer + 1, n_users)
    queue = np.array([rng.integers(0, bu + 1) for bu in buffers])
    capacity = rng.integers(0, max_capacity + 1, horizon)
    if integral:
        arrivals = rng.integers(0, max_arrival + 1, (n_users, horizon))
    else:
        arrivals = np.round(rng.uniform(0, max_arrival, (n_users, horizon)), 3)
    return m.PlanningInstance(queue=queue, buffer_capacity=buffers, capacity=capacity, arrivals=arrivals)


def random_feasible_plan(rng, instance):
    plan = np.zeros((instance.n_users, instance.horizon), dtype=np.int64)
    queue = np.asarray(instance.queue, dtype=np.float64)
    for k in range(instance.horizon):
        left = int(instance.capacity[k])
        for u in rng.permutation(instance.n_users):
            take = int(rng.integers(0, int(min(np.floor(queue[u] + 1e-9), left)) + 1))
            plan[u, k], left = take, left - take
        outcome = m.rollout(instance, np.hstack([plan[:, :k + 1], np.zeros((instance.n_users, instance.horizon - k - 1),
                                                                            dtype=np.int64)]))
        queue = outcome.queue[:, k + 1]
    return plan


# ---------------------------------------------------------------------------
# Instance and dynamics
# ---------------------------------------------------------------------------


def test_instance_rejects_inconsistent_data():
    good = dict(EXAMPLE_A)
    m.PlanningInstance(**good)
    for change in ({"arrivals": [[-1], [0], [1]]}, {"queue": [4, 1, 3]}, {"queue": [2.5, 1, 3]},
                   {"capacity": [3, 3]}, {"buffer_capacity": [3, 3]}, {"arrivals": [[np.nan], [0], [1]]}):
        with pytest.raises(ValueError):
            m.PlanningInstance(**{**good, **change})


def test_rollout_reproduces_the_hand_computed_example():
    instance = m.PlanningInstance(**EXAMPLE_A)
    idle = m.rollout(instance, [[0], [0], [0]])
    np.testing.assert_array_equal(idle.pre_drop[:, 0], [4, 1, 4])
    np.testing.assert_array_equal(idle.drops[:, 0], [1, 0, 1])
    np.testing.assert_array_equal(idle.queue[:, 1], [3, 1, 3])
    served = m.rollout(instance, [[1], [0], [1]])
    np.testing.assert_array_equal(served.drops[:, 0], [0, 0, 0])
    np.testing.assert_array_equal(served.queue[:, 1], [3, 1, 3])
    assert (served.total_drops, served.total_queue) == (0, 7)


@pytest.mark.parametrize("service", [[[3], [0], [0]], [[1], [1], [2]], [[-1], [0], [0]], [[0.5], [0], [0]]])
def test_rollout_rejects_infeasible_service(service):
    with pytest.raises(b.InfeasibleDecision):
        m.rollout(m.PlanningInstance(**EXAMPLE_A), service)


def test_rollout_checks_service_against_planned_queues():
    instance = m.PlanningInstance(queue=[1], buffer_capacity=[3], capacity=[2, 2], arrivals=[[0, 0]])
    m.rollout(instance, [[1, 0]])
    with pytest.raises(b.InfeasibleDecision):  # the only packet was already served at step 0
        m.rollout(instance, [[1, 1]])


def test_rollout_matches_the_simulator_on_random_integer_instances():
    rng = np.random.default_rng(19)
    for _ in range(300):
        instance = random_instance(rng)
        plan = random_feasible_plan(rng, instance)
        outcome = m.rollout(instance, plan)
        cfg = b.BufferConfig(n_users=instance.n_users, buffer_capacity=tuple(instance.buffer_capacity),
                             service_capacity=int(instance.capacity.max()))
        sim = b.BufferSimulator(cfg, initial_queue=instance.queue, start_tti=100)
        for k in range(instance.horizon):
            step = sim.step(plan[:, k], instance.arrivals[:, k], capacity=int(instance.capacity[k]))
            np.testing.assert_array_equal(step.queue_after, outcome.queue[:, k + 1])
            np.testing.assert_array_equal(step.dropped, outcome.drops[:, k])


def test_rollout_conserves_packets_and_respects_limits():
    rng = np.random.default_rng(7)
    for integral in (True, False):
        for _ in range(200):
            instance = random_instance(rng, integral=integral)
            plan = random_feasible_plan(rng, instance)
            r = m.rollout(instance, plan)
            q, s, a, d = r.queue, plan, instance.arrivals, r.drops
            np.testing.assert_allclose(q[:, 1:], q[:, :-1] - s + a - d, atol=1e-12)
            np.testing.assert_allclose(q[:, -1] - q[:, 0], a.sum(1) - s.sum(1) - d.sum(1), atol=1e-12)
            assert np.all(q >= -1e-12) and np.all(q <= instance.buffer_capacity[:, None] + 1e-12)
            assert np.all(s <= q[:, :-1] + 1e-12) and np.all(s.sum(0) <= instance.capacity)
            np.testing.assert_allclose(d, np.maximum(0, r.pre_drop - instance.buffer_capacity[:, None]), atol=1e-12)


# ---------------------------------------------------------------------------
# Linear model
# ---------------------------------------------------------------------------


def test_linear_model_dimensions_for_three_users_and_three_ttis():
    instance = random_instance(np.random.default_rng(1))
    model = m.build_linear_model(instance)
    assert model.n_variables == 36 and model.A_eq.shape == (9, 36) and model.A_ub.shape == (30, 36)
    assert len(set(model.names)) == 36
    kinds = {name.split("[")[0] for name in model.names}
    assert kinds == {"s", "q", "d", "z"}
    integer = {name.split("[")[0] for name, flag in zip(model.names, model.integrality) if flag}
    assert integer == {"s", "z"}
    relaxed = m.build_linear_model(instance, tail_drop="relaxed")
    assert relaxed.n_variables == 27 and relaxed.A_ub.shape == (12, 27)


def test_encoded_rollouts_are_feasible_and_objectives_agree():
    rng = np.random.default_rng(3)
    for integral in (True, False):
        for _ in range(200):
            instance = random_instance(rng, integral=integral)
            model = m.build_linear_model(instance)
            r = m.rollout(instance, random_feasible_plan(rng, instance))
            x = model.layout.encode(r)
            assert model.is_feasible(x)
            assert model.objective_value(x, "drops") == pytest.approx(r.total_drops)
            assert model.objective_value(x, "queue") == pytest.approx(r.total_queue)
            decoded = model.layout.decode(x)
            np.testing.assert_array_equal(decoded.service, r.service)
            np.testing.assert_allclose(decoded.queue, r.queue)
            np.testing.assert_allclose(decoded.drops, r.drops)


@pytest.mark.parametrize("n_users,horizon", [(1, 1), (1, 2), (2, 1), (2, 2)])
def test_tail_drop_linearisation_is_exact_on_every_integer_point(n_users, horizon):
    """Every integer (s, d, z) in a box: feasible for the MILP iff it reproduces tail drop."""

    rng = np.random.default_rng(100 + 10 * n_users + horizon)
    for _ in range(4):
        instance = random_instance(rng, n_users=n_users, horizon=horizon, max_buffer=2, max_capacity=2, max_arrival=2)
        model = m.build_linear_model(instance)
        points, truth = m.enumerate_integer_points(instance, model, drop_margin=1)
        feasible = model.feasible_mask(points)
        np.testing.assert_array_equal(feasible, truth)
        assert truth.any()


def test_relaxed_formulation_admits_a_voluntary_drop():
    instance = m.PlanningInstance(**RELAXED_COUNTEREXAMPLE)
    exact = m.solve_by_enumeration(instance)
    assert exact.best_value == (1, 4)
    relaxed_model = m.build_linear_model(instance, tail_drop="relaxed")
    points, _ = m.enumerate_integer_points(instance, relaxed_model, drop_margin=2)
    feasible = points[relaxed_model.feasible_mask(points)]
    values = sorted((relaxed_model.objective_value(x, "drops"), relaxed_model.objective_value(x, "queue"))
                    for x in feasible)
    assert values[0] == (1, 3)  # lexicographically better than any tail-drop plan
    best = feasible[[(relaxed_model.objective_value(x, "drops"), relaxed_model.objective_value(x, "queue"))
                     == (1, 3) for x in feasible]][0]
    plan = relaxed_model.layout.decode(best)
    assert plan.drops[0, 0] == 1 and plan.queue[0, 0] - plan.service[0, 0] + 2 <= 2  # dropped although it fitted


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------


def test_hand_example_has_three_lexicographic_optima():
    result = m.solve_by_enumeration(m.PlanningInstance(**EXAMPLE_A))
    assert result.best_value == (0, 6)
    assert sorted(map(lambda p: tuple(p[:, 0]), result.optimal_plans)) == [(1, 0, 2), (1, 1, 1), (2, 0, 1)]


def test_sufficient_drop_weight_reproduces_the_lexicographic_optimum():
    rng = np.random.default_rng(11)
    for _ in range(60):
        instance = random_instance(rng, max_buffer=3, max_capacity=3, max_arrival=3)
        weight = m.sufficient_drop_weight(instance)
        assert weight == instance.horizon * instance.buffer_capacity.sum() + 1
        lexicographic = m.solve_by_enumeration(instance)
        weighted = m.solve_by_enumeration(instance, m.Objective.weighted(weight))
        as_set = lambda plans: {p.tobytes() for p in plans}
        assert as_set(lexicographic.optimal_plans) == as_set(weighted.optimal_plans)


WEIGHTS_COUNTEREXAMPLE = dict(queue=[1, 1], buffer_capacity=[1, 1], capacity=[1, 1], arrivals=[[1, 0], [0, 0]])
HORIZON_EXAMPLE = dict(queue=[1, 1], buffer_capacity=[1, 2], capacity=[1, 1, 1], arrivals=[[0, 0, 0], [1, 1, 2]])


def test_equal_weights_trade_a_drop_for_less_queue():
    instance = m.PlanningInstance(**WEIGHTS_COUNTEREXAMPLE)
    lexicographic = m.solve_by_enumeration(instance)
    assert lexicographic.best_value == (0, 3)
    equal = m.solve_by_enumeration(instance, m.Objective.weighted(1.0, 1.0))
    assert equal.best_value == 2 and len(equal.optimal_plans) == 1
    plan = m.rollout(instance, equal.optimal_plans[0])
    assert (plan.total_drops, plan.total_queue) == (1, 1)  # one drop accepted to save two units of queue
    sufficient = m.Objective.weighted(m.sufficient_drop_weight(instance))
    assert m.solve_by_enumeration(instance, sufficient).best_value == 3.0  # 5 x 0 drops + 3


def test_three_step_horizon_resolves_a_tie_that_one_step_cannot():
    instance = m.PlanningInstance(**HORIZON_EXAMPLE)
    one_step = m.PlanningInstance(queue=[1, 1], buffer_capacity=[1, 2], capacity=[1], arrivals=[[0], [1]])
    myopic = m.solve_by_enumeration(one_step)
    assert myopic.best_value == (0, 2)
    assert {tuple(p[:, 0]) for p in myopic.optimal_plans} == {(1, 0), (0, 1)}  # indifferent at H = 1
    three = m.solve_by_enumeration(instance)
    assert three.best_value == (0, 7) and {tuple(p[:, 0]) for p in three.optimal_plans} == {(0, 1)}
    after_serving_user_1 = min((m.rollout(instance, p).total_drops, m.rollout(instance, p).total_queue)
                               for p in m.enumerate_service_plans(instance) if tuple(p[:, 0]) == (1, 0))
    assert after_serving_user_1 == (1, 6)  # the burst of user 2 at t + 3 can no longer fit
    assert tuple(m.EnumerationSolver().solve(one_step).first_decision) == (1, 0)  # reference tie-break


def test_sufficient_drop_weight_requires_integral_forecasts():
    instance = m.PlanningInstance(queue=[0], buffer_capacity=[2], capacity=[1], arrivals=[[0.4]])
    with pytest.raises(ValueError):
        m.sufficient_drop_weight(instance)


# ---------------------------------------------------------------------------
# Independent cross-check with an open-source MILP solver (HiGHS via SciPy)
# ---------------------------------------------------------------------------


def _highs(model, c, extra=None):
    milp = pytest.importorskip("scipy.optimize").milp
    problem = model.to_scipy(c)
    if extra is not None:
        from scipy.optimize import LinearConstraint
        problem["constraints"].append(LinearConstraint(extra[0][None, :], -np.inf, extra[1]))
    result = milp(**problem)
    assert result.status == 0, result.message
    return result.x


def test_highs_reproduces_the_enumeration_optimum():
    rng = np.random.default_rng(23)
    for integral in (True, False):
        for _ in range(25):
            instance = random_instance(rng, max_buffer=3, max_capacity=3, max_arrival=3, integral=integral)
            reference = m.solve_by_enumeration(instance)
            model = m.build_linear_model(instance)
            drops, queue = model.objectives["drops"], model.objectives["queue"]
            first = _highs(model, drops)                                        # stage 1: fewest drops
            x = _highs(model, queue, extra=(drops, drops @ first + 1e-7))       # stage 2: least occupancy
            assert drops @ x == pytest.approx(reference.best_value[0], abs=1e-6)
            assert queue @ x == pytest.approx(reference.best_value[1], abs=1e-6)
            plan = m.plan_from_solution(instance, model, x, solver="highs")
            m.check_plan(instance, plan)


# ---------------------------------------------------------------------------
# Interfaces for the future controller
# ---------------------------------------------------------------------------


def _context(queue=(1, 2, 3), counts=((1, 0, 2), (0, 1, 1), (2, 2, 0)), capacity=4, per_user_cap=None):
    counts = np.asarray(counts)
    block = fc.ForecastBlock(origin_tti=100, bs_id="BS1", users=(1, 2, 3), target_ttis=(101, 102, 103),
                             mean=counts + 0.25, counts=counts, checkpoint_ids=("toy",))
    config = b.BufferConfig(n_users=3, buffer_capacity=(5, 5, 5), service_capacity=capacity, per_user_cap=per_user_cap)
    return rh.DecisionContext(state=b.BufferState(100, np.asarray(queue)), forecasts=block, config=config,
                              capacity=capacity)


def test_instance_from_context_maps_state_forecasts_and_parameters():
    instance = m.instance_from_context(_context())
    np.testing.assert_array_equal(instance.queue, [1, 2, 3])
    np.testing.assert_array_equal(instance.buffer_capacity, [5, 5, 5])
    np.testing.assert_array_equal(instance.capacity, [4, 4, 4])
    np.testing.assert_array_equal(instance.arrivals, [[1, 0, 2], [0, 1, 1], [2, 2, 0]])
    assert instance.target_ttis == (101, 102, 103) and instance.users == (1, 2, 3) and instance.integral
    mean = m.instance_from_context(_context(), forecast="mean", horizon=2)
    np.testing.assert_allclose(mean.arrivals, [[1.25, 0.25], [0.25, 1.25], [2.25, 2.25]])
    assert mean.target_ttis == (101, 102) and not mean.integral
    with pytest.raises(ValueError):
        m.instance_from_context(_context(), horizon=4)
    with pytest.raises(ValueError):
        m.instance_from_context(_context(), forecast="median")


def test_per_user_link_limits_enter_the_formulation():
    instance = m.instance_from_context(_context(per_user_cap=(1, 1, 1)))
    np.testing.assert_array_equal(instance.per_user_cap, [1, 1, 1])
    with pytest.raises(b.InfeasibleDecision):
        m.rollout(instance, [[0, 0, 0], [2, 0, 0], [0, 0, 0]])
    model = m.build_linear_model(instance)
    assert model.upper[[model.layout.index("s", u, k) for u in range(3) for k in range(3)]].max() == 1


def test_resource_block_configurations_are_not_silently_accepted():
    context = _context()
    grid = b.BufferConfig(n_users=3, buffer_capacity=(5, 5, 5), service_capacity=4,
                          resource_grid=b.ResourceGrid(6, (1.0, 1.0, 2.0)))
    with pytest.raises(NotImplementedError):
        m.instance_from_context(rh.DecisionContext(context.state, context.forecasts, grid, 4))


def test_enumeration_solver_returns_a_consistent_deterministic_plan():
    instance = random_instance(np.random.default_rng(5), max_buffer=3, max_capacity=3, max_arrival=3)
    solver = m.EnumerationSolver()
    plan = solver.solve(instance, m.Objective())
    m.check_plan(instance, plan)
    assert (plan.total_drops, plan.total_queue) == m.solve_by_enumeration(instance).best_value
    again = solver.solve(instance, m.Objective())
    np.testing.assert_array_equal(plan.service, again.service)
    assert plan.status == "optimal" and plan.solver == "enumeration"
    np.testing.assert_array_equal(plan.first_decision, plan.service[:, 0])


def test_check_plan_rejects_inconsistent_plans():
    instance = m.PlanningInstance(**EXAMPLE_A)
    plan = m.EnumerationSolver().solve(instance, m.Objective())
    tampered = m.MilpPlan(service=plan.service, queue=plan.queue, drops=plan.drops + 1, overflow=plan.overflow,
                          total_drops=plan.total_drops + 3, total_queue=plan.total_queue, status="optimal",
                          solver="tampered")
    with pytest.raises(ValueError):
        m.check_plan(instance, tampered)


def test_milp_controller_runs_in_the_rolling_horizon_loop():
    origins = np.arange(100, 106)
    rows = [{"scenario": "toy", "seed": 1, "bs_id": "BS1", "user_id": u, "model": "toy", "checkpoint_id": "toy",
             "checkpoint_cutoff_tti": 100, "origin_tti": o, "target_tti": o + h, "horizon": h,
             "forecast": float((u + h + o) % 3)} for o in origins for u in (1, 2, 3) for h in (1, 2, 3)]
    import pandas as pd
    frame = pd.DataFrame(rows)
    frame["forecast_count"] = fc.to_counts(frame.forecast.to_numpy())
    provider = fc.ForecastProvider(frame[list(fc.OPTIMISER_COLUMNS)])
    realised_rows = [{"scenario": "toy", "seed": 1, "bs_id": "BS1", "user_id": u, "target_tti": t,
                      "observed_arrivals": (u * t) % 3} for t in range(101, 110) for u in (1, 2, 3)]
    realised = rh.RealisedArrivals(pd.DataFrame(realised_rows), scenario="toy", seed=1, bs_id="BS1")
    config = b.BufferConfig(n_users=3, buffer_capacity=(2, 2, 2), service_capacity=2)
    controller = m.MilpController(m.EnumerationSolver())
    record = rh.run_rolling_horizon(config, controller, provider, realised, scenario="toy", seed=1, model="toy",
                                    bs_id="BS1", origins=origins)
    assert len(controller.plans) == len(origins)
    decisions = record.epochs.pivot(index="origin_tti", columns="user_id", values="decision").to_numpy()
    np.testing.assert_array_equal(decisions, np.vstack([p.first_decision for p in controller.plans]))
    assert not np.any(b.conservation_residual(record.trace)) and b.queue_time_identity_residual(record.trace) == 0


def test_rollout_exposes_service_and_matches_enumerated_plans():
    instance = m.PlanningInstance(**RELAXED_COUNTEREXAMPLE)
    plans = list(m.enumerate_service_plans(instance))
    assert all(p.shape == (1, 2) for p in plans)
    assert sorted(tuple(p.ravel()) for p in plans) == [(0, 0), (0, 1)]
    assert {tuple(m.rollout(instance, p).service.ravel()) for p in plans} == {(0, 0), (0, 1)}
    assert len({p.tobytes() for p in plans}) == len(plans) == sum(1 for _ in itertools.islice(plans, None))

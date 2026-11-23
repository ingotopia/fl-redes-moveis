"""Rolling-horizon loop: information flow between forecasts, controller and simulator."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from fl_downlink import buffers as b
from fl_downlink import forecasting as fc
from fl_downlink import rolling_horizon as rh

CFG = b.BufferConfig(n_users=3, buffer_capacity=(6, 6, 6), service_capacity=4)
ORIGINS = np.arange(100, 112)
RUN = dict(scenario="abrupt", seed=7, model="toy", bs_id="BS1")


def toy_forecasts(origins, bs_id="BS1", users=(1, 2, 3), horizon=3):
    rows = []
    for origin in origins:
        for user in users:
            for h in range(1, horizon + 1):
                value = 0.5 * user + 0.25 * h + 0.01 * (origin % 7)
                rows.append({"scenario": "abrupt", "seed": 7, "bs_id": bs_id, "user_id": user, "model": "toy",
                             "checkpoint_id": "toy/ckpt", "checkpoint_cutoff_tti": int(origins[0]),
                             "origin_tti": int(origin), "target_tti": int(origin + h), "horizon": h,
                             "forecast": value})
    frame = pd.DataFrame(rows)
    frame["forecast_count"] = fc.to_counts(frame["forecast"].to_numpy())
    return frame[list(fc.OPTIMISER_COLUMNS)]


def toy_realised(first, last, shift_from=None, shift=0, bs_id="BS1"):
    rng = np.random.default_rng(0)
    rows = []
    for tti in range(first, last + 1):
        for user in (1, 2, 3):
            value = int(rng.poisson(1.2 * user)) + (shift if shift_from is not None and tti >= shift_from else 0)
            rows.append({"scenario": "abrupt", "seed": 7, "bs_id": bs_id, "user_id": user, "target_tti": tti,
                         "observed_arrivals": value})
    return pd.DataFrame(rows)


class Recording:
    """Controller wrapper that keeps every context it receives."""

    name = "recording"

    def __init__(self, inner):
        self.inner, self.contexts = inner, []

    def decide(self, context):
        self.contexts.append(context)
        return self.inner.decide(context)


def run(controller, realised_frame=None, provider_frame=None, initial_queue=(1, 2, 3), origins=ORIGINS):
    provider = fc.ForecastProvider(toy_forecasts(ORIGINS) if provider_frame is None else provider_frame)
    realised = rh.RealisedArrivals(toy_realised(101, 115) if realised_frame is None else realised_frame,
                                   scenario="abrupt", seed=7, bs_id="BS1")
    return rh.run_rolling_horizon(CFG, controller, provider, realised, origins=origins,
                                  initial_queue=initial_queue, **RUN)


def test_controller_sees_the_current_queue_and_the_forecasts_of_the_next_ttis():
    controller = Recording(rh.PolicyController(b.LongestQueueFirstPolicy()))
    record = run(controller)
    assert [c.state.tti for c in controller.contexts] == list(ORIGINS)
    for context in controller.contexts:
        assert context.forecasts.origin_tti == context.state.tti
        assert context.forecasts.target_ttis == tuple(context.state.tti + h for h in (1, 2, 3))
        assert context.forecasts.bs_id == "BS1" and context.forecasts.users == (1, 2, 3)
        assert context.capacity == CFG.service_capacity and context.config is CFG
    np.testing.assert_array_equal(controller.contexts[0].state.queue, [1, 2, 3])
    for outcome, context in zip(record.outcomes[:-1], controller.contexts[1:]):
        np.testing.assert_array_equal(outcome.queue_after, context.state.queue)


def test_simulator_applies_the_realised_arrivals_of_the_h1_target():
    frame = toy_realised(101, 115)
    record = run(rh.PolicyController(b.RoundRobinPolicy()), realised_frame=frame)
    epochs = record.epochs
    assert (epochs.arrival_tti == epochs.origin_tti + 1).all()
    assert (epochs.arrival_tti == epochs.target_tti_h1).all()
    merged = epochs.merge(frame, left_on=["user_id", "arrival_tti"], right_on=["user_id", "target_tti"])
    assert len(merged) == len(epochs)
    assert (merged.arrivals_applied == merged.observed_arrivals).all()


def test_forecasts_in_the_record_are_those_issued_at_the_epoch():
    frame = toy_forecasts(ORIGINS)
    record = run(rh.PolicyController(b.RoundRobinPolicy()), provider_frame=frame)
    for h in (1, 2, 3):
        expected = frame[frame.horizon == h].set_index(["origin_tti", "user_id"])["forecast"]
        got = record.epochs.set_index(["origin_tti", "user_id"])[f"forecast_h{h}"]
        pd.testing.assert_series_equal(got.sort_index(), expected.loc[got.index].sort_index(), check_names=False)


def test_decisions_never_depend_on_realised_arrivals_after_the_epoch():
    base = run(rh.PolicyController(b.LongestQueueFirstPolicy()), realised_frame=toy_realised(101, 115))
    altered = run(rh.PolicyController(b.LongestQueueFirstPolicy()),
                  realised_frame=toy_realised(101, 115, shift_from=106, shift=4))
    first, second = base.epochs, altered.epochs
    before = first.origin_tti < 106  # epoch t sees A_t at most, so epochs 100..105 cannot change
    np.testing.assert_array_equal(first[before].decision.to_numpy(), second[before].decision.to_numpy())
    assert not np.array_equal(first.queue_after.to_numpy(), second.queue_after.to_numpy())


def test_trace_obeys_conservation_and_the_queue_time_identity():
    record = run(rh.PolicyController(b.FixedPriorityPolicy()))
    assert not np.any(b.conservation_residual(record.trace))
    assert b.queue_time_identity_residual(record.trace) == 0
    assert b.summarise(record.trace, CFG)["steps"] == len(ORIGINS)


def test_mismatched_inputs_are_rejected():
    with pytest.raises(KeyError):  # forecasts exist for another base station only
        run(rh.PolicyController(b.RoundRobinPolicy()), provider_frame=toy_forecasts(ORIGINS, bs_id="BS2"))
    with pytest.raises(ValueError):  # forecasts missing for one user
        run(rh.PolicyController(b.RoundRobinPolicy()), provider_frame=toy_forecasts(ORIGINS, users=(1, 2)))
    with pytest.raises(ValueError):  # epochs must be consecutive
        run(rh.PolicyController(b.RoundRobinPolicy()), origins=np.array([100, 102, 103]))
    with pytest.raises(KeyError):  # realised arrivals missing for a TTI the simulator needs
        run(rh.PolicyController(b.RoundRobinPolicy()), realised_frame=toy_realised(101, 108))
    with pytest.raises(ValueError):
        rh.RealisedArrivals(toy_realised(101, 115).drop(columns="observed_arrivals"),
                            scenario="abrupt", seed=7, bs_id="BS1")


def test_infeasible_controller_decisions_are_not_corrected():
    class Overserve:
        name = "overserve"

        def decide(self, context):
            return context.state.queue + 1

    with pytest.raises(b.InfeasibleDecision):
        run(Overserve())


def test_the_controller_context_carries_no_realised_arrivals():
    assert {f.name for f in dataclasses.fields(rh.DecisionContext)} == {"state", "forecasts", "config", "capacity"}
    assert not [f.name for f in dataclasses.fields(fc.ForecastBlock) if "observed" in f.name or "arrival" in f.name]

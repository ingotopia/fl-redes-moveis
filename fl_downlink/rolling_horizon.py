"""Rolling-horizon loop connecting forecasts, a controller and the buffer simulator.

The loop fixes the information flow that the Stage II optimiser must respect.
At decision epoch ``t`` it

1. reads the buffer state ``Q[t]`` from the simulator (the real queue, which
   already contains the arrivals ``A[t]``);
2. obtains the forecasts issued at origin ``t`` for ``A[t+1], ..., A[t+H]``
   from a :class:`~fl_downlink.forecasting.ForecastProvider`, which refuses
   tables that contain realised arrivals, and checks that the block belongs
   to this epoch, base station and set of users;
3. asks the controller for the service vector ``s[t]``, passing only the
   state, the forecasts, the parameters and the capacity
   (:class:`DecisionContext`);
4. gives the simulator ``s[t]`` and the realised arrivals ``A[t+1]`` (the TTI
   targeted by the one-step forecast), read from a separate
   :class:`RealisedArrivals` source that the controller never sees;
5. records the outcome. Metrics are computed afterwards from the record.

Parameters (:class:`~fl_downlink.buffers.BufferConfig`), state
(:class:`~fl_downlink.buffers.BufferState`), information
(:class:`~fl_downlink.forecasting.ForecastBlock`), decisions (service
vectors), realised arrivals and metrics are separate objects. A Stage II
optimiser plugs in as a :class:`Controller`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np
import pandas as pd

from fl_downlink import config as project_config
from fl_downlink.buffers import BufferConfig, BufferSimulator, BufferState, Policy, SimulationTrace, StepOutcome
from fl_downlink.forecasting import ForecastBlock, ForecastProvider


@dataclass(frozen=True)
class DecisionContext:
    """Everything a controller may use at a decision epoch (no realised arrivals)."""

    state: BufferState
    forecasts: ForecastBlock
    config: BufferConfig
    capacity: int


class Controller(Protocol):
    name: str

    def decide(self, context: DecisionContext) -> np.ndarray: ...


@dataclass(frozen=True)
class PolicyController:
    """Adapter for a non-predictive policy: the forecasts are received and ignored."""

    policy: Policy

    @property
    def name(self) -> str:
        return self.policy.name

    def decide(self, context: DecisionContext) -> np.ndarray:
        return self.policy.decide(context.state, context.config, context.capacity)


class RealisedArrivals:
    """Realised arrivals of one base station, by TTI, for the simulator only."""

    REQUIRED = ("scenario", "seed", "bs_id", "user_id", "target_tti", "observed_arrivals")

    def __init__(self, frame: pd.DataFrame, *, scenario: str, seed: int, bs_id: str,
                 users: Sequence[int] = project_config.USER_IDS):
        missing = [c for c in self.REQUIRED if c not in frame.columns]
        if missing:
            raise ValueError(f"Realised arrivals need the columns {missing}.")
        part = frame[(frame["scenario"] == scenario) & (frame["seed"] == seed) & (frame["bs_id"] == bs_id)]
        if part.empty:
            raise KeyError(f"No realised arrivals for {scenario}/{seed}/{bs_id}.")
        wide = part.pivot(index="target_tti", columns="user_id", values="observed_arrivals")
        absent = [u for u in users if u not in wide.columns]
        if absent:
            raise ValueError(f"No realised arrivals for users {absent}.")
        wide = wide[list(users)]
        if wide.isna().to_numpy().any():
            raise ValueError("Realised arrivals are incomplete for some TTIs.")
        self.scenario, self.seed, self.bs_id, self.users = scenario, int(seed), bs_id, tuple(users)
        self._values = {int(tti): row.astype(np.int64) for tti, row in zip(wide.index, wide.to_numpy())}

    def at(self, tti: int) -> np.ndarray:
        try:
            return self._values[int(tti)].copy()
        except KeyError:
            raise KeyError(f"No realised arrivals for TTI {tti} ({self.scenario}/{self.seed}/{self.bs_id}).") from None


@dataclass
class RollingHorizonRecord:
    """Outcome of a closed-loop run: one row per epoch and user, step outcomes and the trace."""

    epochs: pd.DataFrame
    outcomes: list[StepOutcome]
    trace: SimulationTrace
    controller: str


def run_rolling_horizon(buffer_config: BufferConfig, controller: Controller, provider: ForecastProvider,
                        realised: RealisedArrivals, *, scenario: str, seed: int, model: str, bs_id: str,
                        origins: Sequence[int], initial_queue=None,
                        users: Sequence[int] = project_config.USER_IDS) -> RollingHorizonRecord:
    """Run ``controller`` in closed loop over consecutive decision epochs ``origins``."""

    origins = np.asarray(origins, dtype=np.int64)
    users = tuple(users)
    if origins.ndim != 1 or origins.size == 0 or np.any(np.diff(origins) != 1):
        raise ValueError("Origins must be consecutive decision epochs.")
    if len(users) != buffer_config.n_users:
        raise ValueError("One simulator user per forecast user is required.")
    if (realised.scenario, realised.seed, realised.bs_id, realised.users) != (scenario, int(seed), bs_id, users):
        raise ValueError("The realised arrivals belong to another run, base station or user set.")
    simulator = BufferSimulator(buffer_config, initial_queue=initial_queue, start_tti=int(origins[0]))
    horizon = provider.horizon
    capacity = buffer_config.service_capacity
    rows: list[dict] = []
    outcomes: list[StepOutcome] = []
    delays: list[dict[int, int]] = [dict() for _ in users]
    for origin in origins.tolist():
        state = simulator.state
        if state.tti != origin:
            raise RuntimeError("Simulator and loop epochs diverged.")
        block = provider.forecasts_at(origin, scenario=scenario, seed=seed, model=model, bs_id=bs_id, users=users)
        expected = tuple(origin + h for h in range(1, horizon + 1))
        if (block.origin_tti, block.target_ttis, block.bs_id, block.users) != (origin, expected, bs_id, users):
            raise ValueError(f"The forecast block does not match epoch {origin} of {bs_id}.")
        decision = np.asarray(controller.decide(DecisionContext(state, block, buffer_config, capacity)))
        arrival_tti = block.target_ttis[0]  # A[t + 1], the TTI of the one-step forecast
        outcome = simulator.step(decision, realised.at(arrival_tti), capacity=capacity)
        outcomes.append(outcome)
        for index, delay, packets in outcome.served_delays:
            delays[index][delay] = delays[index].get(delay, 0) + packets
        for index, user in enumerate(users):
            row = {"scenario": scenario, "seed": int(seed), "bs_id": bs_id, "model": model,
                   "controller": controller.name, "origin_tti": origin, "user_id": user,
                   "queue_before": int(outcome.queue_before[index]), "decision": int(outcome.served[index]),
                   "arrival_tti": arrival_tti, "arrivals_applied": int(outcome.arrivals[index]),
                   "admitted": int(outcome.admitted[index]), "dropped": int(outcome.dropped[index]),
                   "queue_after": int(outcome.queue_after[index]), "checkpoint_ids": ";".join(block.checkpoint_ids)}
            for h in range(horizon):
                row[f"target_tti_h{h + 1}"] = block.target_ttis[h]
                row[f"forecast_h{h + 1}"] = float(block.mean[index, h])
                row[f"forecast_count_h{h + 1}"] = int(block.counts[index, h])
            rows.append(row)
    trace = SimulationTrace(
        start_tti=int(origins[0]),
        queue=np.vstack([outcomes[0].queue_before] + [o.queue_after for o in outcomes]),
        served=np.vstack([o.served for o in outcomes]),
        arrivals=np.vstack([o.arrivals for o in outcomes]),
        dropped=np.vstack([o.dropped for o in outcomes]),
        capacity=np.array([o.capacity for o in outcomes], dtype=np.int64),
        delay_counts=delays,
        censored_ages=simulator.queued_packet_ages(),
    )
    return RollingHorizonRecord(pd.DataFrame(rows), outcomes, trace, controller.name)

"""Discrete-time downlink buffer simulator with simple, non-predictive schedulers.

Timing of one interval ``t`` (decision epoch ``t``)
---------------------------------------------------
1. Observe ``Q[u, t]``: packets queued at the start of interval ``t``. They
   include the arrivals ``A[u, t]`` admitted at the end of interval ``t - 1``.
2. Decide the service ``s[u, t]`` with ``0 <= s[u, t] <= Q[u, t]``,
   ``sum_u s[u, t] <= C[t]`` and, optionally, ``s[u, t] <= c[u]``.
3. Transmit ``s[u, t]`` packets per user, first in, first out.
4. Arrivals ``A[u, t + 1]`` reach the buffer at the end of interval ``t``.
5. Tail-drop whatever does not fit: ``d[u, t + 1] = max(0, Q - s + A - B[u])``.
6. ``Q[u, t + 1] = Q[u, t] - s[u, t] + A[u, t + 1] - d[u, t + 1]``.

This is the convention of the forecasting code: at epoch ``t`` the arrival
``A[t]`` is already observed (it is in ``Q[t]``), and forecasts issued at
origin ``t`` target ``A[t + 1], ..., A[t + H]``, the arrivals still to come.
Packets cannot be served before they arrive, because only packets counted in
``Q[t]`` can be served in interval ``t``.

Delay
-----
Packets are tracked individually in FIFO order. A packet that arrives at the
end of interval ``t - 1`` carries the arrival label ``t``; if it is
transmitted in interval ``k`` its *queueing delay* is ``k - t`` TTIs (zero
when served in the first interval in which it is eligible). Packets still
queued at the end are right-censored and reported separately; dropped packets
have no delay. Initial packets are labelled with the start epoch.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Mapping, Protocol, Sequence

import numpy as np


class InfeasibleDecision(ValueError):
    """Raised when a service or allocation decision violates a physical constraint."""


# ---------------------------------------------------------------------------
# Parameters, state, decisions and outcomes
# ---------------------------------------------------------------------------


def _as_int_vector(values, n: int, name: str, *, allow_none: bool = False) -> np.ndarray | None:
    if values is None and allow_none:
        return None
    array = np.asarray(values)
    if array.ndim == 0:
        array = np.full(n, array)
    as_float = array.astype(np.float64)
    if array.shape != (n,) or not np.all(np.isfinite(as_float)) or np.any(as_float < 0) \
            or np.any(as_float != np.rint(as_float)):
        raise ValueError(f"{name} must contain {n} non-negative integers.")
    return as_float.astype(np.int64)


@dataclass(frozen=True)
class ResourceGrid:
    """Optional resource-block model: user ``u`` sends ``floor(x[u] * rate[u])`` packets per TTI."""

    n_resource_blocks: int
    packets_per_block: tuple[float, ...]

    def __post_init__(self) -> None:
        if self.n_resource_blocks < 0 or any((not np.isfinite(r)) or r < 0 for r in self.packets_per_block):
            raise ValueError("Resource blocks and packet rates must be finite and non-negative.")

    def service_limits(self, allocation) -> np.ndarray:
        allocation = _as_int_vector(allocation, len(self.packets_per_block), "allocation")
        if allocation.sum() > self.n_resource_blocks:
            raise InfeasibleDecision(f"Allocated {allocation.sum()} resource blocks, only {self.n_resource_blocks} exist.")
        rates = np.asarray(self.packets_per_block, dtype=np.float64)
        return np.floor(allocation * rates + 1e-12).astype(np.int64)


@dataclass(frozen=True)
class BufferConfig:
    """Physical parameters of one base station (never changed by the simulator)."""

    n_users: int
    buffer_capacity: tuple[int, ...]
    service_capacity: int
    per_user_cap: tuple[int, ...] | None = None
    resource_grid: ResourceGrid | None = None

    def __post_init__(self) -> None:
        if self.n_users < 1:
            raise ValueError("At least one user is required.")
        object.__setattr__(self, "buffer_capacity", tuple(int(v) for v in _as_int_vector(
            self.buffer_capacity, self.n_users, "buffer_capacity")))
        if int(self.service_capacity) < 0 or int(self.service_capacity) != self.service_capacity:
            raise ValueError("service_capacity must be a non-negative integer.")
        object.__setattr__(self, "service_capacity", int(self.service_capacity))
        caps = _as_int_vector(self.per_user_cap, self.n_users, "per_user_cap", allow_none=True)
        object.__setattr__(self, "per_user_cap", None if caps is None else tuple(int(v) for v in caps))
        if self.resource_grid is not None and len(self.resource_grid.packets_per_block) != self.n_users:
            raise ValueError("The resource grid must define one packet rate per user.")

    @property
    def capacity_vector(self) -> np.ndarray:
        return np.asarray(self.buffer_capacity, dtype=np.int64)


@dataclass(frozen=True)
class BufferState:
    """What a scheduler may observe at decision epoch ``tti``."""

    tti: int
    queue: np.ndarray

    def __post_init__(self) -> None:
        queue = np.array(self.queue, dtype=np.int64, copy=True)
        queue.setflags(write=False)
        object.__setattr__(self, "queue", queue)


@dataclass(frozen=True)
class StepOutcome:
    """Everything produced by one interval, including the state for the next epoch."""

    tti: int
    queue_before: np.ndarray
    served: np.ndarray
    arrivals: np.ndarray
    admitted: np.ndarray
    dropped: np.ndarray
    queue_after: np.ndarray
    capacity: int
    served_delays: tuple[tuple[int, int, int], ...]  # (user index, delay in TTIs, packets)

    @property
    def next_state(self) -> BufferState:
        return BufferState(self.tti + 1, self.queue_after)


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------


class BufferSimulator:
    """Step-wise simulator for one base station.

    ``step`` receives a service decision (packets per user) and the arrivals
    of the end of the interval, validates every constraint strictly and
    returns a :class:`StepOutcome`. Infeasible decisions are rejected rather
    than silently corrected, so that optimiser bugs surface immediately.
    """

    def __init__(self, config: BufferConfig, *, initial_queue=None, start_tti: int = 0):
        self.config = config
        queue = np.zeros(config.n_users, dtype=np.int64) if initial_queue is None else _as_int_vector(
            initial_queue, config.n_users, "initial_queue")
        if np.any(queue > config.capacity_vector):
            raise ValueError("The initial queue exceeds the buffer capacity.")
        self._tti = int(start_tti)
        self._queue = queue.copy()
        self._fifo = [deque([[self._tti, int(q)]]) if q else deque() for q in queue]

    @property
    def state(self) -> BufferState:
        return BufferState(self._tti, self._queue)

    def validate_service(self, service, capacity: int | None = None) -> np.ndarray:
        cfg = self.config
        capacity = cfg.service_capacity if capacity is None else int(capacity)
        try:
            service = _as_int_vector(service, cfg.n_users, "service")
        except ValueError as error:
            raise InfeasibleDecision(str(error)) from error
        if np.any(service > self._queue):
            raise InfeasibleDecision(f"Service {service.tolist()} exceeds queued packets {self._queue.tolist()}.")
        if service.sum() > capacity:
            raise InfeasibleDecision(f"Service total {service.sum()} exceeds capacity {capacity}.")
        if cfg.per_user_cap is not None and np.any(service > np.asarray(cfg.per_user_cap)):
            raise InfeasibleDecision("Service exceeds a per-user link limit.")
        return service

    def step(self, service, arrivals_next, *, capacity: int | None = None) -> StepOutcome:
        cfg = self.config
        capacity = cfg.service_capacity if capacity is None else int(capacity)
        if capacity < 0:
            raise ValueError("capacity must be non-negative.")
        service = self.validate_service(service, capacity)
        arrivals = _as_int_vector(arrivals_next, cfg.n_users, "arrivals")
        before = self._queue.copy()
        delays: list[tuple[int, int, int]] = []
        for user, amount in enumerate(service):
            remaining = int(amount)
            fifo = self._fifo[user]
            while remaining:
                label, count = fifo[0]
                taken = min(count, remaining)
                delays.append((user, self._tti - label, taken))
                remaining -= taken
                if taken == count:
                    fifo.popleft()
                else:
                    fifo[0][1] = count - taken
        after_service = before - service
        space = cfg.capacity_vector - after_service
        admitted = np.minimum(arrivals, space)
        dropped = arrivals - admitted
        for user, amount in enumerate(admitted):
            if amount:
                self._fifo[user].append([self._tti + 1, int(amount)])
        self._queue = after_service + admitted
        outcome = StepOutcome(
            tti=self._tti, queue_before=before, served=service, arrivals=arrivals, admitted=admitted,
            dropped=dropped, queue_after=self._queue.copy(), capacity=capacity, served_delays=tuple(delays),
        )
        self._tti += 1
        return outcome

    def step_allocation(self, allocation, arrivals_next, *, capacity: int | None = None) -> StepOutcome:
        """Resource-block decision: serve ``min(Q, floor(x * rate))`` packets per user."""

        if self.config.resource_grid is None:
            raise ValueError("This configuration has no resource grid.")
        limits = self.config.resource_grid.service_limits(allocation)
        return self.step(np.minimum(self._queue, limits), arrivals_next, capacity=capacity)

    def queued_packet_ages(self) -> list[np.ndarray]:
        """Ages (TTIs since arrival label) of packets still queued, per user."""

        ages = []
        for fifo in self._fifo:
            values = [np.full(count, self._tti - label, dtype=np.int64) for label, count in fifo]
            ages.append(np.concatenate(values) if values else np.empty(0, dtype=np.int64))
        return ages


# ---------------------------------------------------------------------------
# Policies (no optimisation, no forecasts)
# ---------------------------------------------------------------------------


class Policy(Protocol):
    name: str

    def decide(self, state: BufferState, config: BufferConfig, capacity: int) -> np.ndarray: ...


def _upper_bounds(state: BufferState, config: BufferConfig) -> np.ndarray:
    bounds = state.queue.astype(np.int64).copy()
    if config.per_user_cap is not None:
        bounds = np.minimum(bounds, np.asarray(config.per_user_cap, dtype=np.int64))
    return bounds


@dataclass(frozen=True)
class FixedPriorityPolicy:
    """Serve users in a fixed order until the capacity is exhausted."""

    order: tuple[int, ...] = (0, 1, 2)
    name: str = "fixed_priority"

    def decide(self, state, config, capacity):
        bounds = _upper_bounds(state, config)
        if sorted(self.order) != list(range(config.n_users)):
            raise ValueError("order must be a permutation of the user indices.")
        service = np.zeros(config.n_users, dtype=np.int64)
        left = capacity
        for user in self.order:
            service[user] = min(bounds[user], left)
            left -= service[user]
        return service


@dataclass(frozen=True)
class RoundRobinPolicy:
    """Hand out capacity one packet at a time in cyclic order; the start rotates with the TTI."""

    name: str = "round_robin"

    def decide(self, state, config, capacity):
        bounds = _upper_bounds(state, config)
        service = np.zeros(config.n_users, dtype=np.int64)
        left = int(min(capacity, bounds.sum()))
        user = state.tti % config.n_users
        while left:
            if service[user] < bounds[user]:
                service[user] += 1
                left -= 1
            user = (user + 1) % config.n_users
        return service


@dataclass(frozen=True)
class LongestQueueFirstPolicy:
    """Give each packet of capacity to the user with the longest remaining queue (ties: lowest index)."""

    name: str = "longest_queue_first"

    def decide(self, state, config, capacity):
        bounds = _upper_bounds(state, config)
        remaining = state.queue.astype(np.int64).copy()
        service = np.zeros(config.n_users, dtype=np.int64)
        for _ in range(int(min(capacity, bounds.sum()))):
            eligible = np.flatnonzero(service < bounds)
            user = eligible[np.argmax(remaining[eligible])]
            service[user] += 1
            remaining[user] -= 1
        return service


@dataclass(frozen=True)
class StaticEqualSharePolicy:
    """Equal fixed quota per user; unused quota is *not* redistributed (non-work-conserving)."""

    name: str = "static_equal_share"

    def decide(self, state, config, capacity):
        bounds = _upper_bounds(state, config)
        base, extra = divmod(int(capacity), config.n_users)
        start = state.tti % config.n_users
        quota = np.full(config.n_users, base, dtype=np.int64)
        for k in range(extra):
            quota[(start + k) % config.n_users] += 1
        return np.minimum(bounds, quota)


STANDARD_POLICIES: tuple[Policy, ...] = (
    FixedPriorityPolicy(), RoundRobinPolicy(), LongestQueueFirstPolicy(), StaticEqualSharePolicy(),
)


# ---------------------------------------------------------------------------
# Whole runs and metrics
# ---------------------------------------------------------------------------


@dataclass
class SimulationTrace:
    start_tti: int
    queue: np.ndarray       # (T + 1, U): Q at epochs start..start+T
    served: np.ndarray      # (T, U)
    arrivals: np.ndarray    # (T, U): A at the end of each interval
    dropped: np.ndarray     # (T, U)
    capacity: np.ndarray    # (T,)
    delay_counts: list[dict[int, int]] = field(default_factory=list)  # per user: delay -> packets
    censored_ages: list[np.ndarray] = field(default_factory=list)

    @property
    def n_steps(self) -> int:
        return int(self.served.shape[0])


def simulate(config: BufferConfig, policy: Policy, arrivals: np.ndarray, *, initial_queue=None,
             start_tti: int = 0, capacity: Sequence[int] | None = None) -> SimulationTrace:
    """Run ``policy`` over ``arrivals`` (row ``k`` arrives at the end of interval ``start_tti + k``)."""

    arrivals = np.asarray(arrivals)
    if arrivals.ndim != 2 or arrivals.shape[1] != config.n_users:
        raise ValueError("arrivals must have shape (T, n_users).")
    steps = arrivals.shape[0]
    capacities = np.full(steps, config.service_capacity, dtype=np.int64) if capacity is None else \
        _as_int_vector(capacity, steps, "capacity")
    simulator = BufferSimulator(config, initial_queue=initial_queue, start_tti=start_tti)
    queue = np.empty((steps + 1, config.n_users), dtype=np.int64)
    served = np.empty((steps, config.n_users), dtype=np.int64)
    dropped = np.empty((steps, config.n_users), dtype=np.int64)
    delays = [dict() for _ in range(config.n_users)]
    queue[0] = simulator.state.queue
    for k in range(steps):
        state = simulator.state
        decision = policy.decide(state, config, int(capacities[k]))
        outcome = simulator.step(decision, arrivals[k], capacity=int(capacities[k]))
        served[k], dropped[k], queue[k + 1] = outcome.served, outcome.dropped, outcome.queue_after
        for user, delay, packets in outcome.served_delays:
            delays[user][delay] = delays[user].get(delay, 0) + packets
    return SimulationTrace(start_tti=start_tti, queue=queue, served=served,
                           arrivals=arrivals.astype(np.int64), dropped=dropped, capacity=capacities,
                           delay_counts=delays, censored_ages=simulator.queued_packet_ages())


def conservation_residual(trace: SimulationTrace) -> np.ndarray:
    """Per-user ``Q_end - Q_start - (arrivals - served - dropped)``; must be zero."""

    flow = trace.arrivals.sum(axis=0) - trace.served.sum(axis=0) - trace.dropped.sum(axis=0)
    return trace.queue[-1] - trace.queue[0] - flow


def _delay_statistics(counts: Mapping[int, int]) -> tuple[float, float, int]:
    if not counts:
        return float("nan"), float("nan"), 0
    delays = np.array(sorted(counts), dtype=np.int64)
    packets = np.array([counts[d] for d in delays], dtype=np.int64)
    total = int(packets.sum())
    mean = float(np.sum(delays * packets) / total)
    cumulative = np.cumsum(packets)
    p95 = float(delays[np.searchsorted(cumulative, 0.95 * total, side="left")])
    return mean, p95, total


def summarise(trace: SimulationTrace, config: BufferConfig) -> dict[str, float]:
    """Operational metrics of one run (totals over users unless stated)."""

    occupancy = trace.queue[1:]  # states seen by the scheduler after each interval
    arrived = int(trace.arrivals.sum())
    transmitted = int(trace.served.sum())
    dropped = int(trace.dropped.sum())
    merged: dict[int, int] = {}
    for counts in trace.delay_counts:
        for delay, packets in counts.items():
            merged[delay] = merged.get(delay, 0) + packets
    mean_delay, p95_delay, delayed_packets = _delay_statistics(merged)
    capacity_offered = int(trace.capacity.sum())
    return {
        "steps": trace.n_steps,
        "arrived": arrived,
        "transmitted": transmitted,
        "dropped": dropped,
        "drop_rate": dropped / arrived if arrived else float("nan"),
        "throughput_per_tti": transmitted / trace.n_steps if trace.n_steps else float("nan"),
        "capacity_utilisation": transmitted / capacity_offered if capacity_offered else float("nan"),
        "mean_queue_total": float(occupancy.sum(axis=1).mean()),
        "max_queue_total": int(occupancy.sum(axis=1).max()),
        "mean_queue_per_user": float(occupancy.mean()),
        "max_queue_any_user": int(occupancy.max()),
        "mean_delay_tti": mean_delay,
        "p95_delay_tti": p95_delay,
        "delayed_packets_measured": delayed_packets,
        "packets_queued_at_end": int(trace.queue[-1].sum()),
        "conservation_residual_max": int(np.abs(conservation_residual(trace)).max()),
    }


def queue_time_identity_residual(trace: SimulationTrace) -> int:
    """Discrete Little's law: ``sum_t Q_t`` minus the epochs packets spent queued; must be zero.

    A packet with arrival label ``a`` served in interval ``k`` is counted in
    ``Q`` at epochs ``a, ..., k``, i.e. ``delay + 1`` times; a packet still
    queued after the last interval is counted ``age`` times. The identity ties
    the measured delays to the queue lengths exactly, over any run.
    """

    occupancy = int(trace.queue[:-1].sum())
    served = sum((delay + 1) * packets for counts in trace.delay_counts for delay, packets in counts.items())
    censored = sum(int(ages.sum()) for ages in trace.censored_ages)
    return occupancy - served - censored


def summarise_users(trace: SimulationTrace, config: BufferConfig,
                    user_ids: Sequence[int] | None = None) -> list[dict[str, float]]:
    """Per-user metrics of one run (``user_ids`` label the users; default 1..U)."""

    labels = tuple(range(1, config.n_users + 1)) if user_ids is None else tuple(user_ids)
    if len(labels) != config.n_users:
        raise ValueError("One label per user is required.")
    rows = []
    for index, label in enumerate(labels):
        arrived = int(trace.arrivals[:, index].sum())
        dropped = int(trace.dropped[:, index].sum())
        mean_delay, p95_delay, measured = _delay_statistics(trace.delay_counts[index])
        rows.append({
            "user_id": label,
            "buffer_capacity": int(config.buffer_capacity[index]),
            "arrived": arrived,
            "transmitted": int(trace.served[:, index].sum()),
            "dropped": dropped,
            "drop_rate": dropped / arrived if arrived else float("nan"),
            "mean_queue": float(trace.queue[1:, index].mean()),
            "max_queue": int(trace.queue[1:, index].max()),
            "mean_delay_tti": mean_delay,
            "p95_delay_tti": p95_delay,
            "delayed_packets_measured": measured,
            "packets_queued_at_end": int(trace.queue[-1, index]),
        })
    return rows


# ---------------------------------------------------------------------------
# Several base stations
# ---------------------------------------------------------------------------


class NetworkSimulator:
    """Independent buffer simulators for several base stations, advanced in lock-step."""

    def __init__(self, configs: Mapping[str, BufferConfig], *, initial_queues: Mapping[str, Sequence[int]] | None = None,
                 start_tti: int = 0):
        self.stations = {
            station: BufferSimulator(cfg, initial_queue=(initial_queues or {}).get(station), start_tti=start_tti)
            for station, cfg in configs.items()
        }

    def states(self) -> dict[str, BufferState]:
        return {station: sim.state for station, sim in self.stations.items()}

    def step(self, decisions: Mapping[str, Sequence[int]], arrivals: Mapping[str, Sequence[int]]) -> dict[str, StepOutcome]:
        if set(decisions) != set(self.stations) or set(arrivals) != set(self.stations):
            raise ValueError("Decisions and arrivals must be given for every base station.")
        return {station: sim.step(decisions[station], arrivals[station]) for station, sim in self.stations.items()}


# ---------------------------------------------------------------------------
# Controlled arrival processes
# ---------------------------------------------------------------------------


def deterministic_arrivals(rates: Sequence[float], steps: int) -> np.ndarray:
    """Integer arrivals with an exact long-run rate: ``floor(r (k + 1)) - floor(r k)``."""

    rates = np.asarray(rates, dtype=np.float64)
    if np.any(rates < 0) or not np.all(np.isfinite(rates)):
        raise ValueError("Rates must be finite and non-negative.")
    k = np.arange(steps + 1, dtype=np.float64)[:, None]
    cumulative = np.floor(k * rates[None, :] + 1e-9)
    return np.diff(cumulative, axis=0).astype(np.int64)


def poisson_arrivals(rates: Sequence[float], steps: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.poisson(np.asarray(rates, dtype=np.float64), size=(steps, len(rates))).astype(np.int64)

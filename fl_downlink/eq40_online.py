"""Online (rolling-horizon) control with the Eq. (40) MILP: Phase A of the Stage II revision (notebook 20b).

The supervisor's revision of 6 December 2026 asks whether knowing future
arrivals lets the same radio resources be allocated better, so that finite
buffers drop fewer packets. This module simulates that question causally. It
does not change Eq. (40a)-(40p): every plan is the MILP of
:mod:`fl_downlink.ofdma_milp` written for a window of ``H`` TTIs that starts
from the state the controller has just observed. The older modules
(:mod:`fl_downlink.rolling_horizon`, :mod:`fl_downlink.buffers`,
:mod:`fl_downlink.forecasting`) are not used and not changed: they model an
abstract capacity and decide the service of TTI ``t`` after the arrivals of
``t`` are known, which is not the convention adopted here.

Timing (Document A, Section 5.4, and the revision of 6 December 2026)
---------------------------------------------------------------------
At the end of TTI ``t`` the controller observes ``Q_t`` (queues after the
transmissions of ``t``) and ``b_t`` (battery after the consumption of ``t``).
It builds the information set of its policy (below), plans TTIs
``t+1 .. t+H`` and executes only the decisions of TTI ``t+1``:

1. the arrivals ``A_{t+1}`` reach the buffers and are admitted with tail drop,
   ``d = max(0, Q_t + A_{t+1} - F)``, *before* any transmission: a
   transmission during ``t+1`` cannot recover packets dropped at its start;
2. the harvested energy ``H_{t+1}`` is stored; whatever does not fit in the
   battery is discarded, ``omega = max(0, b_t + H_{t+1} - Bmax)``;
3. the executed allocation transmits (see *Execution rules*);
4. ``Q_{t+1}`` and ``b_{t+1}`` are the new state, and the controller replans.

Information sets
----------------
``arrival_info``: ``"none"`` (the window's arrivals are zero: the MILP knows
only the queues), ``"perfect"`` (the true arrivals of the window: an oracle,
used only to measure the value of the information) or a forecaster with a
``forecast(history, horizon)`` method, which receives only the arrivals already
realised in the run (Phase B). ``channel_info``: ``"oracle"`` (true gains and
harvest of the window, for every policy alike) or ``"causal"`` (the large-scale
gain of each user on every resource block and the mean harvest of the
process). The simulator builds the information set; a policy never receives
the realised data.

Execution rules (one rule, applied identically to every policy)
---------------------------------------------------------------
The first TTI of a plan is checked for physical validity (one assignment per
resource block (40b), no assignment on a disabled link, integer non-negative
service within the radio capacity (40c)); an invalid plan raises
:class:`InfeasiblePlan`, because it is a defect of the policy. Then:

* ``"truncate"`` (main rule): ``s_exec = min(s_plan, admitted)``. The decision
  is the pair ``(x, s)`` of Eq. (40); reality can only lower the service.
* ``"fill"`` (sensitivity): ``s_exec = min(admitted, floor(bits(x) / ell))``:
  the allocated resource blocks carry every admitted packet that fits, as a
  transmitter that fills its transport blocks would.

If the energy of the executed allocation, computed with the true gains,
exceeds the energy available (possible only with causal channel or energy
information), assignments are removed in decreasing order of true energy
(ties: higher resource block, user and MCS indices first) until it fits, and
the service is cut to what the remaining bits carry. Finally, users left with
no packet to send release their resource blocks, as (40j) requires. Every
correction is counted.

Diagnostics
-----------
Per TTI: energy available and used, battery, the minimum energy each user
needs for one packet with the true gains, users that cannot send a packet
(``user_unavailable``) and an ``energy_limited`` indicator. These are
indicators; the evidence that energy does not limit a configuration is the
comparison with a relaxed-energy run of the same instance (harvest and battery
multiplied, same formulation). Optionally, the *first-decision regret* is
computed at every epoch: the perfect-information optimum of the next ``R``
TTIs from the observed state, unconstrained and with the first TTI fixed to
the executed decision. A positive drop regret marks an epoch in which knowing
the arrivals would have changed the decision and avoided drops within ``R``
TTIs (an *anticipation opportunity*).
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import time
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from fl_downlink import ofdma_milp as om
from fl_downlink.stage2_scenario import canonical_digest, min_energy_for_bits

__all__ = [
    "ARRIVAL_SOURCES",
    "CHANNEL_SOURCES",
    "EXECUTION_RULES",
    "HORIZON_MODES",
    "Forecaster",
    "InfeasiblePlan",
    "InformationSet",
    "LongestQueueFirstPolicy",
    "MilpPolicy",
    "OnlineRun",
    "OnlineTruth",
    "Plan",
    "TtiOutcome",
    "cplex_solver",
    "drops_proven",
    "execute_tti",
    "first_decision_regret",
    "highs_solver",
    "proven_optimal",
    "run_online",
    "with_packet_size",
]

SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()  # see eq40_online_experiments.stale_modules
ARRIVAL_SOURCES = ("none", "perfect")
CHANNEL_SOURCES = ("oracle", "causal")
EXECUTION_RULES = ("truncate", "fill")
HORIZON_MODES = ("receding", "shrinking")
CORRECTION_KINDS = ("truncated_users", "filled_packets", "energy_removed_assignments", "released_users")
_ENERGY_RTOL = 1e-9  # relative tolerance of energy comparisons (round-off of sums of products)


class InfeasiblePlan(ValueError):
    """A policy returned a plan that no transmitter could execute (a defect of the policy)."""


class Forecaster(Protocol):
    """Arrival forecaster: ``forecast(history, horizon)`` with ``history`` of shape ``(epoch, J)``."""

    name: str

    def forecast(self, history: np.ndarray, horizon: int) -> np.ndarray: ...


def _frozen(array, dtype=None) -> np.ndarray:
    out = np.array(array, dtype=dtype, copy=True)
    out.setflags(write=False)
    return out


def with_packet_size(instance: om.Eq40Instance, bits: float) -> om.Eq40Instance:
    """Copy of ``instance`` with the packet size set to ``bits`` exactly (no multiplicative factor)."""

    data = instance.to_dict()
    data["packet_size_bits"] = float(bits)
    return om.Eq40Instance.from_dict(data)


# ---------------------------------------------------------------------------
# Realised data and information sets
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class OnlineTruth:
    """Realised arrivals, gains and harvest of a run, held by the simulator only.

    ``instance`` is an offline Eq. (40) instance whose TTIs are the executed TTIs
    followed by the look-ahead the receding windows need. ``large_scale_gain``
    (one value per user) and ``mean_harvest_j`` are what a causal controller
    knows about the channel and the harvest process.
    """

    instance: om.Eq40Instance
    large_scale_gain: np.ndarray
    mean_harvest_j: float
    meta: dict = field(default_factory=dict)

    @classmethod
    def from_instance(cls, instance: om.Eq40Instance, *, large_scale_gain, mean_harvest_j: float,
                      meta: dict | None = None) -> "OnlineTruth":
        gain = np.asarray(large_scale_gain, dtype=float)
        if gain.shape != (instance.J,) or not np.all(np.isfinite(gain)) or np.any(gain <= 0):
            raise ValueError(f"large_scale_gain must hold {instance.J} finite, positive gains.")
        mean = float(mean_harvest_j)
        if not (math.isfinite(mean) and mean >= 0):
            raise ValueError("mean_harvest_j must be finite and non-negative.")
        return cls(instance=instance, large_scale_gain=_frozen(gain), mean_harvest_j=mean, meta=dict(meta or {}))

    # Shapes and parameters --------------------------------------------------
    @property
    def T(self) -> int:
        return self.instance.T

    @property
    def N(self) -> int:
        return self.instance.N

    @property
    def J(self) -> int:
        return self.instance.J

    @property
    def M(self) -> int:
        return self.instance.M

    @property
    def initial_queue(self) -> np.ndarray:
        return self.instance.initial_queue

    @property
    def initial_battery_j(self) -> float:
        return self.instance.initial_battery_j

    @property
    def buffer_capacity(self) -> np.ndarray:
        return self.instance.buffer_capacity

    @property
    def packet_size_bits(self) -> float:
        return self.instance.packet_size_bits

    @cached_property
    def energy_or_inf(self) -> np.ndarray:
        """Eq. (3) energies ``(T, N, J, M)`` with ``inf`` on disabled links."""

        inst = self.instance
        return np.where(inst.link_enabled[..., None], inst.energy_j, np.inf)

    @cached_property
    def min_packet_energy_j(self) -> np.ndarray:
        """Minimum energy ``(T, J)`` to carry one packet with the true gains (exact DP, :func:`min_energy_for_bits`)."""

        bits = np.asarray(self.instance.bits_per_assignment, dtype=float)
        out = np.empty((self.T, self.J))
        for i in range(self.T):
            for j in range(self.J):
                out[i, j] = min_energy_for_bits(self.energy_or_inf[i, :, j, :], bits, self.packet_size_bits)
        return out

    def prefix(self, length: int) -> om.Eq40Instance:
        """The offline instance of the first ``length`` TTIs (same initial state)."""

        if not 1 <= int(length) <= self.T:
            raise ValueError(f"length must lie in 1..{self.T}.")
        return self.window(0, int(length), queue=self.initial_queue, battery_j=self.initial_battery_j)

    def window(self, start: int, length: int, *, queue, battery_j: float, arrivals=None) -> om.Eq40Instance:
        """Offline instance of TTIs ``start .. start+length-1`` with true data and the given initial state."""

        inst = self.instance
        stop = int(start) + int(length)
        if not (0 <= int(start) and int(length) >= 1 and stop <= self.T):
            raise ValueError(f"window {start}..{stop - 1} lies outside the {self.T} TTIs of the realised data.")
        return om.Eq40Instance(
            tau_s=inst.tau_s, rates_bps=inst.rates_bps, snr_thresholds=inst.snr_thresholds,
            gains=inst.gains[start:stop], noise_power_w=inst.noise_power_w, harvest_j=inst.harvest_j[start:stop],
            battery_capacity_j=inst.battery_capacity_j,
            initial_battery_j=_clip_battery(battery_j, inst.battery_capacity_j),
            packet_size_bits=inst.packet_size_bits,
            arrivals=inst.arrivals[start:stop] if arrivals is None else arrivals,
            buffer_capacity=inst.buffer_capacity, initial_queue=np.asarray(queue, dtype=np.int64),
        )

    def digest(self) -> str:
        return canonical_digest({"instance": self.instance.to_dict(),
                                 "large_scale_gain": self.large_scale_gain.tolist(),
                                 "mean_harvest_j": self.mean_harvest_j})


def _clip_battery(value: float, capacity: float) -> float:
    """Remove round-off outside ``[0, Bmax]``; a larger excursion is an error."""

    value = float(value)
    slack = _ENERGY_RTOL * max(float(capacity), 1e-300) * 1e3
    if value < -slack or value > capacity + slack:
        raise AssertionError(f"battery level {value} J lies outside [0, {capacity}] J beyond round-off.")
    return min(max(value, 0.0), float(capacity))


@dataclass(frozen=True, eq=False)
class InformationSet:
    """What a policy may use at the end of TTI ``epoch - 1`` to plan TTIs ``epoch .. epoch+horizon-1``.

    ``epoch`` counts the TTIs already executed (0 before the first one); arrays
    are read-only. ``queue`` and ``battery_j`` are the observed state.
    """

    epoch: int
    horizon: int
    queue: np.ndarray
    battery_j: float
    arrivals: np.ndarray
    gains: np.ndarray
    harvest_j: np.ndarray
    tau_s: float
    rates_bps: np.ndarray
    snr_thresholds: np.ndarray
    noise_power_w: float
    battery_capacity_j: float
    packet_size_bits: float
    buffer_capacity: np.ndarray
    arrival_source: str
    channel_source: str

    @property
    def N(self) -> int:
        return int(self.gains.shape[1])

    @property
    def J(self) -> int:
        return int(self.gains.shape[2])

    @property
    def M(self) -> int:
        return int(self.rates_bps.size)

    def window_instance(self) -> om.Eq40Instance:
        """Eq. (40) for the window: ``T = horizon``, initial state = the observed state."""

        return om.Eq40Instance(
            tau_s=self.tau_s, rates_bps=self.rates_bps, snr_thresholds=self.snr_thresholds, gains=self.gains,
            noise_power_w=self.noise_power_w, harvest_j=self.harvest_j, battery_capacity_j=self.battery_capacity_j,
            initial_battery_j=_clip_battery(self.battery_j, self.battery_capacity_j),
            packet_size_bits=self.packet_size_bits, arrivals=self.arrivals, buffer_capacity=self.buffer_capacity,
            initial_queue=self.queue,
        )


def _arrival_information(truth: OnlineTruth, epoch: int, horizon: int, source) -> tuple[np.ndarray, str]:
    J = truth.J
    if isinstance(source, str):
        if source == "none":
            return np.zeros((horizon, J), dtype=np.int64), "none"
        if source == "perfect":
            return np.array(truth.instance.arrivals[epoch:epoch + horizon], dtype=np.int64), "perfect"
        raise ValueError(f"arrival_info must be one of {ARRIVAL_SOURCES} or a forecaster.")
    if not callable(getattr(source, "forecast", None)):
        raise ValueError(f"arrival_info must be one of {ARRIVAL_SOURCES} or a forecaster.")
    history = _frozen(truth.instance.arrivals[:epoch], dtype=np.int64)  # only what is already realised
    raw = np.asarray(source.forecast(history, int(horizon)))
    values = raw.astype(float) if raw.size else np.zeros(raw.shape)
    if raw.shape != (horizon, J) or not np.all(np.isfinite(values)) or np.any(values < 0) \
            or np.any(values != np.round(values)):
        raise ValueError(f"forecast of {getattr(source, 'name', source)!r} must hold {horizon} x {J} non-negative "
                         f"integers (convert forecasts with fl_downlink.forecasting.to_counts first).")
    return values.astype(np.int64), f"forecast:{getattr(source, 'name', type(source).__name__)}"


def _information(truth: OnlineTruth, epoch: int, horizon: int, queue, battery_j: float, arrival_info,
                 channel_info: str) -> InformationSet:
    inst = truth.instance
    arrivals, arrival_source = _arrival_information(truth, epoch, horizon, arrival_info)
    if channel_info == "oracle":
        gains = inst.gains[epoch:epoch + horizon]
        harvest = inst.harvest_j[epoch:epoch + horizon]
    elif channel_info == "causal":
        gains = np.broadcast_to(truth.large_scale_gain[None, None, :], (horizon, truth.N, truth.J))
        harvest = np.full(horizon, truth.mean_harvest_j)
    else:
        raise ValueError(f"channel_info must be one of {CHANNEL_SOURCES}.")
    return InformationSet(
        epoch=int(epoch), horizon=int(horizon), queue=_frozen(queue, dtype=np.int64), battery_j=float(battery_j),
        arrivals=_frozen(arrivals, dtype=np.int64), gains=_frozen(gains, dtype=float),
        harvest_j=_frozen(harvest, dtype=float), tau_s=inst.tau_s, rates_bps=inst.rates_bps,
        snr_thresholds=inst.snr_thresholds, noise_power_w=inst.noise_power_w,
        battery_capacity_j=inst.battery_capacity_j, packet_size_bits=inst.packet_size_bits,
        buffer_capacity=inst.buffer_capacity, arrival_source=arrival_source, channel_source=channel_info,
    )


# ---------------------------------------------------------------------------
# Plans, solvers and policies
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Plan:
    """Decisions ``x`` (``(K, N, J, M)``) and ``s`` (``(K, J)``) for ``K >= 1`` TTIs; only the first is executed."""

    x: np.ndarray
    s: np.ndarray
    record: dict = field(default_factory=dict)
    fallback: bool = False

    @classmethod
    def idle(cls, info: InformationSet, *, record: dict | None = None, fallback: bool = False) -> "Plan":
        return cls(x=np.zeros((1, info.N, info.J, info.M), dtype=np.int64), s=np.zeros((1, info.J), dtype=np.int64),
                   record=dict(record or {}), fallback=fallback)


def _integral(values, name: str, tol: float = om.DEFAULT_INT_TOL) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    rounded = np.round(arr)
    if arr.size and float(np.max(np.abs(arr - rounded))) > tol:
        raise InfeasiblePlan(f"{name} is not integral within {tol}.")
    return rounded.astype(np.int64)


def highs_solver(*, time_limit_s: float | None = None, mip_rel_gap: float | None = 0.0,
                 presolve: bool = True) -> Callable[[om.Eq40Model], om.SolveRecord]:
    """HiGHS (development and cross-checks): wall-clock limit only, so limits are not reproducible."""

    def solve(model: om.Eq40Model) -> om.SolveRecord:
        return om.solve_highs(model, time_limit_s=time_limit_s, mip_rel_gap=mip_rel_gap, presolve=presolve)

    solve.settings = {"solver": "highs", "time_limit_s": time_limit_s, "mip_rel_gap": mip_rel_gap,
                      "presolve": presolve}
    return solve


def cplex_solver(*, det_time_limit_ticks: float | None = None, time_limit_s: float | None = None, threads: int = 1,
                 deterministic: bool = True, seed: int | None = 2026, mip_rel_gap: float | None = 0.0,
                 mip_abs_gap: float | None = 0.0) -> Callable[[om.Eq40Model], om.SolveRecord]:
    """CPLEX (registered runs): a deterministic limit in ticks keeps interrupted solves reproducible."""

    def solve(model: om.Eq40Model) -> om.SolveRecord:
        return om.solve_cplex(model, time_limit_s=time_limit_s, det_time_limit_ticks=det_time_limit_ticks,
                              mip_rel_gap=mip_rel_gap, mip_abs_gap=mip_abs_gap, threads=threads,
                              deterministic=deterministic, seed=seed)

    solve.settings = {"solver": "cplex", "det_time_limit_ticks": det_time_limit_ticks, "time_limit_s": time_limit_s,
                      "threads": threads, "deterministic": deterministic, "seed": seed, "mip_rel_gap": mip_rel_gap,
                      "mip_abs_gap": mip_abs_gap}
    return solve


def proven_optimal(record: om.SolveRecord) -> bool:
    """Whether a solve proves its incumbent optimal.

    Status ``optimal`` proves it. So does ``optimal_tolerance`` (CPLEX status 102)
    when the absolute gap is below 1: the objective (40a) is an integer at every
    integer point (Omega, d and Q are integers), so no better integer solution
    remains. Any other status, a stop at a limit included, does not.
    """

    if record.solution is None:
        return False
    if record.status == "optimal":
        return True
    if record.status == "optimal_tolerance" and record.objective is not None and record.best_bound is not None:
        return float(record.objective) - float(record.best_bound) < 1.0 - 1e-6
    return False


def drops_proven(record: om.SolveRecord, drop_weight: int) -> bool:
    """Whether a solve proves that its incumbent's planned drops are minimal (rule of 7 December 2026).

    With ``Omega = 1 + T * sum_j F_j`` and backlog ``Phi <= T * sum_j F_j < Omega``,
    every solution with fewer drops than the incumbent's ``D`` has an objective
    of at most ``Omega * D - 1``. A best bound above that value rules all of
    them out, so the incumbent is lexicographically optimal in drops and at
    most ``objective - bound`` units of backlog from optimal. A proven-optimal
    solve proves its drops too.
    """

    if proven_optimal(record):
        return True
    if record.solution is None or record.best_bound is None:
        return False
    planned = round(float(np.sum(record.solution.d)))
    return float(record.best_bound) > int(drop_weight) * planned - 1 + 1e-6


def _compact(record: om.SolveRecord) -> dict:
    extra = record.extra or {}
    return {"solver": record.solver, "status": record.status, "proven_optimal": proven_optimal(record),
            "raw_status": record.raw_status,
            "objective": record.objective, "best_bound": record.best_bound, "mip_gap": record.mip_gap,
            "wall_time_s": record.wall_time_s, "n_variables": record.n_variables,
            "n_constraints": record.n_constraints, "deterministic_ticks": extra.get("deterministic_ticks"),
            "nodes": extra.get("nodes"), "peak_rss_mb": record.peak_rss_mb}


class MilpPolicy:
    """Plan with Eq. (40a)-(40p) over the window of the information set (unchanged objective and constraints)."""

    def __init__(self, solver: Callable[[om.Eq40Model], om.SolveRecord], *, name: str = "milp") -> None:
        self.solver = solver
        self.name = name

    def plan(self, info: InformationSet) -> Plan:
        window = info.window_instance()
        record = self.solver(om.build_eq40_model(window))
        compact = {**_compact(record), "policy": self.name, "window_digest": canonical_digest(window.to_dict()),
                   "drop_weight": int(window.drop_weight), "drops_proven": drops_proven(record, window.drop_weight),
                   "planned_drops": (None if record.solution is None
                                     else round(float(np.sum(record.solution.d))))}
        if record.solution is None:
            return Plan.idle(info, record=compact, fallback=True)
        solution = record.solution
        return Plan(x=_integral(solution.x, "x"), s=_integral(solution.s, "s"), record=compact)


class LongestQueueFirstPolicy:
    """Reference without arrival information: each resource block to the longest remaining queue.

    Resource blocks are visited in index order. A user's remaining queue is its
    observed queue minus the packets its assigned bits already carry (whole
    packets, so a packet split over two resource blocks keeps its priority);
    ties go to the lowest user index. The user gets the highest MCS whose
    energy, with the gains of the information set, fits the energy it expects
    to have, ``min(Bmax, b_t + H_hat)``; if none fits, the next user is tried.
    Users whose bits carry no whole packet release their resource blocks.
    """

    name = "lqf"

    def plan(self, info: InformationSet) -> Plan:
        N, J, M = info.N, info.J, info.M
        gains = info.gains[0]
        with np.errstate(divide="ignore"):
            energy = np.where(gains[..., None] > 0,
                              info.tau_s * info.noise_power_w * info.snr_thresholds[None, None, :]
                              / np.where(gains > 0, gains, 1.0)[..., None], np.inf)
        bits = info.tau_s * info.rates_bps
        ell = float(info.packet_size_bits)
        budget = min(info.battery_capacity_j, info.battery_j + float(info.harvest_j[0]))
        queue = info.queue.astype(np.int64)
        user_bits = np.zeros(J)
        x = np.zeros((1, N, J, M), dtype=np.int64)
        for n in range(N):
            remaining = queue - np.floor(user_bits / ell + 1e-9).astype(np.int64)
            if remaining.max(initial=0) <= 0:
                break
            for j in sorted((j for j in range(J) if remaining[j] > 0), key=lambda j: (-remaining[j], j)):
                fits = np.flatnonzero(energy[n, j] <= budget * (1.0 + _ENERGY_RTOL))
                if fits.size:
                    m = int(fits.max())
                    x[0, n, j, m] = 1
                    budget -= float(energy[n, j, m])
                    user_bits[j] += bits[m]
                    break
        s = np.minimum(queue, np.floor(user_bits / ell + 1e-9).astype(np.int64))
        x[0, :, s == 0, :] = 0
        return Plan(x=x, s=s[None, :], record={"policy": self.name, "energy_budget_j": budget})


# ---------------------------------------------------------------------------
# Execution of one TTI
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class TtiOutcome:
    """Realised events of one TTI (index ``k`` of the realised data)."""

    arrivals: np.ndarray
    drops: np.ndarray
    overflow: np.ndarray
    admitted: np.ndarray
    served: np.ndarray
    queue_end: np.ndarray
    x: np.ndarray
    harvest_j: float
    discarded_j: float
    energy_available_j: float
    energy_used_j: float
    battery_end_j: float
    corrections: dict
    min_packet_energy_j: np.ndarray
    user_unavailable: np.ndarray
    battery_exhausted: bool
    energy_limited: bool


def _check_plan(truth: OnlineTruth, k: int, x: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    inst = truth.instance
    if x.shape != (truth.N, truth.J, truth.M) or s.shape != (truth.J,):
        raise InfeasiblePlan(f"a TTI plan needs x of shape {(truth.N, truth.J, truth.M)} and s of shape "
                             f"{(truth.J,)}; got {x.shape} and {s.shape}.")
    x = _integral(x, "x")
    s = _integral(s, "s")
    if np.any((x != 0) & (x != 1)):
        raise InfeasiblePlan("x must be binary (40o).")
    if np.any(s < 0):
        raise InfeasiblePlan("s must be non-negative (40n).")
    if np.any(x.sum(axis=(1, 2)) > 1):
        raise InfeasiblePlan("(40b): a resource block carries at most one (user, MCS) assignment.")
    if np.any(x.sum(axis=2)[~inst.link_enabled[k]] > 0):
        raise InfeasiblePlan("x assigns a disabled link (zero gain).")
    user_bits = np.einsum("njm,m->j", x, inst.bits_per_assignment)
    if np.any(inst.packet_size_bits * s > user_bits + 1e-6):
        raise InfeasiblePlan("(40c): the planned service exceeds the bits of the allocation.")
    return x, s


def execute_tti(truth: OnlineTruth, k: int, *, queue, battery_j: float, x, s, rule: str = "truncate") -> TtiOutcome:
    """Realise TTI ``k``: admission (tail drop), harvest storage, then the executed allocation (module docstring)."""

    if rule not in EXECUTION_RULES:
        raise ValueError(f"execution rule must be one of {EXECUTION_RULES}.")
    inst = truth.instance
    x, s = _check_plan(truth, k, np.asarray(x), np.asarray(s))
    queue = np.asarray(queue, dtype=np.int64)
    ell = float(inst.packet_size_bits)
    bits = np.asarray(inst.bits_per_assignment, dtype=float)

    arrivals = inst.arrivals[k].astype(np.int64)
    excess = queue + arrivals - inst.buffer_capacity
    drops = np.maximum(0, excess)
    overflow = (excess > 0).astype(np.int64)
    admitted = queue + arrivals - drops

    harvest = float(inst.harvest_j[k])
    battery_j = _clip_battery(battery_j, inst.battery_capacity_j)
    discarded = max(0.0, battery_j + harvest - inst.battery_capacity_j)
    available = battery_j + harvest - discarded

    energy = np.where(inst.link_enabled[k][..., None], inst.energy_j[k], 0.0)
    corrections = dict.fromkeys(CORRECTION_KINDS, 0)

    def carried(alloc):
        return np.floor(np.einsum("njm,m->j", alloc, bits) / ell + 1e-9).astype(np.int64)

    x_exec = x.copy()
    if rule == "truncate":
        served = np.minimum(s, admitted)
    else:
        served = np.minimum(admitted, carried(x_exec))
        corrections["filled_packets"] = int(np.maximum(0, served - s).sum())
    corrections["truncated_users"] = int(np.count_nonzero(served < s))

    used = float(np.sum(energy * x_exec))
    tolerance = _ENERGY_RTOL * max(available, float(inst.battery_capacity_j))
    while used > available + tolerance:
        n, j, m = max(map(tuple, np.argwhere(x_exec)), key=lambda c: (energy[c], c))
        x_exec[n, j, m] = 0
        corrections["energy_removed_assignments"] += 1
        served = np.minimum(served, carried(x_exec))
        used = float(np.sum(energy * x_exec))
    for j in np.flatnonzero((served == 0) & (x_exec.sum(axis=(0, 2)) > 0)):
        x_exec[:, j, :] = 0
        corrections["released_users"] += 1
    used = float(np.sum(energy * x_exec))
    battery_end = _clip_battery(available - used, inst.battery_capacity_j)

    min_packet = truth.min_packet_energy_j[k]
    unavailable = (admitted > 0) & (min_packet > available * (1.0 + _ENERGY_RTOL))
    exhausted = bool(used > 0 and used >= available * (1.0 - 1e-6))
    return TtiOutcome(
        arrivals=arrivals, drops=drops, overflow=overflow, admitted=admitted, served=served,
        queue_end=admitted - served, x=x_exec, harvest_j=harvest, discarded_j=discarded,
        energy_available_j=available, energy_used_j=used, battery_end_j=battery_end, corrections=corrections,
        min_packet_energy_j=min_packet.copy(), user_unavailable=unavailable, battery_exhausted=exhausted,
        energy_limited=bool(exhausted or unavailable.any()),
    )


# ---------------------------------------------------------------------------
# First-decision regret (value-of-information diagnostic)
# ---------------------------------------------------------------------------


def _fixed_first_tti(model: om.Eq40Model, x0: np.ndarray, s0: np.ndarray) -> om.Eq40Model:
    lower, upper = model.col_lower.copy(), model.col_upper.copy()
    for cols, values in ((model.index.x[0], x0), (model.index.s[0], s0)):
        lower[cols] = values
        upper[cols] = values
    return dataclasses.replace(model, col_lower=lower, col_upper=upper)


def first_decision_regret(truth: OnlineTruth, epoch: int, *, queue, battery_j: float, x0, s0, horizon: int,
                          solver: Callable[[om.Eq40Model], om.SolveRecord]) -> dict:
    """Perfect-information optimum of the next ``horizon`` TTIs, unconstrained and with TTI 1 fixed to ``(x0, s0)``.

    Both problems use the true arrivals, gains and harvest of the window and the
    observed state. ``regret_drops = D_fixed - D_opt`` (never negative at
    optimality); ``decision_differs`` compares the executed service with the
    first TTI of the perfect-information optimum. Unless both solves are proven
    optimal (:func:`proven_optimal`), the regret fields are ``None``.
    """

    window = truth.window(epoch, horizon, queue=queue, battery_j=battery_j)
    model = om.build_eq40_model(window)
    best = solver(model)
    fixed = solver(_fixed_first_tti(model, np.asarray(x0), np.asarray(s0)))
    out = {"epoch": int(epoch), "horizon": int(horizon), "optimal_status": best.status, "fixed_status": fixed.status,
           "optimal_wall_time_s": best.wall_time_s, "fixed_wall_time_s": fixed.wall_time_s}
    for label, record in (("optimal", best), ("fixed", fixed)):
        sol = record.solution
        if sol is None:
            out.update({f"{label}_objective": None, f"{label}_drops": None, f"{label}_backlog": None})
        else:
            sol = sol.rounded()
            out.update({f"{label}_objective": int(round(record.objective)), f"{label}_drops": int(sol.d.sum()),
                        f"{label}_backlog": int(sol.Q.sum())})
    complete = proven_optimal(best) and proven_optimal(fixed)  # a regret from unproven incumbents means nothing
    out["regret_objective"] = out["fixed_objective"] - out["optimal_objective"] if complete else None
    out["regret_drops"] = out["fixed_drops"] - out["optimal_drops"] if complete else None
    out["decision_differs"] = (bool(np.any(np.round(best.solution.s[0]).astype(np.int64) != np.asarray(s0)))
                               if best.solution is not None else None)
    return out


# ---------------------------------------------------------------------------
# Whole runs
# ---------------------------------------------------------------------------


_TTI_FIELDS = ("arrivals", "drops", "overflow", "admitted", "served", "queue_end", "x", "harvest_j", "discarded_j",
               "energy_available_j", "energy_used_j", "battery_end_j", "min_packet_energy_j", "user_unavailable",
               "battery_exhausted", "energy_limited")
_RENAMED = {"queue_end": "queue", "battery_end_j": "battery_j"}


@dataclass(eq=False)
class OnlineRun:
    """Trajectory, decisions and diagnostics of one online run."""

    policy: str
    settings: dict
    trajectory: dict
    decisions: list
    regret: list
    buffer_capacity: np.ndarray
    initial_queue: np.ndarray
    initial_battery_j: float
    truth_digest: str

    def executed_solution(self) -> om.Eq40Solution:
        """The executed trajectory as a point of the offline Eq. (40) on the realised data."""

        tr = self.trajectory
        return om.Eq40Solution(x=tr["x"], s=tr["served"], Q=tr["queue"], d=tr["drops"], z=tr["overflow"],
                               b=tr["battery_j"], omega=tr["discarded_j"])

    def digest(self) -> str:
        sha = hashlib.sha256()
        for key in sorted(self.trajectory):
            sha.update(key.encode())
            sha.update(np.ascontiguousarray(self.trajectory[key]).tobytes())
        return sha.hexdigest()

    def summary(self) -> dict:
        tr, steps = self.trajectory, int(self.settings["steps"])
        arrivals, drops, served = int(tr["arrivals"].sum()), int(tr["drops"].sum()), int(tr["served"].sum())
        backlog = int(tr["queue"].sum())
        omega = 1 + steps * int(self.buffer_capacity.sum())
        solved = [d for d in self.decisions if "status" in d]
        walls = [float(d["wall_time_s"]) for d in solved]
        ticks = [d["deterministic_ticks"] for d in solved if d.get("deterministic_ticks") is not None]
        gaps = [d["mip_gap"] for d in solved if d.get("mip_gap") is not None]
        corrections = {kind: int(tr[f"correction_{kind}"].sum()) for kind in CORRECTION_KINDS}
        out = {
            **{k: self.settings[k] for k in ("steps", "horizon", "arrival_source", "channel_source", "execution",
                                             "horizon_mode")},
            "policy": self.policy,
            "arrivals_total": arrivals, "drops_total": drops, "drop_rate": drops / arrivals if arrivals else 0.0,
            "served_total": served, "backlog_sum": backlog, "backlog_mean": backlog / steps,
            "final_backlog": int(tr["queue"][-1].sum()), "drops_per_user": tr["drops"].sum(axis=0).tolist(),
            "occupancy_mean": float(np.mean(tr["queue"] / self.buffer_capacity[None, :])),
            "online_objective": omega * drops + backlog, "online_drop_weight": omega,
            "energy_limited_ttis": int(tr["energy_limited"].sum()),
            "battery_exhausted_ttis": int(tr["battery_exhausted"].sum()),
            "user_unavailable_events": int(tr["user_unavailable"].sum()),
            "battery_min_j": float(tr["battery_j"].min()), "battery_mean_j": float(tr["battery_j"].mean()),
            "energy_used_total_j": float(tr["energy_used_j"].sum()), "harvest_total_j": float(tr["harvest_j"].sum()),
            "discarded_total_j": float(tr["discarded_j"].sum()),
            **{f"corrections_{k}": v for k, v in corrections.items()},
            "corrections_total": int(sum(corrections.values())),
            "solves": len(solved),
            "solves_not_optimal": sum(not d.get("proven_optimal", d["status"] == "optimal") for d in solved),
            "solves_interrupted": sum(not d.get("proven_optimal", d["status"] == "optimal") for d in solved),
            "solves_interrupted_drops_proven": sum(not d.get("proven_optimal", d["status"] == "optimal")
                                                   and bool(d.get("drops_proven")) for d in solved),
            "fallbacks": sum(bool(d.get("fallback")) for d in self.decisions),
            "solve_wall_total_s": float(sum(walls)), "solve_wall_median_s": float(np.median(walls)) if walls else None,
            "solve_wall_max_s": float(max(walls)) if walls else None,
            "deterministic_ticks_total": float(sum(ticks)) if ticks else None,
            "mip_gap_max": float(max(gaps)) if gaps else None,
            "truth_digest": self.truth_digest, "run_digest": self.digest(),
        }
        if self.regret:
            complete = [r for r in self.regret if r["regret_drops"] is not None]
            out.update({
                "regret_epochs": sum(r["regret_drops"] > 0 for r in complete),
                "regret_drops_total": int(sum(r["regret_drops"] for r in complete)),
                "regret_objective_epochs": sum(r["regret_objective"] > 0 for r in complete),
                "decision_differs_epochs": sum(bool(r["decision_differs"]) for r in complete),
                "regret_incomplete": len(self.regret) - len(complete),
            })
        return out


def run_online(truth: OnlineTruth, policy, *, steps: int, horizon: int, arrival_info="none",
               channel_info: str = "oracle", execution: str = "truncate", horizon_mode: str = "receding",
               regret_horizon: int | None = None,
               regret_solver: Callable[[om.Eq40Model], om.SolveRecord] | None = None) -> OnlineRun:
    """Simulate ``steps`` TTIs: observe, plan ``horizon`` TTIs, execute the first, update, replan."""

    steps, horizon = int(steps), int(horizon)
    if steps < 1 or horizon < 1:
        raise ValueError("steps and horizon must be positive.")
    if horizon_mode not in HORIZON_MODES:
        raise ValueError(f"horizon_mode must be one of {HORIZON_MODES}.")
    if execution not in EXECUTION_RULES:
        raise ValueError(f"execution must be one of {EXECUTION_RULES}.")
    needed = steps + horizon - 1 if horizon_mode == "receding" else steps
    if truth.T < needed:
        raise ValueError(f"{steps} steps with receding windows of {horizon} TTIs need {needed} TTIs of realised "
                         f"data (lookahead); only {truth.T} are available.")
    if regret_horizon is not None:
        if regret_solver is None:
            raise ValueError("regret_horizon needs regret_solver.")
        if truth.T < steps + int(regret_horizon) - 1:
            raise ValueError("the regret windows need lookahead data beyond the last step.")

    queue = truth.initial_queue.astype(np.int64).copy()
    battery = float(truth.initial_battery_j)
    records: dict[str, list] = {name: [] for name in _TTI_FIELDS}
    records["planned_served"] = []
    for kind in CORRECTION_KINDS:
        records[f"correction_{kind}"] = []
    decisions, regret = [], []
    for k in range(steps):
        H = horizon if horizon_mode == "receding" else min(horizon, steps - k)
        info = _information(truth, k, H, queue, battery, arrival_info, channel_info)
        start = time.perf_counter()
        plan = policy.plan(info)
        elapsed = time.perf_counter() - start
        x_plan, s_plan = np.asarray(plan.x), np.asarray(plan.s)
        if x_plan.ndim != 4 or s_plan.ndim != 2 or x_plan.shape[0] < 1 or x_plan.shape[0] != s_plan.shape[0]:
            raise InfeasiblePlan("a plan needs x of shape (K, N, J, M) and s of shape (K, J) with K >= 1.")
        out = execute_tti(truth, k, queue=queue, battery_j=battery, x=x_plan[0], s=s_plan[0], rule=execution)
        for name in _TTI_FIELDS:
            records[name].append(getattr(out, name))
        records["planned_served"].append(_integral(s_plan[0], "s"))
        for kind in CORRECTION_KINDS:
            records[f"correction_{kind}"].append(out.corrections[kind])
        decisions.append({**plan.record, "epoch": k, "horizon": H, "fallback": bool(plan.fallback),
                          "decision_wall_time_s": elapsed})
        if regret_horizon is not None:
            regret.append(first_decision_regret(truth, k, queue=queue, battery_j=battery, x0=out.x, s0=out.served,
                                                horizon=int(regret_horizon), solver=regret_solver))
        queue, battery = out.queue_end.copy(), out.battery_end_j

    trajectory = {}
    for name, values in records.items():
        key = _RENAMED.get(name, name)
        trajectory[key] = np.asarray(values)
    info0 = _information(truth, 0, 1, truth.initial_queue, truth.initial_battery_j, "none", channel_info)
    settings = {"steps": steps, "horizon": horizon, "arrival_source": _source_label(arrival_info),
                "channel_source": info0.channel_source, "execution": execution, "horizon_mode": horizon_mode,
                "regret_horizon": regret_horizon, "solver": getattr(getattr(policy, "solver", None), "settings", None),
                "regret_solver": getattr(regret_solver, "settings", None)}
    return OnlineRun(policy=getattr(policy, "name", type(policy).__name__), settings=settings, trajectory=trajectory,
                     decisions=decisions, regret=regret, buffer_capacity=truth.buffer_capacity.copy(),
                     initial_queue=truth.initial_queue.copy(), initial_battery_j=truth.initial_battery_j,
                     truth_digest=truth.digest())


def _source_label(arrival_info) -> str:
    if isinstance(arrival_info, str):
        return arrival_info
    return f"forecast:{getattr(arrival_info, 'name', type(arrival_info).__name__)}"

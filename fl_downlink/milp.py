"""Mathematical formulation of predictive buffer management (Stage II, notebook 19).

At decision epoch ``t`` one base station plans the service of its users over
the next ``H`` intervals with the forecasts issued at origin ``t``. With
planning steps ``k = 0, ..., H - 1`` (interval ``t + k``) and users ``u``:

* data: observed queue ``Q[u]`` (it contains ``A[u, t]``), buffer ``B[u]``,
  capacity ``C[k]``, optional link limit ``c[u]`` and forecasts
  ``F[u, k] = A_hat[u, t + k + 1 | t]`` (the arrivals at the end of interval
  ``t + k``);
* variables: service ``s[u, k]`` (integer), planned queue ``q[u, k + 1]``,
  planned drops ``d[u, k]`` (at the end of interval ``t + k``) and the
  overflow indicator ``z[u, k]`` (binary);
* constraints, with ``q[u, 0] = Q[u]``:

  - ``s[u, k] <= q[u, k]``, ``sum_u s[u, k] <= C[k]``, ``s[u, k] <= c[u]``;
  - ``q[u, k + 1] = q[u, k] - s[u, k] + F[u, k] - d[u, k]``,
    ``0 <= q[u, k + 1] <= B[u]``, ``d[u, k] >= 0``;
  - exact tail drop ``d = max(0, q - s + F - B)``:
    ``d[u, k] <= F[u, k] z[u, k]`` and
    ``d[u, k] <= q[u, k] - s[u, k] + F[u, k] - B[u] z[u, k]``.

* objective: lexicographic, fewest planned drops first, then the least
  accumulated queue ``sum_k sum_u q[u, k + 1]``.

The module states the model in a solver-independent matrix form
(:class:`LinearModel`), gives the exact dynamics it must reproduce
(:func:`rollout`, identical to :class:`fl_downlink.buffers.BufferSimulator`),
an exhaustive reference solver for small instances (:func:`solve_by_enumeration`)
and the interfaces a CPLEX-based solver will implement (:class:`PlanSolver`,
:class:`MilpPlan`, :class:`MilpController`). No solver is bundled; derivations
and references are in ``docs/milp-formulation.md``.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterator, Protocol, Sequence

import numpy as np

from fl_downlink.buffers import InfeasibleDecision

if TYPE_CHECKING:  # pragma: no cover
    from fl_downlink.rolling_horizon import DecisionContext

TOLERANCE = 1e-9
LEXICOGRAPHIC_ORDER: tuple[str, ...] = ("drops", "queue")


def _int_vector(values, n: int, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 0:
        array = np.full(n, float(array))
    if array.shape != (n,) or not np.all(np.isfinite(array)) or np.any(array < 0) \
            or np.any(array != np.rint(array)):
        raise ValueError(f"{name} must contain {n} non-negative integers.")
    return array.astype(np.int64)


def _frozen(array: np.ndarray) -> np.ndarray:
    array = np.array(array, copy=True)
    array.setflags(write=False)
    return array


# ---------------------------------------------------------------------------
# Instance and exact dynamics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlanningInstance:
    """Data of one planning problem: one base station, one decision epoch."""

    queue: np.ndarray
    buffer_capacity: np.ndarray
    capacity: np.ndarray
    arrivals: np.ndarray
    per_user_cap: np.ndarray | None = None
    origin_tti: int = 0
    users: tuple[int, ...] | None = None
    forecast: str = "given"

    def __post_init__(self) -> None:
        arrivals = np.asarray(self.arrivals, dtype=np.float64)
        if arrivals.ndim != 2 or 0 in arrivals.shape:
            raise ValueError("arrivals must be a (users, horizon) array.")
        if not np.all(np.isfinite(arrivals)) or np.any(arrivals < 0):
            raise ValueError("Forecast arrivals must be finite and non-negative.")
        n_users, horizon = arrivals.shape
        queue = _int_vector(self.queue, n_users, "queue")
        buffers = _int_vector(self.buffer_capacity, n_users, "buffer_capacity")
        capacity = _int_vector(self.capacity, horizon, "capacity")
        if np.any(queue > buffers):
            raise ValueError("The observed queue exceeds a buffer.")
        caps = None if self.per_user_cap is None else _frozen(_int_vector(self.per_user_cap, n_users, "per_user_cap"))
        users = tuple(range(1, n_users + 1)) if self.users is None else tuple(int(u) for u in self.users)
        if len(users) != n_users:
            raise ValueError("One label per user is required.")
        integral = bool(np.all(arrivals == np.rint(arrivals)))
        object.__setattr__(self, "arrivals", _frozen(arrivals.astype(np.int64) if integral else arrivals))
        object.__setattr__(self, "queue", _frozen(queue))
        object.__setattr__(self, "buffer_capacity", _frozen(buffers))
        object.__setattr__(self, "capacity", _frozen(capacity))
        object.__setattr__(self, "per_user_cap", caps)
        object.__setattr__(self, "users", users)
        object.__setattr__(self, "origin_tti", int(self.origin_tti))

    @property
    def n_users(self) -> int:
        return int(self.arrivals.shape[0])

    @property
    def horizon(self) -> int:
        return int(self.arrivals.shape[1])

    @property
    def integral(self) -> bool:
        """True when every forecast is an integer (the whole model is then integral)."""

        return self.arrivals.dtype == np.int64

    @property
    def target_ttis(self) -> tuple[int, ...]:
        """TTIs whose arrivals the planning steps use: ``t + 1, ..., t + H``."""

        return tuple(self.origin_tti + k + 1 for k in range(self.horizon))

    def service_upper_bound(self, user: int, step: int) -> int:
        bound = int(self.capacity[step])
        return bound if self.per_user_cap is None else min(bound, int(self.per_user_cap[user]))


@dataclass(frozen=True)
class Rollout:
    """Planned trajectory of a service plan under the forecasts, with exact tail drop."""

    service: np.ndarray   # (U, H)
    queue: np.ndarray     # (U, H + 1); column 0 is the observed queue
    pre_drop: np.ndarray  # (U, H): q - s + F before tail drop
    drops: np.ndarray     # (U, H)
    overflow: np.ndarray  # (U, H): pre_drop > B

    @property
    def total_drops(self):
        return self.drops.sum().item()

    @property
    def total_queue(self):
        return self.queue[:, 1:].sum().item()


def _as_service(instance: PlanningInstance, service) -> np.ndarray:
    array = np.asarray(service, dtype=np.float64)
    if array.shape != (instance.n_users, instance.horizon):
        raise InfeasibleDecision(f"A service plan must have shape {(instance.n_users, instance.horizon)}.")
    if not np.all(np.isfinite(array)) or np.any(array < 0) or np.any(array != np.rint(array)):
        raise InfeasibleDecision("Service must consist of non-negative integers.")
    return array.astype(np.int64)


def rollout(instance: PlanningInstance, service) -> Rollout:
    """Apply a service plan to the forecasts with the simulator's timing and tail drop.

    Raises :class:`~fl_downlink.buffers.InfeasibleDecision` if the plan serves
    more than is planned to be queued, exceeds the capacity or a link limit.
    """

    service = _as_service(instance, service)
    n_users, horizon = instance.n_users, instance.horizon
    dtype = np.int64 if instance.integral else np.float64
    buffers = instance.buffer_capacity
    queue = np.zeros((n_users, horizon + 1), dtype=dtype)
    pre_drop = np.zeros((n_users, horizon), dtype=dtype)
    drops = np.zeros((n_users, horizon), dtype=dtype)
    queue[:, 0] = instance.queue
    for k in range(horizon):
        s = service[:, k]
        if np.any(s > queue[:, k] + TOLERANCE):
            raise InfeasibleDecision(f"Step {k}: service {s.tolist()} exceeds the planned queue {queue[:, k].tolist()}.")
        if s.sum() > instance.capacity[k]:
            raise InfeasibleDecision(f"Step {k}: service total {s.sum()} exceeds capacity {instance.capacity[k]}.")
        if instance.per_user_cap is not None and np.any(s > instance.per_user_cap):
            raise InfeasibleDecision(f"Step {k}: service exceeds a per-user link limit.")
        pre_drop[:, k] = queue[:, k] - s + instance.arrivals[:, k]
        drops[:, k] = np.maximum(0, pre_drop[:, k] - buffers)
        queue[:, k + 1] = pre_drop[:, k] - drops[:, k]
    return Rollout(service=service, queue=queue, pre_drop=pre_drop, drops=drops,
                   overflow=pre_drop > buffers[:, None])


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Objective:
    """Lexicographic (drops, then queue) or weighted ``w_d * drops + w_q * queue``."""

    kind: str = "lexicographic"
    drop_weight: float = 1.0
    queue_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.kind not in ("lexicographic", "weighted"):
            raise ValueError("kind must be 'lexicographic' or 'weighted'.")
        if not (np.isfinite(self.drop_weight) and np.isfinite(self.queue_weight)) \
                or self.drop_weight <= 0 or self.queue_weight < 0:
            raise ValueError("Weights must be finite, with a positive drop weight.")

    @classmethod
    def lexicographic(cls) -> "Objective":
        return cls()

    @classmethod
    def weighted(cls, drop_weight: float, queue_weight: float = 1.0) -> "Objective":
        return cls("weighted", float(drop_weight), float(queue_weight))

    def key(self, total_drops, total_queue):
        if self.kind == "lexicographic":
            return (round(float(total_drops), 9), round(float(total_queue), 9))
        return round(self.drop_weight * float(total_drops) + self.queue_weight * float(total_queue), 9)


def sufficient_drop_weight(instance: PlanningInstance, queue_weight: float = 1.0) -> float:
    """Drop weight that makes the weighted objective lexicographic (integer forecasts only).

    With integer forecasts, plans with different drop totals differ by at least
    one packet, while the accumulated queue lies in ``[0, H * sum_u B[u]]``; any
    ``w_d > w_q * H * sum_u B[u]`` therefore ranks plans by drops first.
    """

    if not instance.integral:
        raise ValueError("The weighted form is exactly lexicographic only for integer forecasts; "
                         "use a pre-emptive (lexicographic) solve for continuous forecasts.")
    return float(queue_weight) * (instance.horizon * int(instance.buffer_capacity.sum()) + 1)


# ---------------------------------------------------------------------------
# Exhaustive reference solver (small instances only)
# ---------------------------------------------------------------------------


def _enumerate(instance: PlanningInstance) -> Iterator[tuple[np.ndarray, float, float]]:
    n_users, horizon = instance.n_users, instance.horizon
    buffers = instance.buffer_capacity

    def recurse(step: int, queue: np.ndarray, prefix: list, drops: float, occupancy: float):
        if step == horizon:
            yield np.array(prefix, dtype=np.int64).T.copy(), drops, occupancy
            return
        limit = int(instance.capacity[step])
        ranges = [range(min(int(np.floor(queue[u] + TOLERANCE)), instance.service_upper_bound(u, step)) + 1)
                  for u in range(n_users)]
        for choice in itertools.product(*ranges):
            if sum(choice) > limit:
                continue
            s = np.asarray(choice)
            pre = queue - s + instance.arrivals[:, step]
            dropped = np.maximum(0, pre - buffers)
            following = pre - dropped
            yield from recurse(step + 1, following, prefix + [s], drops + dropped.sum(), occupancy + following.sum())

    yield from recurse(0, instance.queue.astype(np.float64 if not instance.integral else np.int64), [], 0, 0)


def enumerate_service_plans(instance: PlanningInstance) -> Iterator[np.ndarray]:
    """Every feasible integer service plan (shape ``(U, H)``) under the forecasts."""

    for plan, _, _ in _enumerate(instance):
        yield plan


@dataclass(frozen=True)
class EnumerationResult:
    best_value: tuple | float
    optimal_plans: tuple[np.ndarray, ...]
    n_plans: int


def solve_by_enumeration(instance: PlanningInstance, objective: Objective | None = None,
                         max_plans: int = 2_000_000) -> EnumerationResult:
    """Exact optimum by enumerating every feasible plan; returns all optimal plans."""

    objective = objective or Objective()
    best, plans, count, raw = None, [], 0, None
    for plan, drops, occupancy in _enumerate(instance):
        count += 1
        if count > max_plans:
            raise RuntimeError(f"More than {max_plans} plans: the instance is too large for enumeration.")
        key = objective.key(drops, occupancy)
        if best is None or key < best:
            best, plans, raw = key, [plan], (drops, occupancy)
        elif key == best:
            plans.append(plan)
    if objective.kind == "lexicographic":
        convert = int if instance.integral else float
        value = (convert(raw[0]), convert(raw[1]))
    else:
        value = float(best)
    return EnumerationResult(best_value=value, optimal_plans=tuple(plans), n_plans=count)


# ---------------------------------------------------------------------------
# Solver-independent matrix form
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlanVariables:
    service: np.ndarray
    queue: np.ndarray
    drops: np.ndarray
    overflow: np.ndarray | None


@dataclass(frozen=True)
class VariableLayout:
    """Column order: s[u, k], q[u, k + 1], d[u, k] and, for exact tail drop, z[u, k]."""

    n_users: int
    horizon: int
    initial_queue: tuple
    has_overflow: bool = True

    @property
    def n_variables(self) -> int:
        return self.n_users * self.horizon * (4 if self.has_overflow else 3)

    def index(self, kind: str, user: int, step: int) -> int:
        n_users, horizon = self.n_users, self.horizon
        if not 0 <= user < n_users:
            raise IndexError(user)
        block = {"s": 0, "q": 1, "d": 2, "z": 3}[kind]
        if kind == "z" and not self.has_overflow:
            raise KeyError("This model has no overflow indicators.")
        position = step - 1 if kind == "q" else step
        if not 0 <= position < horizon:
            raise IndexError(step)
        return block * n_users * horizon + user * horizon + position

    def names(self, users: Sequence[int]) -> tuple[str, ...]:
        names = [""] * self.n_variables
        kinds = ("s", "q", "d", "z") if self.has_overflow else ("s", "q", "d")
        for kind in kinds:
            for u, label in enumerate(users):
                for k in range(self.horizon):
                    step = k + 1 if kind == "q" else k
                    names[self.index(kind, u, step)] = f"{kind}[u{label},k{step}]"
        return tuple(names)

    def encode(self, plan: Rollout) -> np.ndarray:
        x = np.zeros(self.n_variables)
        for u in range(self.n_users):
            for k in range(self.horizon):
                x[self.index("s", u, k)] = plan.service[u, k]
                x[self.index("q", u, k + 1)] = plan.queue[u, k + 1]
                x[self.index("d", u, k)] = plan.drops[u, k]
                if self.has_overflow:
                    x[self.index("z", u, k)] = float(plan.overflow[u, k])
        return x

    def decode(self, x) -> PlanVariables:
        x = np.asarray(x, dtype=np.float64)
        shape = (self.n_users, self.horizon)
        service, drops = np.zeros(shape), np.zeros(shape)
        overflow = np.zeros(shape, dtype=bool) if self.has_overflow else None
        queue = np.zeros((self.n_users, self.horizon + 1))
        queue[:, 0] = self.initial_queue
        for u in range(self.n_users):
            for k in range(self.horizon):
                service[u, k] = x[self.index("s", u, k)]
                queue[u, k + 1] = x[self.index("q", u, k + 1)]
                drops[u, k] = x[self.index("d", u, k)]
                if self.has_overflow:
                    overflow[u, k] = x[self.index("z", u, k)] > 0.5
        return PlanVariables(service=np.rint(service).astype(np.int64), queue=queue, drops=drops, overflow=overflow)


@dataclass(frozen=True)
class LinearModel:
    """``min c x`` subject to ``A_ub x <= b_ub``, ``A_eq x = b_eq``, bounds and integrality."""

    layout: VariableLayout
    names: tuple[str, ...]
    lower: np.ndarray
    upper: np.ndarray
    integrality: np.ndarray
    A_ub: np.ndarray
    b_ub: np.ndarray
    ub_names: tuple[str, ...]
    A_eq: np.ndarray
    b_eq: np.ndarray
    eq_names: tuple[str, ...]
    objectives: dict
    tail_drop: str

    @property
    def n_variables(self) -> int:
        return len(self.names)

    def feasible_mask(self, points, tol: float = 1e-7, chunk: int = 100_000) -> np.ndarray:
        """Feasibility of each row of ``points`` (bounds, integrality and every constraint)."""

        points = np.atleast_2d(np.asarray(points, dtype=np.float64))
        integer = self.integrality.astype(bool)
        result = np.empty(points.shape[0], dtype=bool)
        for start in range(0, points.shape[0], chunk):
            x = points[start:start + chunk]
            ok = np.all(x >= self.lower - tol, axis=1) & np.all(x <= self.upper + tol, axis=1)
            ok &= np.all(np.abs(x[:, integer] - np.rint(x[:, integer])) <= tol, axis=1)
            if self.A_ub.size:
                ok &= np.all(x @ self.A_ub.T <= self.b_ub + tol, axis=1)
            if self.A_eq.size:
                ok &= np.all(np.abs(x @ self.A_eq.T - self.b_eq) <= tol, axis=1)
            result[start:start + chunk] = ok
        return result

    def is_feasible(self, x, tol: float = 1e-7) -> bool:
        return bool(self.feasible_mask(np.asarray(x)[None, :], tol)[0])

    def violations(self, x, tol: float = 1e-7) -> list[tuple[str, float]]:
        """Names and sizes of violated rows and bounds (for diagnostics)."""

        x = np.asarray(x, dtype=np.float64)
        found = [(f"bound:{n}", float(lo - v)) for n, v, lo in zip(self.names, x, self.lower) if v < lo - tol]
        found += [(f"bound:{n}", float(v - hi)) for n, v, hi in zip(self.names, x, self.upper) if v > hi + tol]
        found += [(n, float(r)) for n, r in zip(self.ub_names, self.A_ub @ x - self.b_ub) if r > tol]
        found += [(n, float(r)) for n, r in zip(self.eq_names, self.A_eq @ x - self.b_eq) if abs(r) > tol]
        return found

    def objective_value(self, x, name: str) -> float:
        value = float(self.objectives[name] @ np.asarray(x, dtype=np.float64))
        return round(value, 9)

    def objective_vector(self, objective: Objective) -> np.ndarray:
        if objective.kind != "weighted":
            raise ValueError("A lexicographic objective has one vector per priority level: "
                             "use objectives['drops'] then objectives['queue'].")
        return objective.drop_weight * self.objectives["drops"] + objective.queue_weight * self.objectives["queue"]

    def to_scipy(self, c) -> dict:
        """Keyword arguments for ``scipy.optimize.milp`` (independent cross-checks only)."""

        from scipy.optimize import Bounds, LinearConstraint

        constraints = []
        if self.A_ub.size:
            constraints.append(LinearConstraint(self.A_ub, -np.inf, self.b_ub))
        if self.A_eq.size:
            constraints.append(LinearConstraint(self.A_eq, self.b_eq, self.b_eq))
        return {"c": np.asarray(c, dtype=np.float64), "integrality": self.integrality.astype(int),
                "bounds": Bounds(self.lower, self.upper), "constraints": constraints}

    def summary(self) -> dict[str, int]:
        kinds = [n.split("[")[0] for n in self.names]
        out = {f"variables_{k}": kinds.count(k) for k in ("s", "q", "d", "z") if k in kinds}
        out.update(variables=self.n_variables, integer=int(self.integrality.sum()),
                   inequality_rows=int(self.A_ub.shape[0]), equality_rows=int(self.A_eq.shape[0]))
        return out


def build_linear_model(instance: PlanningInstance, *, tail_drop: str = "exact") -> LinearModel:
    """Matrix form of the planning problem.

    ``tail_drop="exact"`` adds the overflow indicators and the two rows that
    make ``d = max(0, q - s + F - B)`` hold at every feasible point.
    ``"relaxed"`` omits them; it is kept only to show (notebook 19) that the
    relaxation admits voluntary drops and must not be used for decisions.
    """

    if tail_drop not in ("exact", "relaxed"):
        raise ValueError("tail_drop must be 'exact' or 'relaxed'.")
    exact = tail_drop == "exact"
    n_users, horizon = instance.n_users, instance.horizon
    layout = VariableLayout(n_users, horizon, tuple(instance.queue.tolist()), has_overflow=exact)
    n = layout.n_variables
    lower, upper, integrality = np.zeros(n), np.zeros(n), np.zeros(n, dtype=np.int64)
    arrivals = instance.arrivals.astype(np.float64)
    buffers = instance.buffer_capacity.astype(np.float64)
    observed = instance.queue.astype(np.float64)
    ub_rows, ub_rhs, ub_names, eq_rows, eq_rhs, eq_names = [], [], [], [], [], []
    drops_vector, queue_vector = np.zeros(n), np.zeros(n)
    for k in range(horizon):
        capacity_row = np.zeros(n)
        for u in range(n_users):
            label = instance.users[u]
            s, q_next, d = layout.index("s", u, k), layout.index("q", u, k + 1), layout.index("d", u, k)
            q_now = layout.index("q", u, k) if k > 0 else None
            constant = observed[u] if k == 0 else 0.0  # q[u, 0] = Q[u] is data
            upper[s], integrality[s] = instance.service_upper_bound(u, k), 1
            upper[q_next] = buffers[u]
            upper[d] = np.inf
            drops_vector[d], queue_vector[q_next] = 1.0, 1.0
            capacity_row[s] = 1.0
            row = np.zeros(n)  # q[k+1] - q[k] + s[k] + d[k] = F[k]
            row[[q_next, s, d]] = 1.0
            if q_now is not None:
                row[q_now] = -1.0
            eq_rows.append(row), eq_rhs.append(arrivals[u, k] + constant), eq_names.append(f"balance[u{label},k{k}]")
            row = np.zeros(n)  # s[k] <= q[k]
            row[s] = 1.0
            if q_now is not None:
                row[q_now] = -1.0
            ub_rows.append(row), ub_rhs.append(constant), ub_names.append(f"service_within_queue[u{label},k{k}]")
            if exact:
                z = layout.index("z", u, k)
                upper[z], integrality[z] = 1.0, 1
                row = np.zeros(n)  # d[k] <= F[k] z[k]
                row[d], row[z] = 1.0, -arrivals[u, k]
                ub_rows.append(row), ub_rhs.append(0.0), ub_names.append(f"drop_only_on_overflow[u{label},k{k}]")
                row = np.zeros(n)  # d[k] <= q[k] - s[k] + F[k] - B z[k]
                row[d], row[s], row[z] = 1.0, 1.0, buffers[u]
                if q_now is not None:
                    row[q_now] = -1.0
                ub_rows.append(row), ub_rhs.append(arrivals[u, k] + constant)
                ub_names.append(f"drop_at_most_excess[u{label},k{k}]")
        ub_rows.append(capacity_row), ub_rhs.append(float(instance.capacity[k])), ub_names.append(f"capacity[k{k}]")
    return LinearModel(
        layout=layout, names=layout.names(instance.users), lower=lower, upper=upper, integrality=integrality,
        A_ub=np.vstack(ub_rows), b_ub=np.asarray(ub_rhs), ub_names=tuple(ub_names),
        A_eq=np.vstack(eq_rows), b_eq=np.asarray(eq_rhs), eq_names=tuple(eq_names),
        objectives={"drops": drops_vector, "queue": queue_vector}, tail_drop=tail_drop)


def enumerate_integer_points(instance: PlanningInstance, model: LinearModel,
                             drop_margin: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Every integer (s, d[, z]) in a box, with q from the balance rows, and the tail-drop truth.

    The box is ``0 <= s <= C[k]``, ``0 <= d <= F + drop_margin`` and ``z`` in
    {0, 1}. ``truth`` marks the points that reproduce the simulator: feasible
    service, ``d = max(0, q - s + F - B)`` and, when present, ``z = 1`` only if
    ``q - s + F >= B`` and ``z = 0`` only if ``q - s + F <= B``.
    """

    if not instance.integral:
        raise ValueError("Exhaustive point enumeration needs integer forecasts.")
    layout = model.layout
    n_users, horizon = instance.n_users, instance.horizon
    axes = [("s", u, k, np.arange(int(instance.capacity[k]) + 1)) for u in range(n_users) for k in range(horizon)]
    axes += [("d", u, k, np.arange(int(instance.arrivals[u, k]) + drop_margin + 1))
             for u in range(n_users) for k in range(horizon)]
    if layout.has_overflow:
        axes += [("z", u, k, np.array([0, 1])) for u in range(n_users) for k in range(horizon)]
    grids = np.meshgrid(*[values for *_, values in axes], indexing="ij")
    points = np.zeros((grids[0].size, model.n_variables))
    for (kind, u, k, _), grid in zip(axes, grids):
        points[:, layout.index(kind, u, k)] = grid.ravel()
    truth = np.ones(points.shape[0], dtype=bool)
    queue = np.tile(instance.queue.astype(np.float64), (points.shape[0], 1))
    buffers = instance.buffer_capacity.astype(np.float64)
    for k in range(horizon):
        s = points[:, [layout.index("s", u, k) for u in range(n_users)]]
        d = points[:, [layout.index("d", u, k) for u in range(n_users)]]
        pre = queue - s + instance.arrivals[:, k]
        following = pre - d
        points[:, [layout.index("q", u, k + 1) for u in range(n_users)]] = following
        ok = np.all(s <= queue + TOLERANCE, axis=1) & (s.sum(axis=1) <= instance.capacity[k])
        if instance.per_user_cap is not None:
            ok &= np.all(s <= instance.per_user_cap, axis=1)
        ok &= np.all(np.abs(d - np.maximum(0, pre - buffers)) <= TOLERANCE, axis=1)
        if layout.has_overflow:
            z = points[:, [layout.index("z", u, k) for u in range(n_users)]]
            ok &= np.all(np.where(z > 0.5, pre >= buffers - TOLERANCE, pre <= buffers + TOLERANCE), axis=1)
        truth &= ok
        queue = following
    return points, truth


# ---------------------------------------------------------------------------
# Plans, solvers and the controller interface
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MilpPlan:
    """A solved plan: what a solver returns for one epoch (only the first column is applied)."""

    service: np.ndarray
    queue: np.ndarray
    drops: np.ndarray
    overflow: np.ndarray
    total_drops: float
    total_queue: float
    status: str
    solver: str
    solve_seconds: float | None = None
    mip_gap: float | None = None

    @property
    def first_decision(self) -> np.ndarray:
        return np.array(self.service[:, 0], dtype=np.int64)


def plan_from_rollout(plan: Rollout, *, solver: str, status: str = "optimal", solve_seconds: float | None = None,
                      mip_gap: float | None = None) -> MilpPlan:
    return MilpPlan(service=plan.service, queue=plan.queue, drops=plan.drops, overflow=plan.overflow,
                    total_drops=plan.total_drops, total_queue=plan.total_queue, status=status, solver=solver,
                    solve_seconds=solve_seconds, mip_gap=mip_gap)


def plan_from_solution(instance: PlanningInstance, model: LinearModel, x, *, solver: str, status: str = "optimal",
                       solve_seconds: float | None = None, mip_gap: float | None = None,
                       tol: float = 1e-6) -> MilpPlan:
    """Turn a solver's variable vector into a plan, checking it against the exact dynamics."""

    decoded = model.layout.decode(x)
    exact = rollout(instance, decoded.service)
    if not (np.allclose(decoded.queue, exact.queue, atol=tol) and np.allclose(decoded.drops, exact.drops, atol=tol)):
        raise ValueError("The solution's queues or drops differ from the tail-drop dynamics of its service plan.")
    return plan_from_rollout(exact, solver=solver, status=status, solve_seconds=solve_seconds, mip_gap=mip_gap)


def check_plan(instance: PlanningInstance, plan: MilpPlan, tol: float = 1e-6) -> None:
    """Raise if a plan is infeasible or inconsistent with the exact dynamics of its service."""

    exact = rollout(instance, plan.service)
    problems = []
    if np.shape(plan.queue) != exact.queue.shape or not np.allclose(plan.queue, exact.queue, atol=tol):
        problems.append("queues")
    if np.shape(plan.drops) != exact.drops.shape or not np.allclose(plan.drops, exact.drops, atol=tol):
        problems.append("drops")
    if abs(plan.total_drops - exact.total_drops) > tol or abs(plan.total_queue - exact.total_queue) > tol:
        problems.append("totals")
    pre, buffers = exact.pre_drop, instance.buffer_capacity[:, None]
    overflow = np.asarray(plan.overflow, dtype=bool)
    if overflow.shape != pre.shape or np.any(overflow & (pre < buffers - tol)) or np.any(~overflow & (pre > buffers + tol)):
        problems.append("overflow indicators")
    if problems:
        raise ValueError(f"Plan from {plan.solver} is inconsistent with tail drop: {', '.join(problems)}.")


class PlanSolver(Protocol):
    """What a solver for the planning problem must provide (CPLEX in notebook 20)."""

    name: str

    def solve(self, instance: PlanningInstance, objective: Objective) -> MilpPlan: ...


def _tie_break_key(plan: np.ndarray) -> tuple:
    # Reference convention only: serve more packets earlier, then favour lower user indices.
    return tuple(-int(plan[:, k].sum()) for k in range(plan.shape[1])) + tuple(-int(v) for v in plan.T.ravel())


@dataclass(frozen=True)
class EnumerationSolver:
    """Exact reference solver for small instances (exhaustive enumeration, deterministic ties)."""

    max_plans: int = 2_000_000
    name: str = "enumeration"

    def solve(self, instance: PlanningInstance, objective: Objective | None = None) -> MilpPlan:
        result = solve_by_enumeration(instance, objective or Objective(), max_plans=self.max_plans)
        chosen = min(result.optimal_plans, key=_tie_break_key)
        return plan_from_rollout(rollout(instance, chosen), solver=self.name)


def instance_from_context(context: "DecisionContext", *, horizon: int | None = None, forecast: str = "counts",
                          capacity_profile: Sequence[int] | None = None) -> PlanningInstance:
    """Planning instance for one epoch of :func:`fl_downlink.rolling_horizon.run_rolling_horizon`."""

    state, block, config = context.state, context.forecasts, context.config
    if config.resource_grid is not None:
        raise NotImplementedError("Resource-block assignment is documented in docs/milp-formulation.md "
                                  "but not part of the implemented formulation.")
    if block.origin_tti != state.tti:
        raise ValueError("The forecasts were not issued at the current epoch.")
    available = len(block.target_ttis)
    steps = available if horizon is None else int(horizon)
    if not 1 <= steps <= available:
        raise ValueError(f"horizon must be between 1 and {available}.")
    if forecast == "counts":
        arrivals = np.asarray(block.counts)[:, :steps]
    elif forecast == "mean":
        arrivals = np.asarray(block.mean)[:, :steps]
    else:
        raise ValueError("forecast must be 'counts' or 'mean'.")
    if capacity_profile is None:
        capacity = np.full(steps, int(context.capacity))
    else:
        capacity = np.asarray(capacity_profile)
        if capacity.shape != (steps,):
            raise ValueError("capacity_profile needs one value per planning step.")
    return PlanningInstance(queue=state.queue, buffer_capacity=config.buffer_capacity, capacity=capacity,
                            arrivals=arrivals, per_user_cap=config.per_user_cap, origin_tti=state.tti,
                            users=block.users, forecast=forecast)


@dataclass
class MilpController:
    """Rolling-horizon controller: plan over the horizon, apply the first step (receding horizon)."""

    solver: PlanSolver
    objective: Objective = field(default_factory=Objective)
    horizon: int | None = None
    forecast: str = "counts"
    name: str = "milp"
    plans: list = field(default_factory=list)

    def decide(self, context: "DecisionContext") -> np.ndarray:
        instance = instance_from_context(context, horizon=self.horizon, forecast=self.forecast)
        plan = self.solver.solve(instance, self.objective)
        check_plan(instance, plan)
        self.plans.append(plan)
        return plan.first_decision

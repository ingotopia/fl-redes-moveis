"""Full MILP of Document A, Eq. (40a)-(40p): OFDMA, MCS, energy harvesting, battery and finite buffers.

This module implements the supervisor's formulation exactly as written in
Document A (``proposta_redes_moveis.pdf``, Section 9.3), for the **offline**
case: arrivals ``A``, channel gains ``alpha`` and harvested energy ``H`` are
known for the whole horizon (decision 4 of the supervisor's decision
document). The auxiliary aggregate-capacity model in :mod:`fl_downlink.milp`
is kept unchanged; nothing here replaces or modifies Stage I.

Notation and units (Document A, Tables 2 and 3)
-----------------------------------------------
Sets ``T = {1..T}`` (TTIs), ``N = {1..N}`` (subcarriers), ``J = {1..J}``
(users) and ``M+ = {1..M}`` (MCSs with positive rate only; the inactive level
is represented by not assigning the subcarrier).

========================  ===========  =========================================
symbol                    unit         meaning
========================  ===========  =========================================
``tau``                   s            TTI duration
``r_m``                   bit/s        useful rate per subcarrier of MCS ``m``
``gamma_m``               linear       SNR required by MCS ``m`` (never dB here)
``alpha[i, n, j]``        linear       downlink power gain; 0 disables the link
``sigma2``                W            noise power per subcarrier
``p[i, n, j, m]``         W            ``sigma2 * gamma_m / alpha``, Eq. (2)
``e[i, n, j, m]``         J            ``tau * p``, Eq. (3)
``H[i]``                  J            energy harvested at the start of TTI i
``Bmax``, ``b0``          J            battery capacity, initial energy
``ell``                   bit          packet size
``A[i, j]``               packets      arrivals at the start of TTI i
``F[j]``, ``Q0[j]``       packets      buffer capacity, initial queue
``Omega``                 --           ``1 + T * sum_j F_j``, Eq. (38)
========================  ===========  =========================================

Variables: ``x[i,n,j,m]`` binary, ``s[i,j]`` (packets served), ``Q[i,j]``
(queue at the end of TTI i, after transmission), ``d[i,j]`` (packets refused
at admission), ``z[i,j]`` (overflow indicator), ``b[i]`` (battery at the end
of TTI i) and ``omega[i]`` (part of ``H[i]`` that is not stored).

Order of events inside TTI i (Document A, Section 5.4): the TTI starts with
``Q[i-1, j]`` and ``b[i-1]``; ``A[i, j]`` packets and ``H[i]`` joules arrive
and the storage limits are applied; ``s[i, j]`` packets are transmitted; the
TTI ends with ``Q[i, j]`` and ``b[i]``. Packets arriving at the start of a TTI
can be served in that same TTI; harvested energy of TTI i can be spent in TTI
i, never earlier (energy causality).

Row families and labels
-----------------------
Every constraint row carries a label such as ``"40c[i=2,j=1]"`` with 1-based
indices, as in Document A. Two-sided constraints are split into two labelled
rows: ``"40f.lower"``/``"40f.upper"`` and ``"40k.lower"``/``"40k.upper"``.
(40m) and (40n) are variable bounds, (40o) and (40p) are variable domains.
The rows are written literally, including the redundancies of the published
formulation: (40d) is implied by (40e) with ``Q >= 0``, the lower side of
(40f) is implied by (40e) with ``s >= 0``, and (40g) is the upper side of
(40f) rewritten. Presolve removes them; they are kept so that every equation
of Eq. (40) can be traced to rows of the matrix.

Per TTI there are ``N + 9 J + 3`` rows and ``N J M + 4 J + 2`` columns.

Energy unit of the matrix
-------------------------
Rows (40k)-(40l) and the bounds (40m) are written in an energy unit of ``u``
joules (``Eq40Model.energy_unit_j``); ``b`` and ``omega`` columns hold
energies in that unit and every :class:`Eq40Solution` is converted back to
joules. By default ``u = 10 ** (floor(log10(max(Bmax, max_i H_i))) - 2)``, so
that ``Bmax`` lies between 100 and 1000 units: with the base article's
magnitudes (energies of 1e-11 to 1e-7 J per allocation) ``u`` is a microjoule.
This is a change of unit, not a reformulation: (40k)-(40m) are multiplied by
``1 / u``. It is needed because solver feasibility tolerances are absolute
(1e-6 in CPLEX, 1e-7 in HiGHS); written in joules, the model let HiGHS spend
energy that the battery did not hold (see the microjoule regression tests).
"""

from __future__ import annotations

import functools
import hashlib
import itertools
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy import sparse

__all__ = [
    "ROW_FAMILIES",
    "DOMAIN_FAMILIES",
    "BufferReplay",
    "Eq40Instance",
    "Eq40Model",
    "Eq40Solution",
    "Row",
    "SolveRecord",
    "VariableIndex",
    "VerificationReport",
    "Violation",
    "brute_force_optimum",
    "build_eq40_model",
    "db_to_linear",
    "derive_states",
    "energy_unit_for",
    "peak_rss_mb",
    "replay_with_buffer_simulator",
    "solve_highs",
    "solve_highs_lexicographic",
    "trajectory",
    "verify_solution",
]

# Fingerprint of the source this module was imported from: a notebook kernel that imported an older version
# reports it as stale (fl_downlink.eq40_online_experiments.stale_modules).
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

ROW_FAMILIES = (
    "40b", "40c", "40d", "40e", "40f.lower", "40f.upper", "40g", "40h", "40i", "40j",
    "40k.lower", "40k.upper", "40l",
)
# Variable kind -> family reported when its bound or integrality fails. ``x`` of
# a disabled link (zero gain) is reported as "x.disabled" (Document A, Section 2.5).
DOMAIN_FAMILIES = {
    "x": "40o.x", "z": "40o.z", "s": "40n.s", "d": "40n.d", "Q": "40n.Q", "b": "40m.b", "omega": "40m.omega",
}
_KIND_KEYS = {"x": ("i", "n", "j", "m"), "s": ("i", "j"), "Q": ("i", "j"), "d": ("i", "j"), "z": ("i", "j"),
              "b": ("i",), "omega": ("i",)}
_INTEGER_KINDS = ("x", "z", "s", "d", "Q")
DEFAULT_TOL = 1e-6  # feasibility tolerance of the checks: CPLEX's default (HiGHS uses 1e-7)
DEFAULT_INT_TOL = 1e-5  # integrality tolerance: CPLEX's default (HiGHS uses 1e-6)


@dataclass(frozen=True)
class Violation:
    """A constraint, bound or integrality condition that fails, with its 1-based label."""

    family: str
    name: str
    amount: float


def _label(prefix: str, idx, keys) -> str:
    return f"{prefix}[" + ",".join(f"{k}={int(v) + 1}" for k, v in zip(keys, idx)) + "]"


def _close_int(value: float):
    """Return ``int(value)`` when ``value`` is integral up to round-off, else the float."""

    rounded = round(float(value))
    return int(rounded) if abs(float(value) - rounded) <= 1e-6 * (1.0 + abs(float(value))) else float(value)


def energy_unit_for(instance) -> float:
    """Default energy unit of the matrix in joules: ``10 ** (floor(log10(max(Bmax, max H))) - 2)``."""

    scale = max(float(instance.battery_capacity_j), float(np.max(instance.harvest_j)))
    return float(10.0 ** (math.floor(math.log10(scale)) - 2))


def db_to_linear(value_db):
    """Convert decibels to a linear power ratio, ``10 ** (dB / 10)``."""

    out = np.power(10.0, np.asarray(value_db, dtype=float) / 10.0)
    return float(out) if out.ndim == 0 else out


# ---------------------------------------------------------------------------
# Instance
# ---------------------------------------------------------------------------


def _scalar(value, name: str, *, positive: bool = True) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a real number.") from error
    if not math.isfinite(number) or (number <= 0 if positive else number < 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'non-negative'}.")
    return number


def _ladder(values, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if (arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)) or np.any(arr <= 0)
            or np.any(np.diff(arr) <= 0)):
        raise ValueError(f"{name} must be a non-empty vector of finite, positive and strictly increasing "
                         f"values (Document A, Eq. (1)); SNR thresholds are linear, not dB.")
    return arr


def _counts(values, shape: tuple[int, ...], name: str, *, minimum: int = 0) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {arr.shape}.")
    if not np.all(np.isfinite(arr)) or np.any(arr < minimum) or np.any(arr != np.round(arr)):
        raise ValueError(f"{name} must contain integers >= {minimum}.")
    return arr.astype(np.int64)


@dataclass(frozen=True, eq=False)
class Eq40Instance:
    """Offline instance of Eq. (40) in SI units (see the module docstring).

    ``gains`` has shape ``(T, N, J)`` and defines the three index sets; a zero
    gain disables the link (its ``x`` variables are fixed at 0 and Eq. (2) is
    never evaluated for it). Negative or non-finite gains are rejected.
    """

    tau_s: float
    rates_bps: Sequence[float]
    snr_thresholds: Sequence[float]
    gains: np.ndarray
    noise_power_w: float
    harvest_j: Sequence[float]
    battery_capacity_j: float
    initial_battery_j: float
    packet_size_bits: float
    arrivals: np.ndarray
    buffer_capacity: Sequence[int]
    initial_queue: Sequence[int]

    def __post_init__(self) -> None:
        put = lambda name, value: object.__setattr__(self, name, value)  # noqa: E731
        put("tau_s", _scalar(self.tau_s, "tau_s"))
        rates = _ladder(self.rates_bps, "rates_bps")
        gammas = _ladder(self.snr_thresholds, "snr_thresholds")
        if rates.size != gammas.size:
            raise ValueError("rates_bps and snr_thresholds must have one entry per MCS.")
        gains = np.asarray(self.gains, dtype=float)
        if gains.ndim != 3 or 0 in gains.shape:
            raise ValueError(f"gains must have shape (T, N, J), got {gains.shape}.")
        if not np.all(np.isfinite(gains)) or np.any(gains < 0):
            raise ValueError("gains must be finite and non-negative; a zero gain disables the link.")
        T, N, J = gains.shape
        put("noise_power_w", _scalar(self.noise_power_w, "noise_power_w"))
        harvest = np.asarray(self.harvest_j, dtype=float)
        if harvest.shape != (T,) or not np.all(np.isfinite(harvest)) or np.any(harvest < 0):
            raise ValueError(f"harvest_j must contain {T} finite, non-negative energies in joules.")
        put("battery_capacity_j", _scalar(self.battery_capacity_j, "battery_capacity_j"))
        b0 = float(self.initial_battery_j)
        if not (math.isfinite(b0) and 0.0 <= b0 <= self.battery_capacity_j):
            raise ValueError("initial_battery_j must lie in [0, battery_capacity_j].")
        put("initial_battery_j", b0)
        put("packet_size_bits", _scalar(self.packet_size_bits, "packet_size_bits"))
        arrivals = _counts(self.arrivals, (T, J), "arrivals")
        capacity = _counts(self.buffer_capacity, (J,), "buffer_capacity", minimum=1)
        queue = _counts(self.initial_queue, (J,), "initial_queue")
        if np.any(queue > capacity):
            raise ValueError("initial_queue must lie in {0, ..., F_j} for every user.")

        for name, value in (("rates_bps", rates), ("snr_thresholds", gammas), ("gains", gains),
                            ("harvest_j", harvest), ("arrivals", arrivals), ("buffer_capacity", capacity),
                            ("initial_queue", queue)):
            value.setflags(write=False)
            put(name, value)

        enabled = gains > 0
        safe = np.where(enabled, gains, 1.0)  # never divide by a zero gain
        power = self.noise_power_w * gammas[None, None, None, :] / safe[..., None]
        power = np.where(enabled[..., None], power, np.nan)
        energy = self.tau_s * power
        bits = self.tau_s * rates
        for name, value in (("link_enabled", enabled), ("required_power_w", power), ("energy_j", energy),
                            ("bits_per_assignment", bits)):
            value.setflags(write=False)
            put(name, value)

    # Dimensions -----------------------------------------------------------
    @property
    def T(self) -> int:
        return int(self.gains.shape[0])

    @property
    def N(self) -> int:
        return int(self.gains.shape[1])

    @property
    def J(self) -> int:
        return int(self.gains.shape[2])

    @property
    def M(self) -> int:
        return int(self.rates_bps.size)

    @property
    def drop_weight(self) -> int:
        """``Omega = 1 + T * sum_j F_j`` (Document A, Eq. (38))."""

        return 1 + self.T * int(self.buffer_capacity.sum())

    _FIELDS = ("tau_s", "rates_bps", "snr_thresholds", "gains", "noise_power_w", "harvest_j", "battery_capacity_j",
               "initial_battery_j", "packet_size_bits", "arrivals", "buffer_capacity", "initial_queue")

    def to_dict(self) -> dict:
        """Every input of the instance, JSON-friendly; :meth:`from_dict` rebuilds it exactly."""

        return {name: (value.tolist() if isinstance(value, np.ndarray) else value)
                for name, value in ((name, getattr(self, name)) for name in self._FIELDS)}

    @classmethod
    def from_dict(cls, values: dict) -> "Eq40Instance":
        return cls(**{name: values[name] for name in cls._FIELDS})

    def summary(self) -> dict:
        """Sizes and scalar parameters, JSON-friendly (for result records)."""

        return {
            "T": self.T, "N": self.N, "J": self.J, "M": self.M, "tau_s": self.tau_s,
            "noise_power_w": self.noise_power_w, "battery_capacity_j": self.battery_capacity_j,
            "initial_battery_j": self.initial_battery_j, "packet_size_bits": self.packet_size_bits,
            "rates_bps": self.rates_bps.tolist(), "snr_thresholds": self.snr_thresholds.tolist(),
            "buffer_capacity": self.buffer_capacity.tolist(), "initial_queue": self.initial_queue.tolist(),
            "total_arrivals": int(self.arrivals.sum()), "total_harvest_j": float(self.harvest_j.sum()),
            "disabled_links": int((~self.link_enabled).sum()), "drop_weight": self.drop_weight,
        }


@dataclass(frozen=True, eq=False)
class Eq40Solution:
    """Values of every variable of Table 3, as returned by a solver (floats, not rounded)."""

    x: np.ndarray  # (T, N, J, M)
    s: np.ndarray  # (T, J)
    Q: np.ndarray  # (T, J)
    d: np.ndarray  # (T, J)
    z: np.ndarray  # (T, J)
    b: np.ndarray  # (T,)
    omega: np.ndarray  # (T,)

    def __post_init__(self) -> None:
        for name in _KIND_KEYS:
            object.__setattr__(self, name, np.array(getattr(self, name), dtype=float))
        T = self.b.shape[0] if self.b.ndim == 1 else -1
        expected = {"x": 4, "s": 2, "Q": 2, "d": 2, "z": 2, "b": 1, "omega": 1}
        for name, ndim in expected.items():
            arr = getattr(self, name)
            if arr.ndim != ndim or arr.shape[0] != T:
                raise ValueError(f"{name} has shape {arr.shape}; expected {ndim} axes and {T} TTIs.")
        J = self.s.shape[1]
        if any(getattr(self, k).shape != (T, J) for k in ("Q", "d", "z")) or self.x.shape[2] != J:
            raise ValueError("Per-user arrays must share the shape (T, J).")

    def as_dict(self) -> dict:
        return {name: getattr(self, name).copy() for name in _KIND_KEYS}

    def rounded(self) -> "Eq40Solution":
        """Copy with the integer variables rounded (continuous ``b`` and ``omega`` untouched)."""

        values = self.as_dict()
        for name in _INTEGER_KINDS:
            values[name] = np.round(values[name])
        return Eq40Solution(**values)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class VariableIndex:
    """Column index of every variable; arrays are 0-based, labels are 1-based."""

    x: np.ndarray  # (T, N, J, M)
    s: np.ndarray  # (T, J)
    Q: np.ndarray  # (T, J)
    d: np.ndarray  # (T, J)
    z: np.ndarray  # (T, J)
    b: np.ndarray  # (T,)
    omega: np.ndarray  # (T,)


@dataclass(frozen=True)
class Row:
    label: str
    family: str
    coefficients: dict
    lower: float
    upper: float


@dataclass(frozen=True, eq=False)
class Eq40Model:
    """Matrix form ``row_lower <= matrix @ v <= row_upper`` of Eq. (40)."""

    instance: Eq40Instance
    objective: np.ndarray
    matrix: sparse.csr_matrix
    row_lower: np.ndarray
    row_upper: np.ndarray
    col_lower: np.ndarray
    col_upper: np.ndarray
    integrality: np.ndarray
    col_names: tuple
    row_names: tuple
    row_family: tuple
    index: VariableIndex
    energy_unit_j: float = 1.0  # joules per unit of the b and omega columns and of rows (40k)-(40l)

    @property
    def n_variables(self) -> int:
        return len(self.col_names)

    @property
    def n_constraints(self) -> int:
        return len(self.row_names)

    @property
    def n_nonzeros(self) -> int:
        return int(self.matrix.nnz)

    @property
    def n_binary(self) -> int:
        return int(self.index.x.size + self.index.z.size)

    @property
    def n_general_integer(self) -> int:
        return int(self.index.s.size + self.index.Q.size + self.index.d.size)

    @property
    def n_continuous(self) -> int:
        return int(self.index.b.size + self.index.omega.size)

    @property
    def n_fixed(self) -> int:
        """Columns fixed by their bounds (``x`` of disabled links)."""

        return int(np.sum(self.col_lower == self.col_upper))

    def family_counts(self) -> dict:
        counts = {family: 0 for family in ROW_FAMILIES}
        for family in self.row_family:
            counts[family] += 1
        return counts

    def rows_of_family(self, family: str) -> np.ndarray:
        return np.flatnonzero(np.asarray(self.row_family) == family)

    def row(self, label: str) -> Row:
        try:
            k = self.row_names.index(label)
        except ValueError as error:
            raise KeyError(label) from error
        start, stop = self.matrix.indptr[k], self.matrix.indptr[k + 1]
        coefficients = {int(c): float(v) for c, v in zip(self.matrix.indices[start:stop],
                                                           self.matrix.data[start:stop])}
        return Row(label, self.row_family[k], coefficients, float(self.row_lower[k]), float(self.row_upper[k]))

    # Points ---------------------------------------------------------------
    def vector(self, solution: Eq40Solution) -> np.ndarray:
        """Column vector of ``solution`` in the order of ``col_names``."""

        v = np.zeros(self.n_variables)
        for name in _KIND_KEYS:
            cols = getattr(self.index, name)
            values = getattr(solution, name)
            if values.shape != cols.shape:
                raise ValueError(f"{name} has shape {values.shape}; the model expects {cols.shape}.")
            v[cols] = values / self.energy_unit_j if name in ("b", "omega") else values
        return v

    def solution(self, vector) -> Eq40Solution:
        """Solution in physical units (``b`` and ``omega`` converted back to joules)."""

        v = np.asarray(vector, dtype=float)
        values = {name: v[getattr(self.index, name)] for name in _KIND_KEYS}
        values["b"] = values["b"] * self.energy_unit_j
        values["omega"] = values["omega"] * self.energy_unit_j
        return Eq40Solution(**values)

    @functools.cached_property
    def _row_scale(self) -> np.ndarray:
        coef = abs(self.matrix).max(axis=1).toarray().ravel()
        lo = np.where(np.isfinite(self.row_lower), np.abs(self.row_lower), 0.0)
        hi = np.where(np.isfinite(self.row_upper), np.abs(self.row_upper), 0.0)
        return 1.0 + np.maximum(coef, np.maximum(lo, hi))

    def check(self, vector, *, tol: float = DEFAULT_TOL, int_tol: float = DEFAULT_INT_TOL) -> list:
        """Every row, bound and integrality condition that ``vector`` violates (matrix form)."""

        v = np.asarray(vector, dtype=float)
        out: list[Violation] = []
        activity = self.matrix @ v
        below = self.row_lower - activity
        above = activity - self.row_upper
        limit = tol * self._row_scale
        for k in np.flatnonzero((below > limit) | (above > limit)):
            out.append(Violation(self.row_family[k], self.row_names[k], float(max(below[k], above[k]))))
        for name, family in DOMAIN_FAMILIES.items():
            cols = getattr(self.index, name)
            flat = cols.ravel()
            value, lb, ub = v[flat], self.col_lower[flat], self.col_upper[flat]
            finite_ub = np.isfinite(ub)
            disabled = (ub == 0.0) if name == "x" else np.zeros(flat.size, dtype=bool)
            excess = np.maximum(lb - value, np.where(finite_ub, value - np.where(finite_ub, ub, 0.0), -np.inf))
            bad_bound = excess > tol * (1.0 + np.maximum(np.abs(lb), np.where(finite_ub, np.abs(ub), 0.0)))
            off_int = np.abs(value - np.round(value))
            bad_int = self.integrality[flat] & (off_int > int_tol)
            bad = (bad_bound | bad_int | ~np.isfinite(value)) & ~disabled
            for k in np.flatnonzero(disabled & (np.abs(value) > tol)):
                idx = np.unravel_index(k, cols.shape)
                out.append(Violation("x.disabled", _label(name, idx, _KIND_KEYS[name]), float(abs(value[k]))))
            for k in np.flatnonzero(bad):
                idx = np.unravel_index(k, cols.shape)
                amount = excess[k] if bad_bound[k] else off_int[k]
                out.append(Violation(family, _label(name, idx, _KIND_KEYS[name]), float(amount)))
        return out


class _Assembler:
    def __init__(self) -> None:
        self.rows: list[int] = []
        self.cols: list[int] = []
        self.vals: list[float] = []
        self.lower: list[float] = []
        self.upper: list[float] = []
        self.names: list[str] = []
        self.families: list[str] = []

    def add(self, family: str, label: str, terms, lower: float, upper: float) -> None:
        k = len(self.names)
        for col, val in terms:
            if val != 0.0:
                self.rows.append(k)
                self.cols.append(int(col))
                self.vals.append(float(val))
        self.lower.append(float(lower))
        self.upper.append(float(upper))
        self.names.append(f"{family}[{label}]")
        self.families.append(family)


def build_eq40_model(instance: Eq40Instance, *, energy_unit_j="auto") -> Eq40Model:
    """Assemble Eq. (40a)-(40p) for ``instance`` (one labelled row per scalar constraint).

    ``energy_unit_j`` is the energy unit of rows (40k)-(40l) and of the ``b`` and
    ``omega`` columns, in joules; ``"auto"`` applies :func:`energy_unit_for`.
    """

    inst = instance
    if isinstance(energy_unit_j, str) and energy_unit_j == "auto":
        unit = energy_unit_for(inst)
    else:
        try:
            unit = float(energy_unit_j)
        except (TypeError, ValueError) as error:
            raise ValueError("energy_unit_j must be 'auto' or a positive number of joules.") from error
        if not (math.isfinite(unit) and unit > 0):
            raise ValueError("energy_unit_j must be 'auto' or a positive number of joules.")
    T, N, J, M = inst.T, inst.N, inst.J, inst.M
    n_x = T * N * J * M
    x = np.arange(n_x).reshape(T, N, J, M)
    s, Q, d, z = (n_x + k * T * J + np.arange(T * J).reshape(T, J) for k in range(4))
    b = n_x + 4 * T * J + np.arange(T)
    omega = n_x + 4 * T * J + T + np.arange(T)
    n_cols = n_x + 4 * T * J + 2 * T

    col_names = [f"x[i={i + 1},n={n + 1},j={j + 1},m={m + 1}]"
                 for i, n, j, m in itertools.product(range(T), range(N), range(J), range(M))]
    for name in ("s", "Q", "d", "z"):
        col_names += [f"{name}[i={i + 1},j={j + 1}]" for i, j in itertools.product(range(T), range(J))]
    col_names += [f"b[i={i + 1}]" for i in range(T)] + [f"omega[i={i + 1}]" for i in range(T)]

    # Domains (40m)-(40p); x of disabled links fixed at 0 (Document A, Section 2.5).
    lower = np.zeros(n_cols)
    upper = np.full(n_cols, np.inf)
    integer = np.zeros(n_cols, dtype=bool)
    upper[x] = np.broadcast_to(inst.link_enabled[..., None], x.shape).astype(float)
    upper[z] = 1.0
    upper[Q] = np.broadcast_to(inst.buffer_capacity, Q.shape)
    upper[b] = inst.battery_capacity_j / unit
    upper[omega] = inst.harvest_j / unit
    for cols in (x, s, Q, d, z):
        integer[cols] = True

    objective = np.zeros(n_cols)
    objective[d] = inst.drop_weight  # (40a)
    objective[Q] = 1.0

    A, F, Q0, H = inst.arrivals, inst.buffer_capacity, inst.initial_queue, inst.harvest_j
    ell, tau_r, energy, enabled = inst.packet_size_bits, inst.bits_per_assignment, inst.energy_j, inst.link_enabled
    inf = math.inf
    rows = _Assembler()

    def prev_queue(i: int, j: int):
        """Terms and constant of Q[i-1, j]: a variable, or the parameter Q0 when i = 1."""
        return ([(Q[i - 1, j], 1.0)], 0.0) if i > 0 else ([], float(Q0[j]))

    for i in range(T):
        for n in range(N):  # (40b)
            terms = [(x[i, n, j, m], 1.0) for j in range(J) if enabled[i, n, j] for m in range(M)]
            rows.add("40b", f"i={i + 1},n={n + 1}", terms, -inf, 1.0)
        for j in range(J):
            user_x = [(x[i, n, j, m], m) for n in range(N) if enabled[i, n, j] for m in range(M)]
            q_terms, q0 = prev_queue(i, j)
            neg_q = [(c, -v) for c, v in q_terms]
            a, f = float(A[i, j]), float(F[j])
            label = f"i={i + 1},j={j + 1}"
            # (40c) ell * s <= tau * sum_{n,m} r_m x
            rows.add("40c", label, [(s[i, j], ell)] + [(c, -tau_r[m]) for c, m in user_x], -inf, 0.0)
            # (40d) s <= Q[i-1] + A - d
            rows.add("40d", label, [(s[i, j], 1.0), (d[i, j], 1.0)] + neg_q, -inf, a + q0)
            # (40e) Q[i] = Q[i-1] + A - d - s
            terms = [(Q[i, j], 1.0)] + neg_q + [(d[i, j], 1.0), (s[i, j], 1.0)]
            rows.add("40e", label, terms, a + q0, a + q0)
            # (40f) 0 <= Q[i-1] + A - d <= F
            terms = q_terms + [(d[i, j], -1.0)]
            rows.add("40f.lower", label, terms, -(a + q0), inf)
            rows.add("40f.upper", label, terms, -inf, f - a - q0)
            # (40g) d >= Q[i-1] + A - F
            rows.add("40g", label, [(d[i, j], 1.0)] + neg_q, a - f + q0, inf)
            # (40h) d <= A z
            rows.add("40h", label, [(d[i, j], 1.0), (z[i, j], -a)], -inf, 0.0)
            # (40i) d <= Q[i-1] + A - F + F (1 - z)  <=>  d - Q[i-1] + F z <= A
            rows.add("40i", label, [(d[i, j], 1.0)] + neg_q + [(z[i, j], f)], -inf, a + q0)
            # (40j) sum_{n,m} x <= N s
            rows.add("40j", label, [(c, 1.0) for c, _ in user_x] + [(s[i, j], -float(N))], -inf, 0.0)
        b_terms, b_prev = ([(b[i - 1], 1.0)], 0.0) if i > 0 else ([], inst.initial_battery_j)
        label = f"i={i + 1}"
        # (40k) 0 <= b[i-1] + H - omega <= Bmax, in units of `unit` joules
        terms = b_terms + [(omega[i], -1.0)]
        rows.add("40k.lower", label, terms, -(H[i] + b_prev) / unit, inf)
        rows.add("40k.upper", label, terms, -inf, (inst.battery_capacity_j - H[i] - b_prev) / unit)
        # (40l) b[i] = b[i-1] + H - omega - E_i(x), in units of `unit` joules
        e_terms = [(x[i, n, j, m], energy[i, n, j, m] / unit)
                   for n in range(N) for j in range(J) if enabled[i, n, j] for m in range(M)]
        terms = [(b[i], 1.0)] + [(c, -v) for c, v in b_terms] + [(omega[i], 1.0)] + e_terms
        rows.add("40l", label, terms, (H[i] + b_prev) / unit, (H[i] + b_prev) / unit)

    matrix = sparse.csr_matrix((rows.vals, (rows.rows, rows.cols)), shape=(len(rows.names), n_cols))
    matrix.sort_indices()
    index = VariableIndex(x=x, s=s, Q=Q, d=d, z=z, b=b, omega=omega)
    return Eq40Model(
        instance=inst, objective=objective, matrix=matrix, row_lower=np.asarray(rows.lower),
        row_upper=np.asarray(rows.upper), col_lower=lower, col_upper=upper, integrality=integer,
        col_names=tuple(col_names), row_names=tuple(rows.names), row_family=tuple(rows.families), index=index,
        energy_unit_j=unit,
    )


# ---------------------------------------------------------------------------
# States from decisions and independent verification
# ---------------------------------------------------------------------------


def _energy_matrix(instance: Eq40Instance) -> np.ndarray:
    """Eq. (3) energies with disabled links set to 0 (their ``x`` must be 0 anyway)."""

    return np.where(instance.link_enabled[..., None], instance.energy_j, 0.0)


def derive_states(instance: Eq40Instance, x, s, omega=None) -> Eq40Solution:
    """Fill ``d``, ``z``, ``Q``, ``b`` and ``omega`` from the decisions ``x`` and ``s``.

    The drop is the exact tail drop of Eq. (28), ``d = max(0, Q[i-1] + A - F)``,
    with ``z = 1`` only when the excess is positive; ``Q`` follows (40e) and ``b``
    follows (40l). With ``omega=None`` the battery stores as much harvest as fits,
    ``omega_i = max(0, b[i-1] + H_i - Bmax)``; Document A also allows a larger
    ``omega_i`` up to ``H_i`` (Section 8.5). No feasibility check is made: the
    function builds candidate points, infeasible ones included (tests use them);
    check them with :func:`verify_solution` or :meth:`Eq40Model.check`.
    """

    inst = instance
    x = np.asarray(x, dtype=float)
    s = np.asarray(s, dtype=float)
    T, J = inst.T, inst.J
    if x.shape != (T, inst.N, J, inst.M) or s.shape != (T, J):
        raise ValueError(f"x must have shape {(T, inst.N, J, inst.M)} and s shape {(T, J)}.")
    d, z, Q = np.zeros((T, J)), np.zeros((T, J)), np.zeros((T, J))
    q_prev = inst.initial_queue.astype(float)
    for i in range(T):
        excess = q_prev + inst.arrivals[i] - inst.buffer_capacity
        d[i] = np.maximum(0.0, excess)
        z[i] = (excess > 0).astype(float)
        Q[i] = q_prev + inst.arrivals[i] - d[i] - s[i]
        q_prev = Q[i]
    used = np.einsum("tnjm,tnjm->t", _energy_matrix(inst), x)
    b, discarded = np.zeros(T), np.zeros(T)
    level = inst.initial_battery_j
    for i in range(T):
        if omega is None:
            discarded[i] = max(0.0, level + inst.harvest_j[i] - inst.battery_capacity_j)
        else:
            discarded[i] = float(omega[i])
        b[i] = level + inst.harvest_j[i] - discarded[i] - used[i]
        level = b[i]
    return Eq40Solution(x=x, s=s, Q=Q, d=d, z=z, b=b, omega=discarded)


@dataclass(frozen=True)
class VerificationReport:
    """Result of :func:`verify_solution`; ``ok`` means no violation of any kind."""

    violations: tuple
    observations: tuple
    totals: dict

    @property
    def ok(self) -> bool:
        return not self.violations

    def families(self) -> set:
        return {v.family for v in self.violations}


def verify_solution(instance: Eq40Instance, solution: Eq40Solution, *, tol: float = DEFAULT_TOL,
                    int_tol: float = DEFAULT_INT_TOL) -> VerificationReport:
    """Check ``solution`` against Eq. (40) written directly from the formulas.

    This path never uses the assembled matrix, so a disagreement with
    :meth:`Eq40Model.check` exposes an assembly error. Two questions are kept
    apart:

    * *Is the returned point feasible?* Rows and domains are evaluated on the
      raw values, as the solver sees them, with relative tolerance ``tol``
      (floor: one packet or bit, or the energy unit ``u`` for energy rows) and
      integrality tolerance ``int_tol``. Rounding the integers first would be
      wrong: solvers accept integers within their integrality tolerance, and the
      continuous battery absorbs that slack in (40l).
    * *Is the integer plan physically valid?* The replays use the rounded
      integers: exact tail drop, and a battery recomputed from the rounded
      ``x``. The battery may then differ from the solver's by the energy that
      the integrality tolerance can hide, at most ``int_tol`` times the energy
      of every enabled allocation up to that TTI. This is allowed, and its
      actual size is reported as ``integrality_energy_gap_j``.

    Families ``"40b"``..``"40l"`` are the rows, ``"40m.*"``, ``"40n.*"``,
    ``"40o.*"`` and ``"x.disabled"`` the domains. Two physical replays are added:
    ``"replay.tail_drop"`` (``d`` equals Eq. (28)) and ``"replay.energy"`` (the
    battery that stores all harvest that fits never goes negative). Observations
    are allowed behaviours worth reporting (harvest refused although the battery
    had room; subcarriers that could be released without breaking (40c)).
    """

    inst, sol = instance, solution
    T, N, J, M = inst.T, inst.N, inst.J, inst.M
    for name, shape in (("x", (T, N, J, M)), ("s", (T, J)), ("Q", (T, J)), ("d", (T, J)), ("z", (T, J)),
                        ("b", (T,)), ("omega", (T,))):
        if getattr(sol, name).shape != shape:
            raise ValueError(f"{name} has shape {getattr(sol, name).shape}; expected {shape}.")
    out: list[Violation] = []

    # Tolerances are relative with a floor of one natural unit: one packet or bit
    # for the buffer and radio rows, the energy unit u (not 1 J) for the energy rows.
    unit = energy_unit_for(inst)

    def flag(family, keys, lhs, rhs, *, equality=False, prefix=None, floor=1.0):
        lhs = np.asarray(lhs, dtype=float)
        rhs = np.broadcast_to(np.asarray(rhs, dtype=float), lhs.shape)
        gap = np.abs(lhs - rhs) if equality else lhs - rhs
        limit = tol * (floor + np.maximum(np.abs(lhs), np.abs(rhs)))
        for idx in np.argwhere(gap > limit):
            out.append(Violation(family, _label(prefix or family, idx, keys), float(gap[tuple(idx)])))

    # Domains (40m)-(40p) and disabled links, on the raw values.
    enabled = np.broadcast_to(inst.link_enabled[..., None], (T, N, J, M))
    for idx in np.argwhere(~enabled & (np.abs(sol.x) > tol)):
        out.append(Violation("x.disabled", _label("x", idx, _KIND_KEYS["x"]), float(abs(sol.x[tuple(idx)]))))
    limits = {"x": (0.0, 1.0), "z": (0.0, 1.0), "s": (0.0, np.inf), "d": (0.0, np.inf),
              "Q": (0.0, inst.buffer_capacity[None, :].astype(float)), "b": (0.0, inst.battery_capacity_j),
              "omega": (0.0, inst.harvest_j)}
    for name, (low, high) in limits.items():
        values = getattr(sol, name)
        high = np.broadcast_to(np.asarray(high, dtype=float), values.shape)
        excess = np.maximum(low - values, values - high)
        floor = unit if name in ("b", "omega") else 1.0
        bad = excess > tol * (floor + np.where(np.isfinite(high), np.abs(high), 0.0))
        if name in _INTEGER_KINDS:
            bad |= np.abs(values - np.round(values)) > int_tol
        bad |= ~np.isfinite(values)
        if name == "x":
            bad &= enabled
        for idx in np.argwhere(bad):
            amount = excess[tuple(idx)] if excess[tuple(idx)] > 0 else abs(values[tuple(idx)] - round(values[tuple(idx)]))
            out.append(Violation(DOMAIN_FAMILIES[name], _label(name, idx, _KIND_KEYS[name]), float(amount)))

    # Rows (40b)-(40l), from the formulas of Document A, on the raw values.
    energies = _energy_matrix(inst)
    x = np.where(enabled, sol.x, 0.0)
    s, Q, d, z = sol.s, sol.Q, sol.d, sol.z
    capacity = np.einsum("tnjm,m->tj", x, inst.bits_per_assignment)  # C_{i,j}(x), Eq. (20)
    used = np.einsum("tnjm,tnjm->t", energies, x)  # E_i(x), Eq. (21)
    q_prev = np.vstack([inst.initial_queue[None, :].astype(float), Q[:-1]])
    b_prev = np.concatenate([[inst.initial_battery_j], sol.b[:-1]])
    A, F, H = inst.arrivals.astype(float), inst.buffer_capacity[None, :].astype(float), inst.harvest_j
    admitted = q_prev + A - d  # Eq. (10)
    stored = b_prev + H - sol.omega  # Eq. (30)
    ij = ("i", "j")
    flag("40b", ("i", "n"), x.sum(axis=(2, 3)), 1.0)
    flag("40c", ij, inst.packet_size_bits * s, capacity)
    flag("40d", ij, s, admitted)
    flag("40e", ij, Q, admitted - s, equality=True)
    flag("40f.lower", ij, -admitted, 0.0)
    flag("40f.upper", ij, admitted, F)
    flag("40g", ij, q_prev + A - F, d)
    flag("40h", ij, d, A * z)
    flag("40i", ij, d, q_prev + A - F + F * (1.0 - z))
    flag("40j", ij, x.sum(axis=(1, 3)), N * s)
    flag("40k.lower", ("i",), -stored, 0.0, floor=unit)
    flag("40k.upper", ("i",), stored, inst.battery_capacity_j, floor=unit)
    flag("40l", ("i",), sol.b, stored - used, equality=True, floor=unit)

    # Physical replays of the integer plan (rounded integers).
    plan = solution.rounded()
    x_int = np.where(enabled, plan.x, 0.0)
    used_int = np.einsum("tnjm,tnjm->t", energies, x_int)
    q_prev_int = np.vstack([inst.initial_queue[None, :].astype(float), plan.Q[:-1]])
    flag("replay.tail_drop", ij, plan.d, np.maximum(0.0, q_prev_int + A - F), equality=True, prefix="d")
    allowance = int_tol * np.cumsum(energies.sum(axis=(1, 2, 3)))  # energy hidden by integrality slack
    level = inst.initial_battery_j
    for i in range(T):
        level = min(inst.battery_capacity_j, level + H[i]) - used_int[i]
        if level < -(tol * (unit + used_int[i]) + allowance[i]):
            out.append(Violation("replay.energy", f"battery[i={i + 1}]", float(-level)))

    notes = []
    overflow = np.maximum(0.0, b_prev + H - inst.battery_capacity_j)
    for i in np.flatnonzero(sol.omega - overflow > tol * (unit + H)):
        notes.append(f"TTI {i + 1}: {sol.omega[i] - overflow[i]:.6g} J of the harvest was not stored although the "
                     "battery had room (allowed by Document A, Section 8.5).")
    capacity_int = np.einsum("tnjm,m->tj", x_int, inst.bits_per_assignment)
    smallest = np.where(x_int > 0.5, inst.bits_per_assignment[None, None, None, :], np.inf).min(axis=(1, 3))
    releasable = (x_int.sum(axis=(1, 3)) > 0.5) & (capacity_int - smallest >= inst.packet_size_bits * plan.s - tol)
    if releasable.any():
        notes.append(f"{int(releasable.sum())} (TTI, user) pair(s) hold a subcarrier that could be released "
                     "without breaking (40c); Eq. (40) does not price energy, so this surplus is allowed.")

    deviation = max((float(np.max(np.abs(getattr(sol, k) - np.round(getattr(sol, k)))))
                     for k in _INTEGER_KINDS if getattr(sol, k).size), default=0.0)
    totals = {
        "drops": _close_int(plan.d.sum()),
        "backlog": _close_int(plan.Q.sum()),
        "served": _close_int(plan.s.sum()),
        "objective": float(inst.drop_weight * plan.d.sum() + plan.Q.sum()),
        "energy_used_j": float(used_int.sum()),  # energy of the integer plan
        "harvest_not_stored_j": float(sol.omega.sum()),
        "final_battery_j": float(sol.b[-1]),
        "energy_balance_residual_j": float(inst.initial_battery_j + H.sum() - used.sum() - sol.omega.sum()
                                           - sol.b[-1]),  # Eq. (35), raw values
        "integrality_energy_gap_j": float(used_int.sum() - used.sum()),
        "max_integrality_deviation": deviation,
        "packet_balance_residual": _close_int(inst.initial_queue.sum() + inst.arrivals.sum() - plan.d.sum()
                                              - plan.s.sum() - plan.Q[-1].sum()),  # Eq. (12)
        "subcarrier_assignments": _close_int(x_int.sum()),
    }
    return VerificationReport(violations=tuple(out), observations=tuple(notes), totals=totals)


# ---------------------------------------------------------------------------
# Solving
# ---------------------------------------------------------------------------


def peak_rss_mb() -> float | None:
    """Peak resident memory of this process in MiB (``None`` where unavailable)."""

    try:
        import resource
    except ImportError:  # pragma: no cover - not POSIX
        return None
    import sys

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(peak) / (1024.0 ** 2 if sys.platform == "darwin" else 1024.0)


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    return value


@dataclass
class SolveRecord:
    """Everything needed to report one solve: status, objective, bound, gap, time, sizes, settings."""

    solver: str
    solver_version: str
    status: str
    raw_status: str
    objective: float | None
    best_bound: float | None
    mip_gap: float | None
    wall_time_s: float
    n_variables: int
    n_constraints: int
    n_binary: int
    n_general_integer: int
    n_continuous: int
    n_nonzeros: int
    n_fixed: int
    settings: dict
    solution: Eq40Solution | None = None
    peak_rss_mb: float | None = None
    licence: dict | None = None
    extra: dict = field(default_factory=dict)

    _FIELDS = ("solver", "solver_version", "status", "raw_status", "objective", "best_bound", "mip_gap",
               "wall_time_s", "n_variables", "n_constraints", "n_binary", "n_general_integer", "n_continuous",
               "n_nonzeros", "n_fixed", "settings", "peak_rss_mb", "licence", "extra")

    def to_dict(self, *, include_solution: bool = False) -> dict:
        out = {name: _jsonable(getattr(self, name)) for name in self._FIELDS}
        if include_solution and self.solution is not None:
            out["solution"] = _jsonable(self.solution.as_dict())
        return out


def _sizes(model: Eq40Model) -> dict:
    return dict(n_variables=model.n_variables, n_constraints=model.n_constraints, n_binary=model.n_binary,
                n_general_integer=model.n_general_integer, n_continuous=model.n_continuous,
                n_nonzeros=model.n_nonzeros, n_fixed=model.n_fixed)


def _finite(value):
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _run_highs(c, matrix, lower, upper, model, *, time_limit_s, mip_rel_gap, presolve, verbose):
    from scipy.optimize import Bounds, LinearConstraint, milp

    options = {"disp": bool(verbose), "presolve": bool(presolve)}
    if time_limit_s is not None:
        options["time_limit"] = float(time_limit_s)
    if mip_rel_gap is not None:
        options["mip_rel_gap"] = float(mip_rel_gap)
    start = time.perf_counter()
    result = milp(c, integrality=model.integrality.astype(np.uint8),
                  bounds=Bounds(model.col_lower, model.col_upper),
                  constraints=LinearConstraint(matrix, lower, upper), options=options)
    return result, time.perf_counter() - start


def _highs_record(model: Eq40Model, result, wall: float, settings: dict) -> SolveRecord:
    import scipy

    has_x = result.x is not None
    status = {0: "optimal", 2: "infeasible", 3: "unbounded"}.get(result.status)
    if status is None:
        status = ("limit_feasible" if has_x else "limit_no_solution") if result.status == 1 else "error"
    return SolveRecord(
        solver="highs", solver_version=f"HiGHS (SciPy {scipy.__version__})", status=status,
        raw_status=f"{result.status}: {result.message}", objective=float(result.fun) if has_x else None,
        best_bound=_finite(getattr(result, "mip_dual_bound", None)), mip_gap=_finite(getattr(result, "mip_gap", None)),
        wall_time_s=wall, settings=settings, solution=model.solution(result.x) if has_x else None,
        peak_rss_mb=peak_rss_mb(), **_sizes(model),
    )


def solve_highs(model: Eq40Model, *, time_limit_s: float | None = None, mip_rel_gap: float | None = None,
                presolve: bool = True, verbose: bool = False,
                drop_weight_override: float | None = None) -> SolveRecord:
    """Solve Eq. (40) with HiGHS through ``scipy.optimize.milp`` (independent validation solver).

    ``drop_weight_override`` replaces ``Omega`` in (40a); it exists only for
    sensitivity tests that show why ``Omega`` matters, and the record says so.
    """

    c = model.objective.copy()
    weight = float(model.instance.drop_weight)
    note = "Eq. (40a): Omega * sum d + sum Q with Omega = 1 + T * sum_j F_j"
    if drop_weight_override is not None:
        weight = float(drop_weight_override)
        c[model.index.d] = weight
        note = "drop weight override for sensitivity tests only; this is NOT Eq. (40a)"
    settings = {"objective": "weighted", "drop_weight": weight, "note": note, "time_limit_s": time_limit_s,
                "mip_rel_gap": mip_rel_gap, "presolve": presolve, "energy_unit_j": model.energy_unit_j}
    result, wall = _run_highs(c, model.matrix, model.row_lower, model.row_upper, model, time_limit_s=time_limit_s,
                              mip_rel_gap=mip_rel_gap, presolve=presolve, verbose=verbose)
    return _highs_record(model, result, wall, settings)


def solve_highs_lexicographic(model: Eq40Model, *, time_limit_s: float | None = None,
                              mip_rel_gap: float | None = None, presolve: bool = True,
                              verbose: bool = False) -> SolveRecord:
    """Two successive HiGHS solves: minimise ``D``, then ``Phi`` subject to ``D <= D*``.

    Document A (Section 9.2) notes this alternative to the weight ``Omega``; it is
    used here only to cross-check that (40a) with ``Omega`` returns the
    lexicographic optimum. The record's objective is ``Omega * D* + Phi*``; its
    bound and gap refer to the second stage.
    """

    idx = model.index
    settings = {"objective": "lexicographic two-stage (D, then Phi)", "time_limit_s_per_stage": time_limit_s,
                "mip_rel_gap": mip_rel_gap, "presolve": presolve, "energy_unit_j": model.energy_unit_j}
    options = dict(time_limit_s=time_limit_s, mip_rel_gap=mip_rel_gap, presolve=presolve, verbose=verbose)
    c1 = np.zeros(model.n_variables)
    c1[idx.d] = 1.0
    first, wall1 = _run_highs(c1, model.matrix, model.row_lower, model.row_upper, model, **options)
    if first.x is None or first.status != 0:
        record = _highs_record(model, first, wall1, {**settings, "stopped_at_stage": 1})
        record.objective = None
        return record
    d_star = round(float(first.fun))
    row = sparse.csr_matrix((np.ones(idx.d.size), (np.zeros(idx.d.size, dtype=np.int64), idx.d.ravel())),
                            shape=(1, model.n_variables))
    matrix = sparse.vstack([model.matrix, row], format="csr")
    c2 = np.zeros(model.n_variables)
    c2[idx.Q] = 1.0
    second, wall2 = _run_highs(c2, matrix, np.append(model.row_lower, -np.inf),
                               np.append(model.row_upper, d_star + 0.5), model, **options)
    record = _highs_record(model, second, wall1 + wall2, settings)
    if second.x is not None:
        record.objective = float(model.instance.drop_weight * d_star + second.fun)
    record.extra["stage_objectives"] = {"drops": d_star, "backlog": None if second.x is None else float(second.fun)}
    return record


# ---------------------------------------------------------------------------
# CPLEX (main solver)
# ---------------------------------------------------------------------------

CPLEX_INFINITY = 1e20  # cplex.infinity
_CPLEX_STATUS = {
    101: "optimal", 102: "optimal_tolerance", 103: "infeasible", 107: "limit_feasible", 108: "limit_no_solution",
    111: "memory_limit_feasible", 112: "memory_limit_no_solution", 118: "unbounded", 119: "infeasible_or_unbounded",
    131: "limit_feasible", 132: "limit_no_solution",  # deterministic time limit (dettimelimit), with / without incumbent
}


def cplex_payload(model: Eq40Model) -> dict:
    """Plain lists for the CPLEX Python API, built without importing CPLEX.

    Variable types: ``B`` for ``x`` and ``z``, ``I`` for ``s``, ``Q`` and ``d``,
    ``C`` for ``b`` and ``omega``. Every row is one-sided or an equality (the
    model splits (40f) and (40k)), so senses are ``L``, ``G`` or ``E``.
    """

    types = ["C"] * model.n_variables
    for kind, code in (("x", "B"), ("z", "B"), ("s", "I"), ("Q", "I"), ("d", "I")):
        for col in getattr(model.index, kind).ravel():
            types[int(col)] = code
    upper = [CPLEX_INFINITY if not np.isfinite(v) else float(v) for v in model.col_upper]
    rows, senses, rhs = [], [], []
    m = model.matrix
    for k in range(model.n_constraints):
        start, stop = m.indptr[k], m.indptr[k + 1]
        rows.append((m.indices[start:stop].tolist(), m.data[start:stop].tolist()))
        lower, upper_k = model.row_lower[k], model.row_upper[k]
        if lower == upper_k:
            senses.append("E")
            rhs.append(float(lower))
        elif np.isneginf(lower) and np.isfinite(upper_k):
            senses.append("L")
            rhs.append(float(upper_k))
        elif np.isposinf(upper_k) and np.isfinite(lower):
            senses.append("G")
            rhs.append(float(lower))
        else:
            raise ValueError(f"Row {model.row_names[k]} is two-sided ({lower} <= . <= {upper_k}); "
                             "Eq. (40) rows must be one-sided or equalities.")
    return {"obj": model.objective.tolist(), "lb": [float(v) for v in model.col_lower], "ub": upper,
            "types": types, "names": list(model.col_names), "rows": rows, "senses": senses, "rhs": rhs,
            "row_names": list(model.row_names)}


def solve_cplex(model: Eq40Model, *, time_limit_s: float | None = None, mip_rel_gap: float | None = None,
                mip_abs_gap: float | None = None, threads: int | None = None, deterministic: bool = True,
                seed: int | None = None, workmem_mb: float | None = None, node_file: int | None = None,
                work_dir: str | None = None, log_path: str | None = None,
                lp_path: str | None = None, det_time_limit_ticks: float | None = None) -> SolveRecord:
    """Solve Eq. (40) with CPLEX through its Python API (``import cplex``).

    Parameters map to CPLEX parameters: ``timelimit``, ``dettimelimit``
    (deterministic limit in ticks: with ``parallel = 1`` an interrupted solve
    stops at the same point on the same machine), ``mip.tolerances.mipgap``
    and ``absmipgap``, ``threads``, ``parallel`` (1 = deterministic),
    ``randomseed``, ``workmem`` (MB) and ``mip.strategy.file`` (node file; 3 =
    compressed on disk, useful when RAM is short), ``workdir``. Values left at
    ``None`` keep the CPLEX defaults; the record stores the requested and the
    effective values. ``log_path`` keeps the CPLEX log; ``lp_path`` writes the
    model in LP format before solving. A model above the Community Edition
    limits that solves proves the full runtime; error 1016 is recorded as
    ``status = "community_edition_limit"``.
    """

    try:
        import cplex
        from cplex.exceptions import CplexError
    except ImportError as error:  # pragma: no cover - exercised in WSL2 only
        raise ImportError("The cplex module is not installed. See scripts/check_cplex_runtime.py.") from error

    from .cplex_runtime import COMMUNITY_EDITION_LIMIT, classify_cplex_error

    payload = cplex_payload(model)
    requested = {"time_limit_s": time_limit_s, "det_time_limit_ticks": det_time_limit_ticks,
                 "mip_rel_gap": mip_rel_gap, "mip_abs_gap": mip_abs_gap, "threads": threads,
                 "deterministic": deterministic, "seed": seed, "workmem_mb": workmem_mb, "node_file": node_file,
                 "work_dir": work_dir}
    settings = {"objective": "weighted", "drop_weight": float(model.instance.drop_weight),
                "note": "Eq. (40a): Omega * sum d + sum Q with Omega = 1 + T * sum_j F_j",
                "energy_unit_j": model.energy_unit_j, **requested}
    above_limit = model.n_variables > COMMUNITY_EDITION_LIMIT or model.n_constraints > COMMUNITY_EDITION_LIMIT
    problem = cplex.Cplex()
    handle = open(log_path, "w", encoding="utf-8") if log_path else None  # noqa: SIM115
    extra: dict = {}
    wall = 0.0
    try:
        for setter in (problem.set_log_stream, problem.set_results_stream, problem.set_warning_stream,
                       problem.set_error_stream):
            setter(handle)
        problem.objective.set_sense(problem.objective.sense.minimize)
        problem.variables.add(obj=payload["obj"], lb=payload["lb"], ub=payload["ub"], types=payload["types"],
                              names=payload["names"])
        problem.linear_constraints.add(
            lin_expr=[cplex.SparsePair(ind=ind, val=val) for ind, val in payload["rows"]],
            senses=payload["senses"], rhs=payload["rhs"], names=payload["row_names"])
        params = problem.parameters
        if time_limit_s is not None:
            params.timelimit.set(float(time_limit_s))
        if det_time_limit_ticks is not None:
            params.dettimelimit.set(float(det_time_limit_ticks))
        if mip_rel_gap is not None:
            params.mip.tolerances.mipgap.set(float(mip_rel_gap))
        if mip_abs_gap is not None:
            params.mip.tolerances.absmipgap.set(float(mip_abs_gap))
        if threads is not None:
            params.threads.set(int(threads))
        if deterministic:
            params.parallel.set(1)
        if seed is not None:
            params.randomseed.set(int(seed))
        if workmem_mb is not None:
            params.workmem.set(float(workmem_mb))
        if node_file is not None:
            params.mip.strategy.file.set(int(node_file))
        if work_dir is not None:
            params.workdir.set(str(work_dir))
        settings["effective"] = {
            "timelimit": params.timelimit.get(), "dettimelimit": params.dettimelimit.get(),
            "mipgap": params.mip.tolerances.mipgap.get(),
            "absmipgap": params.mip.tolerances.absmipgap.get(), "threads": params.threads.get(),
            "parallel": params.parallel.get(), "randomseed": params.randomseed.get(),
            "workmem": params.workmem.get(), "node_file": params.mip.strategy.file.get(),
        }
        extra["cplex_reported_sizes"] = {
            "n_variables": problem.variables.get_num(), "n_constraints": problem.linear_constraints.get_num(),
            "n_binary": problem.variables.get_num_binary(), "n_integer": problem.variables.get_num_integer(),
            "n_nonzeros": problem.linear_constraints.get_num_nonzeros(),
            "problem_type": problem.problem_type[problem.get_problem_type()],
        }
        if lp_path:
            problem.write(str(lp_path))
        version = problem.get_version()
        start_cpu, start_det, start = problem.get_time(), problem.get_dettime(), time.perf_counter()
        problem.solve()
        wall = time.perf_counter() - start
        extra["cplex_time_s"] = problem.get_time() - start_cpu
        extra["deterministic_ticks"] = problem.get_dettime() - start_det
        code = int(problem.solution.get_status())
        has_solution = bool(problem.solution.is_primal_feasible())
        status = _CPLEX_STATUS.get(code, "stopped_feasible" if has_solution else "stopped_no_solution")
        values = problem.solution.get_values() if has_solution else None
        objective = float(problem.solution.get_objective_value()) if has_solution else None
        try:
            bound = float(problem.solution.MIP.get_best_objective())
        except CplexError:
            bound = None
        try:
            gap = float(problem.solution.MIP.get_mip_relative_gap()) if has_solution else None
        except CplexError:
            gap = None
        try:
            extra["nodes"] = int(problem.solution.progress.get_num_nodes_processed())
        except CplexError:
            pass
        licence = {"edition": "full" if above_limit else "not determined (model within Community Edition limits)",
                   "basis": "solved a model above 1,000 variables or constraints" if above_limit else ""}
        record = SolveRecord(
            solver="cplex", solver_version=version, status=status,
            raw_status=f"{code}: {problem.solution.get_status_string()}", objective=objective,
            best_bound=_finite(bound), mip_gap=_finite(gap), wall_time_s=wall, settings=settings,
            solution=model.solution(np.asarray(values)) if values is not None else None,
            peak_rss_mb=peak_rss_mb(), licence=licence, extra=extra, **_sizes(model),
        )
    except CplexError as error:
        kind = classify_cplex_error(error)
        record = SolveRecord(
            solver="cplex", solver_version=getattr(cplex, "__version__", "unknown"),
            status="community_edition_limit" if kind == "community_edition_limit" else "error",
            raw_status=str(error), objective=None, best_bound=None, mip_gap=None, wall_time_s=wall,
            settings=settings, peak_rss_mb=peak_rss_mb(),
            licence={"edition": "community" if kind == "community_edition_limit" else "unknown", "error": kind},
            extra=extra, **_sizes(model),
        )
    finally:
        problem.end()
        if handle is not None:
            handle.close()
    if log_path:
        header = [line.strip() for line in open(log_path, encoding="utf-8", errors="replace")
                  if "Version identifier" in line]
        record.extra["log_version_identifier"] = header[0] if header else None
    return record


# ---------------------------------------------------------------------------
# Exhaustive enumeration (independent oracle for tiny instances)
# ---------------------------------------------------------------------------


def brute_force_optimum(instance: Eq40Instance, *, max_assignments: int = 1_000_000,
                        tol: float = 1e-9) -> tuple:
    """Optimal value and one optimal solution of Eq. (40) by exhaustive enumeration.

    Every subcarrier assignment ``x`` of every TTI is enumerated, and for every
    user every ``(d, z, s)`` that satisfies (40c)-(40j) and (40n) written
    directly from Document A, without using the matrix of
    :func:`build_eq40_model`. The only reduction is on ``omega``: the battery
    stores all harvest that fits, ``omega_i = max(0, b[i-1] + H_i - Bmax)``.
    This is without loss of optimality: ``omega`` and ``b`` are not in (40a),
    and a larger ``b[i]`` never removes a feasible decision later, because the
    next TTI can discard the extra harvest that would not fit (``omega <= H``).
    Raises ``ValueError`` when the number of assignments over the horizon
    exceeds ``max_assignments``.
    """

    inst = instance
    T, N, J, M = inst.T, inst.N, inst.J, inst.M
    options = [[[None] + [(j, m) for j in range(J) if inst.link_enabled[i, n, j] for m in range(M)]
                for n in range(N)] for i in range(T)]
    total = 1
    for per_tti in options:
        for choices in per_tti:
            total *= len(choices)
    if total > max_assignments:
        raise ValueError(f"Instance too large for exhaustive enumeration: {total} subcarrier assignments over "
                         f"the horizon (limit {max_assignments}).")
    bits, energy, ell = inst.bits_per_assignment, _energy_matrix(inst), inst.packet_size_bits
    unit = energy_unit_for(inst)
    A, F, H, bmax, omega_weight = inst.arrivals, inst.buffer_capacity, inst.harvest_j, inst.battery_capacity_j, \
        inst.drop_weight

    assignments = []
    for i in range(T):
        entries = []
        for combo in itertools.product(*options[i]):
            cap, count, used = [0.0] * J, [0] * J, 0.0
            for n, choice in enumerate(combo):
                if choice is not None:
                    j, m = choice
                    cap[j] += bits[m]
                    count[j] += 1
                    used += energy[i, n, j, m]
            entries.append((combo, tuple(cap), tuple(count), used))
        assignments.append(entries)

    @functools.lru_cache(maxsize=None)
    def user_options(i: int, j: int, q: int, cap: float, count: int) -> tuple:
        found: dict = {}
        a, f = int(A[i, j]), int(F[j])
        for d in range(a + 1):  # (40h) with z <= 1 gives d <= A
            for z in (0, 1):
                admitted = q + a - d
                if not 0 <= admitted <= f:  # (40f)
                    continue
                if d < q + a - f or d > a * z or d > q + a - f + f * (1 - z):  # (40g), (40h), (40i)
                    continue
                for s in range(admitted + 1):  # (40d)
                    if ell * s > cap + tol * (1.0 + cap) or count > N * s:  # (40c), (40j)
                        continue
                    q_next = admitted - s  # (40e)
                    if 0 <= q_next <= f:  # (40n)
                        found.setdefault((d, s, q_next), z)
        return tuple((d, z, s, q_next) for (d, s, q_next), z in found.items())

    @functools.lru_cache(maxsize=None)
    def best(i: int, queue: tuple, level: float):
        if i == T:
            return 0.0, ()
        discarded = max(0.0, level + H[i] - bmax)
        stored = level + H[i] - discarded  # (40k)
        best_value, best_plan = math.inf, None
        for combo, cap, count, used in assignments[i]:
            if used > stored + tol * (unit + stored):  # b_i >= 0 in (40l)-(40m)
                continue
            b_next = stored - used if stored - used > 0.0 else 0.0
            per_user = [user_options(i, j, queue[j], cap[j], count[j]) for j in range(J)]
            if not all(per_user):
                continue
            for choice in itertools.product(*per_user):
                now = omega_weight * sum(c[0] for c in choice) + sum(c[3] for c in choice)
                if now >= best_value:
                    continue
                future, plan = best(i + 1, tuple(c[3] for c in choice), b_next)
                if now + future < best_value - 1e-12:
                    best_value = now + future
                    best_plan = ((combo, choice, discarded, b_next),) + plan
        return best_value, best_plan

    value, plan = best(0, tuple(int(q) for q in inst.initial_queue), float(inst.initial_battery_j))
    x = np.zeros((T, N, J, M))
    s, Q, d, z = (np.zeros((T, J)) for _ in range(4))
    b, discarded = np.zeros(T), np.zeros(T)
    for i, (combo, choice, omega_i, level) in enumerate(plan):
        for n, entry in enumerate(combo):
            if entry is not None:
                x[i, n, entry[0], entry[1]] = 1.0
        for j, (dd, zz, ss, qq) in enumerate(choice):
            d[i, j], z[i, j], s[i, j], Q[i, j] = dd, zz, ss, qq
        discarded[i], b[i] = omega_i, level
    return float(value), Eq40Solution(x=x, s=s, Q=Q, d=d, z=z, b=b, omega=discarded)


# ---------------------------------------------------------------------------
# Time convention against the existing simulator, and trajectories
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BufferReplay:
    consistent: bool
    mismatches: tuple
    outcomes: tuple


def replay_with_buffer_simulator(instance: Eq40Instance, solution: Eq40Solution) -> BufferReplay:
    """Replay the packet decisions in :class:`fl_downlink.buffers.BufferSimulator`.

    Index mapping (decision 3 of the supervisor's decision document). The
    simulator state at epoch ``t`` is the queue *after admission* and the
    arrivals of epoch ``t + 1`` are admitted at the end of epoch ``t``; Eq. (40)
    stores the queue *after transmission* and admits ``A[i]`` at the start of
    TTI ``i``. Starting the simulator at epoch 0 from ``Q0`` and applying one
    leading zero-service step that admits ``A[1]``, epoch ``t = i`` is TTI ``i``:

    * ``queue_before[i] = Q[i-1] + A[i] - d[i]`` (admitted queue, Eq. (10));
    * ``served[i] = s[i]`` and ``queue_before[i] - served[i] = Q[i]``;
    * ``dropped`` of epoch ``i - 1`` equals ``d[i]``.

    The simulator rejects service above the queued packets. Radio capacity and
    energy are outside the simulator and are checked by :func:`verify_solution`.
    """

    from .buffers import BufferConfig, BufferSimulator, InfeasibleDecision

    inst = instance
    rounded = solution.rounded()
    s, d, Q = (getattr(rounded, k).astype(np.int64) for k in ("s", "d", "Q"))
    T, J = inst.T, inst.J
    never_binding = int(inst.buffer_capacity.sum() + inst.arrivals.sum() + inst.initial_queue.sum() + 1)
    config = BufferConfig(n_users=J, buffer_capacity=tuple(int(f) for f in inst.buffer_capacity),
                          service_capacity=never_binding)
    sim = BufferSimulator(config, initial_queue=inst.initial_queue, start_tti=0)
    outcomes, mismatches = [], []
    leading = sim.step(np.zeros(J, dtype=np.int64), inst.arrivals[0])
    outcomes.append(leading)
    if not np.array_equal(leading.dropped, d[0]):
        mismatches.append(f"TTI 1: dropped {leading.dropped.tolist()} by the simulator, d = {d[0].tolist()} in Eq. (40).")
    q_prev = inst.initial_queue.astype(np.int64)
    for i in range(T):
        upcoming = inst.arrivals[i + 1] if i + 1 < T else np.zeros(J, dtype=np.int64)
        admitted = q_prev + inst.arrivals[i] - d[i]
        try:
            out = sim.step(s[i], upcoming)
        except InfeasibleDecision as error:
            mismatches.append(f"TTI {i + 1}: the simulator rejected s = {s[i].tolist()}: {error}")
            break
        outcomes.append(out)
        if not np.array_equal(out.queue_before, admitted):
            mismatches.append(f"TTI {i + 1}: admitted queue {out.queue_before.tolist()} by the simulator, "
                              f"Q[i-1] + A - d = {admitted.tolist()} in Eq. (40).")
        if not np.array_equal(out.queue_before - out.served, Q[i]):
            mismatches.append(f"TTI {i + 1}: queue after transmission {(out.queue_before - out.served).tolist()} "
                              f"by the simulator, Q = {Q[i].tolist()} in Eq. (40).")
        if i + 1 < T and not np.array_equal(out.dropped, d[i + 1]):
            mismatches.append(f"TTI {i + 2}: dropped {out.dropped.tolist()} by the simulator, "
                              f"d = {d[i + 1].tolist()} in Eq. (40).")
        q_prev = Q[i]
    return BufferReplay(consistent=not mismatches, mismatches=tuple(mismatches), outcomes=tuple(outcomes))


def trajectory(instance: Eq40Instance, solution: Eq40Solution) -> dict:
    """Per-(TTI, user), per-TTI and per-allocation records of a solution (JSON-friendly)."""

    inst = instance
    sol = solution.rounded()
    enabled = np.broadcast_to(inst.link_enabled[..., None], sol.x.shape)
    x = np.where(enabled, sol.x, 0.0)
    capacity = np.einsum("tnjm,m->tj", x, inst.bits_per_assignment)
    energy_user = np.einsum("tnjm,tnjm->tj", _energy_matrix(inst), x)
    subcarriers = x.sum(axis=(1, 3))
    q_prev = np.vstack([inst.initial_queue[None, :], sol.Q[:-1]])
    b_prev = np.concatenate([[inst.initial_battery_j], sol.b[:-1]])
    H = inst.harvest_j
    users = [
        dict(tti=i + 1, user=j + 1, queue_start=int(q_prev[i, j]), arrivals=int(inst.arrivals[i, j]),
             dropped=int(sol.d[i, j]), admitted_queue=int(q_prev[i, j] + inst.arrivals[i, j] - sol.d[i, j]),
             served=int(sol.s[i, j]), queue_end=int(sol.Q[i, j]), capacity_bits=float(capacity[i, j]),
             subcarriers=int(subcarriers[i, j]), energy_j=float(energy_user[i, j]))
        for i in range(inst.T) for j in range(inst.J)
    ]
    battery = [
        dict(tti=i + 1, battery_start_j=float(b_prev[i]), harvest_j=float(H[i]), not_stored_j=float(sol.omega[i]),
             stored_level_j=float(b_prev[i] + H[i] - sol.omega[i]), energy_used_j=float(energy_user[i].sum()),
             battery_end_j=float(sol.b[i]))
        for i in range(inst.T)
    ]
    allocations = [
        dict(tti=int(i) + 1, subcarrier=int(n) + 1, user=int(j) + 1, mcs=int(m) + 1,
             required_power_w=float(inst.required_power_w[i, n, j, m]), energy_j=float(inst.energy_j[i, n, j, m]))
        for i, n, j, m in np.argwhere(x > 0.5)
    ]
    return {"users": users, "battery": battery, "allocations": allocations}

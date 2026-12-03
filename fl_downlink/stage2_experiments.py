"""Solver protocol, metrics and experiment records of the offline Eq. (40) study (notebook 20).

* :class:`SolverProtocol` holds the solver settings proposed for the study
  (CPLEX 22.2.0.0 academic runtime: one thread, deterministic mode, recorded
  seed, relative and absolute gaps of zero, 60 s for tests and 300 s for the
  larger offline instances). They are experimental proposals, not
  requirements of the literature.
* :func:`solve` runs one solve, by default in a fresh process so that the
  recorded peak memory belongs to that solve alone.
* :func:`run_metrics` turns a solve into one flat record: drops, backlog,
  throughput, energy used, energy not stored, battery states, constraint
  activation, runtime, status, bound and gap, and the independent verification
  of :func:`fl_downlink.ofdma_milp.verify_solution`.
* :func:`run_case` and :func:`run_grid` build instances with
  :mod:`fl_downlink.stage2_scenario`, solve them and write ``runs.csv``, one
  trajectory file per run and a manifest.

Eq. (40) prices drops and backlog only. Throughput, energy used and energy not
stored are reported as they come out of the returned solution; another optimal
solution may report different values (Document A, Section 8.5). The battery
trajectory and the energy not stored are therefore also given in a canonical
form, replaying the chosen transmissions with a battery that stores all the
harvest that fits (the minimum energy not stored for that plan). No objective or
tie-breaking rule is added to the formulation.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import multiprocessing
import platform
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from fl_downlink import ofdma_milp as om
from fl_downlink import stage2_scenario as sc

__all__ = [
    "REQUIRED_ROW_FIELDS",
    "SolverProtocol",
    "available_solver",
    "binding_resource",
    "block_protocol",
    "canonical_energy",
    "cplex_available",
    "design_specs",
    "protocol_from_config",
    "run_case",
    "run_grid",
    "run_metrics",
    "solve",
    "write_manifest",
]

SOLVERS = ("cplex", "highs")
LEVELS = ("test", "offline")

REQUIRED_ROW_FIELDS = (
    "run_id", "label", "part", "partition", "config_version", "config_digest", "instance_digest",
    "seed", "station", "start_tti", "T", "harvest_profile", "harvest_scale", "channel_model", "noise",
    "battery_factor", "buffer_delay_ttis", "packet_factor", "initial_queue", "initial_battery", "fading_block_ttis",
    "solver", "solver_version", "status", "raw_status", "objective", "best_bound", "mip_gap", "wall_time_s",
    "peak_rss_mb", "time_limit_s", "mip_rel_gap_setting", "mip_abs_gap_setting", "threads", "solver_seed",
    "n_variables", "n_constraints", "n_binary", "n_general_integer", "n_continuous", "n_nonzeros",
    "offered_packets", "drops", "backlog", "served_packets", "served_bits", "throughput_bits_per_tti",
    "final_queue_total", "drop_rate", "energy_harvested_j", "energy_used_j", "energy_not_stored_solver_j",
    "energy_not_stored_min_j", "battery_capacity_j", "battery_initial_j", "battery_final_j", "battery_min_j",
    "battery_max_j", "ttis_battery_below_1pct", "ttis_battery_saturated", "ttis_energy_limited", "ttis_rb_limited",
    "overflow_events",
    "buffer_full_events", "verification_ok", "n_violations", "packet_balance_residual", "energy_balance_residual_j",
    "integrality_energy_gap_j", "harvest_refused_ttis", "releasable_subcarrier_pairs",
    "packet_energy_feasible_fraction", "users_never_servable",
)


# ---------------------------------------------------------------------------
# Solver protocol
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SolverProtocol:
    """Settings of one solve. HiGHS (through SciPy) accepts only the time limit and the relative gap."""

    solver: str
    time_limit_s: float
    mip_rel_gap: float = 0.0
    mip_abs_gap: float = 0.0
    threads: int = 1
    deterministic: bool = True
    seed: int | None = None
    label: str = ""

    def __post_init__(self) -> None:
        if self.solver not in SOLVERS:
            raise ValueError(f"solver must be one of {SOLVERS}.")
        if not self.time_limit_s > 0:
            raise ValueError("time_limit_s must be positive.")

    def solver_options(self) -> dict:
        if self.solver == "cplex":
            return {"time_limit_s": float(self.time_limit_s), "mip_rel_gap": float(self.mip_rel_gap),
                    "mip_abs_gap": float(self.mip_abs_gap), "threads": int(self.threads),
                    "deterministic": bool(self.deterministic), "seed": self.seed}
        return {"time_limit_s": float(self.time_limit_s), "mip_rel_gap": float(self.mip_rel_gap)}

    def as_dict(self) -> dict:
        return {**asdict(self), "options": self.solver_options()}


def protocol_from_config(params: sc.ParameterSet, solver: str, *, level: str = "test") -> SolverProtocol:
    """The configured protocol of ``solver`` (``"cplex"`` or ``"highs"``) at ``level`` (``"test"`` or ``"offline"``)."""

    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {SOLVERS}.")
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}.")
    settings = params.data["solver_protocol"][solver]
    limit = float(settings["time_limit_s"][level])
    if solver == "cplex":
        return SolverProtocol("cplex", limit, float(settings["mipgap"]), float(settings["absmipgap"]),
                              int(settings["threads"]), settings["parallel"] == "deterministic",
                              int(settings["randomseed"]), label=f"cplex-{level}")
    return SolverProtocol("highs", limit, float(settings["mip_rel_gap"]), 0.0, 1, True, None, label=f"highs-{level}")


def cplex_available() -> bool:
    """True when the ``cplex`` Python module can be imported (its edition is checked elsewhere)."""

    return importlib.util.find_spec("cplex") is not None


def available_solver(preference: str = "auto") -> str:
    """``"cplex"`` when requested or available, otherwise ``"highs"`` for ``preference="auto"``."""

    if preference == "highs":
        return "highs"
    if preference == "cplex":
        if not cplex_available():
            raise RuntimeError("CPLEX was requested but the cplex module is not installed "
                               "(see scripts/check_cplex_runtime.py).")
        return "cplex"
    if preference == "auto":
        return "cplex" if cplex_available() else "highs"
    raise ValueError("preference must be 'auto', 'cplex' or 'highs'.")


# ---------------------------------------------------------------------------
# Solving
# ---------------------------------------------------------------------------


def _solve_inline(instance: om.Eq40Instance, protocol: SolverProtocol, log_path) -> om.SolveRecord:
    start = time.perf_counter()
    model = om.build_eq40_model(instance)
    build_s = time.perf_counter() - start
    if protocol.solver == "cplex":
        record = om.solve_cplex(model, log_path=str(log_path) if log_path else None, **protocol.solver_options())
    else:
        record = om.solve_highs(model, **protocol.solver_options())
    record.extra["model_build_s"] = build_s
    return record


def _solve_worker(payload: dict) -> dict:
    """Entry point of the solving process (importable, as the spawn start method requires)."""

    instance = om.Eq40Instance.from_dict(payload["instance"])
    protocol = SolverProtocol(**payload["protocol"])
    record = _solve_inline(instance, protocol, payload["log_path"])
    out = record.to_dict(include_solution=True)
    out["peak_rss_mb"] = om.peak_rss_mb()
    return out


def _record_from_dict(values: dict) -> om.SolveRecord:
    solution = values.pop("solution", None)
    fields = {name: values.get(name) for name in om.SolveRecord._FIELDS}
    fields["extra"] = dict(fields.get("extra") or {})
    if solution is not None:
        solution = om.Eq40Solution(**{k: np.asarray(v, dtype=float) for k, v in solution.items()})
    return om.SolveRecord(solution=solution, **fields)


def solve(instance: om.Eq40Instance, protocol: SolverProtocol, *, log_path=None,
          isolate: bool = True) -> om.SolveRecord:
    """Solve ``instance`` under ``protocol``; ``isolate=True`` uses a fresh process (per-solve peak memory)."""

    if isolate:
        payload = {"instance": instance.to_dict(), "log_path": str(log_path) if log_path else None,
                   "protocol": {k: v for k, v in asdict(protocol).items()}}
        context = multiprocessing.get_context("spawn")
        with context.Pool(processes=1, maxtasksperchild=1) as pool:
            record = _record_from_dict(pool.apply(_solve_worker, (payload,)))
    else:
        record = _solve_inline(instance, protocol, log_path)
    record.extra["isolated_process"] = bool(isolate)
    record.extra["protocol"] = protocol.as_dict()
    if log_path:
        record.extra["log_path"] = str(log_path)
    return record


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def canonical_energy(instance: om.Eq40Instance, solution: om.Eq40Solution) -> dict:
    """Battery replay of the chosen transmissions storing all harvest that fits (minimum energy not stored)."""

    plan = solution.rounded()
    replay = om.derive_states(instance, plan.x, plan.s, omega=None)
    energies = np.where(instance.link_enabled[..., None], instance.energy_j, 0.0)
    used = np.einsum("tnjm,tnjm->t", energies, np.where(instance.link_enabled[..., None], plan.x, 0.0))
    return {"b": replay.b, "omega": replay.omega, "used": used}


def binding_resource(instance: om.Eq40Instance, plan: om.Eq40Solution, leftover_j) -> np.ndarray:
    """Which resource stopped service in each TTI: ``"rb"``, ``"energy"`` or ``""`` (nothing waits, or reserve).

    A TTI is *RB-limited* when packets are still queued after transmission and
    every resource block is assigned. It is *energy-limited* when packets are
    queued, some resource blocks are free, and the energy left in the battery
    (canonical replay) cannot pay for one more packet of any waiting user on
    the free blocks, counting the spare bits of the blocks the user already
    holds. Otherwise the plan kept affordable service for later (or nothing
    waited). This is a diagnostic of the returned plan, not a constraint.
    """

    enabled = instance.link_enabled[..., None]
    x = np.where(enabled, plan.x, 0.0)
    energy = np.where(enabled, instance.energy_j, np.inf)
    bits = instance.bits_per_assignment
    capacity = np.einsum("tnjm,m->tj", x, bits)
    used_rb = x.sum(axis=(2, 3)) > 0.5
    out = np.full(instance.T, "", dtype=object)
    for i in range(instance.T):
        waiting = np.flatnonzero(plan.Q[i] > 0.5)
        if waiting.size == 0:
            continue
        free = np.flatnonzero(~used_rb[i])
        if free.size == 0:
            out[i] = "rb"
            continue
        cheapest = math.inf
        for j in waiting:
            need = instance.packet_size_bits * (plan.s[i, j] + 1.0) - capacity[i, j]
            cheapest = min(cheapest, sc.min_energy_for_bits(energy[i, free, j, :], bits, need) if need > 0 else 0.0)
        if cheapest > float(leftover_j[i]) * (1.0 + 1e-9):
            out[i] = "energy" if math.isfinite(cheapest) else "rb"
    return out


def _empty_metrics() -> dict:
    return {name: None for name in REQUIRED_ROW_FIELDS}


def run_metrics(instance: om.Eq40Instance, record: om.SolveRecord, *, presolve: dict | None = None) -> dict:
    """One flat record of a solve: solver data, packets, energy, battery, activation and verification."""

    row = _empty_metrics()
    settings = record.extra.get("protocol", {})
    row.update({
        "solver": record.solver, "solver_version": record.solver_version, "status": record.status,
        "raw_status": record.raw_status, "objective": record.objective, "best_bound": record.best_bound,
        "mip_gap": record.mip_gap, "wall_time_s": record.wall_time_s, "peak_rss_mb": record.peak_rss_mb,
        "time_limit_s": settings.get("time_limit_s"), "mip_rel_gap_setting": settings.get("mip_rel_gap"),
        "mip_abs_gap_setting": settings.get("mip_abs_gap"), "threads": settings.get("threads"),
        "solver_seed": settings.get("seed"), "n_variables": record.n_variables,
        "n_constraints": record.n_constraints, "n_binary": record.n_binary,
        "n_general_integer": record.n_general_integer, "n_continuous": record.n_continuous,
        "n_nonzeros": record.n_nonzeros, "offered_packets": int(instance.arrivals.sum()),
        "energy_harvested_j": float(np.sum(instance.harvest_j)), "battery_capacity_j": instance.battery_capacity_j,
        "battery_initial_j": instance.initial_battery_j,
    })
    if presolve is not None:
        row["packet_energy_feasible_fraction"] = presolve["packet_energy_feasible_fraction"]
        row["users_never_servable"] = ";".join(f"u{u}" for u in presolve["users_never_servable"])
    if record.solution is None:
        row["verification_ok"] = False
        return row

    report = om.verify_solution(instance, record.solution)
    totals = report.totals
    plan = record.solution.rounded()
    canonical = canonical_energy(instance, record.solution)
    tol_e = 1e-6 * instance.battery_capacity_j
    queue_prev = np.vstack([instance.initial_queue[None, :], plan.Q[:-1]])
    admitted = queue_prev + instance.arrivals - plan.d
    b_prev = np.concatenate([[instance.initial_battery_j], record.solution.b[:-1]])
    overflow = np.maximum(0.0, b_prev + instance.harvest_j - instance.battery_capacity_j)
    refused = record.solution.omega - overflow > tol_e
    enabled = instance.link_enabled[..., None]
    x = np.where(enabled, plan.x, 0.0)
    capacity = np.einsum("tnjm,m->tj", x, instance.bits_per_assignment)
    smallest = np.where(x > 0.5, instance.bits_per_assignment[None, None, None, :], np.inf).min(axis=(1, 3))
    releasable = (x.sum(axis=(1, 3)) > 0.5) & (capacity - smallest >= instance.packet_size_bits * plan.s - 1e-9)
    binding = binding_resource(instance, plan, canonical["b"])
    served = round(float(plan.s.sum()))
    offered = row["offered_packets"]
    row.update({
        "drops": totals["drops"], "backlog": totals["backlog"], "served_packets": served,
        "served_bits": float(served * instance.packet_size_bits),
        "throughput_bits_per_tti": float(served * instance.packet_size_bits / instance.T),
        "final_queue_total": round(float(plan.Q[-1].sum())),
        "drop_rate": float(totals["drops"] / offered) if offered else 0.0,
        "energy_used_j": totals["energy_used_j"],
        "energy_not_stored_solver_j": float(np.sum(record.solution.omega)),
        "energy_not_stored_min_j": float(np.sum(canonical["omega"])),
        "battery_final_j": float(canonical["b"][-1]), "battery_min_j": float(np.min(canonical["b"])),
        "battery_max_j": float(np.max(canonical["b"])),
        "ttis_battery_below_1pct": int(np.sum(canonical["b"] <= 0.01 * instance.battery_capacity_j)),
        "ttis_battery_saturated": int(np.sum(canonical["omega"] > tol_e)),
        "ttis_energy_limited": int(np.sum(binding == "energy")), "ttis_rb_limited": int(np.sum(binding == "rb")),
        "overflow_events": int(np.sum(plan.d > 0.5)),
        "buffer_full_events": int(np.sum(np.abs(admitted - instance.buffer_capacity[None, :]) < 0.5)),
        "verification_ok": bool(report.ok), "n_violations": len(report.violations),
        "packet_balance_residual": totals["packet_balance_residual"],
        "energy_balance_residual_j": totals["energy_balance_residual_j"],
        "integrality_energy_gap_j": totals["integrality_energy_gap_j"],
        "harvest_refused_ttis": int(np.sum(refused)), "releasable_subcarrier_pairs": int(np.sum(releasable)),
    })
    return row


# ---------------------------------------------------------------------------
# Experimental design of Part B (from the configuration)
# ---------------------------------------------------------------------------


def _design_block(params: sc.ParameterSet, block: str) -> dict:
    design = params.data["experiment_design"]["part_b"]
    if block not in design or not block.startswith("b"):
        raise KeyError(f"Unknown Part B block {block!r}.")
    return design[block]


def _per_solver(value, solver: str):
    return value[solver] if isinstance(value, dict) else value


def block_protocol(params: sc.ParameterSet, block: str, *, solver: str) -> SolverProtocol:
    """Solver protocol of a Part B block (its ``time_limit`` level: ``test`` or ``offline``)."""

    return protocol_from_config(params, solver, level=_design_block(params, block)["time_limit"])


def design_specs(params: sc.ParameterSet, block: str, *, solver: str) -> list[sc.ScenarioSpec]:
    """Scenario specs of a Part B block; every window starts at the configured exploratory TTIs.

    ``b1_incremental_horizons`` and ``b2_longer_horizons`` vary the horizon on
    the baseline (both harvest profiles in b1); ``b3_one_factor_sensitivity``
    changes one factor at a time from the baseline; ``b4_stage1_seeds`` repeats
    the baseline for every Stage I seed. Horizons may depend on the solver
    (HiGHS cannot close the larger instances within the limits).
    """

    from fl_downlink import config as stage1

    part_b = params.data["experiment_design"]["part_b"]
    config = _design_block(params, block)
    baseline = dict(part_b["baseline"])
    if block == "b5_reproducibility":
        return []
    windows = sc.exploratory_window_starts(params, T=1, count=int(part_b["window_count"]))
    windows = windows[: int(config.get("windows", len(windows)))]
    seeds = config.get("stage1_seeds", [42])
    specs: list[sc.ScenarioSpec] = []

    def add(T: int, **changes) -> None:
        for seed in seeds:
            for station in stage1.STATION_IDS:
                for start in windows:
                    specs.append(sc.ScenarioSpec(seed=int(seed), station=station, start_tti=int(start), T=int(T),
                                                 **{**baseline, **changes}))

    if block in ("b1_incremental_horizons", "b2_longer_horizons"):
        for T in _per_solver(config["horizons"], solver):
            for profile in config["harvest_profiles"]:
                add(T, harvest_profile=profile)
    elif block == "b3_one_factor_sensitivity":
        T = _per_solver(config["horizon"], solver)
        for factor, levels in config["levels"].items():
            for level in levels:
                add(T, **{factor: level})
    elif block == "b4_stage1_seeds":
        add(_per_solver(config["horizon"], solver))
    return specs


# ---------------------------------------------------------------------------
# Runs, grids and manifests
# ---------------------------------------------------------------------------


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
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def run_case(params: sc.ParameterSet, spec: sc.ScenarioSpec, protocol: SolverProtocol, *, out_dir=None,
             isolate: bool = True, label: str = "", part: str = "B", run_id: str | None = None) -> dict:
    """Build, check, solve, verify and record one instance (writes its trajectory when ``out_dir`` is given)."""

    instance, meta = sc.build_instance(params, spec)
    presolve = sc.presolve_checks(instance)
    run_id = run_id or f"{part}-{meta['instance_digest'][:12]}-{protocol.solver}"
    out_dir = Path(out_dir) if out_dir else None
    if out_dir is not None:  # the same instance solved again (reproducibility checks) gets its own files
        base, repeat = run_id, 1
        while (out_dir / "trajectories" / f"{run_id}.json").exists():
            repeat += 1
            run_id = f"{base}-r{repeat}"
    log_path = None
    if out_dir is not None and protocol.solver == "cplex":
        (out_dir / "logs").mkdir(parents=True, exist_ok=True)
        log_path = out_dir / "logs" / f"{run_id}.log"
    record = solve(instance, protocol, log_path=log_path, isolate=isolate)
    row = run_metrics(instance, record, presolve=presolve)
    row.update({k: v for k, v in spec.as_dict().items() if k in REQUIRED_ROW_FIELDS})
    if row["buffer_delay_ttis"] is None:
        row["buffer_delay_ttis"] = params.value("buffer_capacity")["delay_ttis"]
    row.update({"run_id": run_id, "label": label or spec.label, "part": part, "partition": spec.partition,
                "config_version": params.version, "config_digest": params.digest,
                "instance_digest": meta["instance_digest"]})
    trajectory = None
    if record.solution is not None:
        trajectory = om.trajectory(instance, record.solution)
        canonical = canonical_energy(instance, record.solution)
        trajectory["canonical_battery"] = [
            {"tti": i + 1, "battery_end_j": float(canonical["b"][i]), "not_stored_j": float(canonical["omega"][i]),
             "energy_used_j": float(canonical["used"][i])} for i in range(instance.T)]
    if out_dir is not None:
        (out_dir / "trajectories").mkdir(parents=True, exist_ok=True)
        document = {**(trajectory or {"users": [], "battery": [], "allocations": []}), "run_id": run_id,
                    "meta": meta, "presolve": presolve, "record": record.to_dict(include_solution=False)}
        (out_dir / "trajectories" / f"{run_id}.json").write_text(
            json.dumps(_jsonable(document), indent=1) + "\n", encoding="utf-8")
    return {"row": row, "trajectory": trajectory, "instance": instance, "record": record, "meta": meta,
            "presolve": presolve}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_state(root: Path) -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                                timeout=10, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True,
                               timeout=10, check=True).stdout.strip() != ""
        return {"commit": commit, "uncommitted_changes": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "uncommitted_changes": None}


def write_manifest(out_dir, params: sc.ParameterSet, protocol: SolverProtocol, *, part: str, n_runs: int,
                   extra: dict | None = None) -> Path:
    """``manifest.json``: configuration, solver protocol, environment, git state and file digests."""

    import pandas
    import scipy

    from fl_downlink import config as stage1

    out_dir = Path(out_dir)
    files = {path.relative_to(out_dir).as_posix(): _sha256(path)
             for path in sorted(out_dir.rglob("*")) if path.is_file() and path.name != "manifest.json"}
    config_path = params.path
    try:
        config_path = config_path.resolve().relative_to(stage1.PROJECT_ROOT.resolve()).as_posix()
    except (AttributeError, ValueError):
        config_path = str(config_path)
    manifest = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "part": part, "n_runs": int(n_runs),
        "config": {"path": config_path, "version": params.version, "status": params.status,
                   "digest": params.digest, "protocol_frozen": params.protocol_frozen},
        "solver_protocol": protocol.as_dict(),
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pandas.__version__},
        "git": _git_state(stage1.PROJECT_ROOT),
        "files": files,
        "notes": ("Eq. (40) prices drops and backlog only; throughput, energy used and energy not stored are "
                  "descriptive and may differ between optimal solutions. energy_not_stored_min_j and the battery "
                  "columns come from the canonical replay (store all harvest that fits)."),
        **(extra or {}),
    }
    path = out_dir / "manifest.json"
    path.write_text(json.dumps(_jsonable(manifest), indent=1) + "\n", encoding="utf-8")
    return path


def run_grid(params: sc.ParameterSet, specs, protocol: SolverProtocol, out_dir, *, part: str,
             isolate: bool = True, label: str = "", progress=None, extra_manifest: dict | None = None):
    """Run every spec, write ``runs.csv`` (rewritten after each run), trajectories and ``manifest.json``."""

    import pandas as pd

    specs = list(specs)
    for spec in specs:  # refuse the whole grid before solving anything if one window is not allowed
        sc.check_window(params, spec.start_tti, spec.T, spec.partition)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for number, spec in enumerate(specs, start=1):
        row = run_case(params, spec, protocol, out_dir=out_dir, isolate=isolate, label=label, part=part)["row"]
        rows.append(row)
        pd.DataFrame(rows, columns=list(REQUIRED_ROW_FIELDS)).to_csv(out_dir / "runs.csv", index=False)
        if progress is not None:
            progress(number, len(specs), row)
    table = pd.DataFrame(rows, columns=list(REQUIRED_ROW_FIELDS))
    table.to_csv(out_dir / "runs.csv", index=False)
    write_manifest(out_dir, params, protocol, part=part, n_runs=len(rows), extra=extra_manifest)
    return table

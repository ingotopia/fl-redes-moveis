"""Phase A runner of the Stage II revision (notebook 20b): cases, energy certificate, policy set and outputs.

A *case* is one window of the Stage I training series of one station, with a
packet size, a buffer rule and an energy level; :func:`build_truth` turns it
into the realised data of :mod:`fl_downlink.eq40_online`. Every policy of a
case runs on the same realised data and from the same initial state.

The settings live in ``config/stage2/eq40_online_v1.json`` (a draft), which pins
the offline configuration of notebook 20 by digest and changes none of its
physical parameters. The energy level of the online study is the base
article's literal level with harvest and battery multiplied together by a
factor (an explicit hypothesis, see :func:`energy_certificate`).

Nothing here reads the validation or the test partition: cases are checked
with :func:`fl_downlink.stage2_scenario.check_window` before any data is read.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from fl_downlink import config as stage1
from fl_downlink import eq40_online as eo
from fl_downlink import ofdma_milp as om
from fl_downlink import stage2_scenario as sc

__all__ = [
    "DEFAULT_ONLINE_CONFIG",
    "POLICIES",
    "OnlineCase",
    "build_truth",
    "energy_certificate",
    "load_online_config",
    "make_policy",
    "offline_reference",
    "online_run_starts",
    "radio_capacity_packets",
    "run_case",
    "run_matrix",
    "stage_cases",
    "stale_modules",
    "verify_outputs",
    "write_outputs",
]

SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()  # see stale_modules
DEFAULT_ONLINE_CONFIG = stage1.PROJECT_ROOT / "config" / "stage2" / "eq40_online_v1.json"
REQUIRED_SECTIONS = ("schema", "version", "status", "protocol_frozen", "base_config", "timing", "energy", "traffic",
                     "policies", "horizons", "execution_rule", "channel_information", "runs", "stages",
                     "solver_protocol")
# name -> (kind, arrival information, horizon)
POLICIES = {
    "A0-H3": ("milp", "none", 3),
    "A0-H1": ("milp", "none", 1),
    "B-H3": ("milp", "perfect", 3),
    "B-H1": ("milp", "perfect", 1),
    "LQF": ("lqf", "none", 1),
}
_ONLINE_WINDOWS_PURPOSE = 4  # spawn-key purpose of the online window starts (1-3 are used by stage2_scenario)
_TRAJECTORY_FIELDS = ("arrivals", "drops", "overflow", "admitted", "served", "planned_served", "queue",
                      "battery_j", "harvest_j", "discarded_j", "energy_available_j", "energy_used_j",
                      "energy_limited", "user_unavailable", "x")
_CASE_FIELDS = ("seed", "station", "start_tti", "steps", "packet_bits", "buffer_delay_ttis", "lookahead",
                "energy_level", "energy_factor", "initial_queue", "initial_battery", "partition")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def stale_modules() -> list[str]:
    """Modules whose source changed on disk after they were imported (a notebook kernel holding old code).

    Each checked module stores ``SOURCE_SHA256`` when it is imported; a module
    without it predates this check and is reported too.
    """

    import sys

    names = ("fl_downlink.ofdma_milp", "fl_downlink.eq40_online", "fl_downlink.eq40_online_experiments")
    stale = []
    for name in names:
        module = sys.modules.get(name)
        if module is None:
            continue
        on_disk = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        if getattr(module, "SOURCE_SHA256", None) != on_disk:
            stale.append(name)
    return stale


def load_online_config(path: Path | str | None = None) -> dict:
    """Read the online configuration and check that it still matches the offline configuration it pins."""

    path = Path(path) if path else DEFAULT_ONLINE_CONFIG
    data = json.loads(path.read_text(encoding="utf-8"))
    missing = [key for key in REQUIRED_SECTIONS if key not in data]
    if missing:
        raise ValueError(f"online configuration lacks {missing}.")
    unknown = set(data["policies"]) - set(POLICIES)
    if unknown:
        raise ValueError(f"unknown policies {sorted(unknown)}; known: {sorted(POLICIES)}.")
    base = data["base_config"]
    params = sc.load_parameters(stage1.PROJECT_ROOT / base["path"])
    if base["version"] != params.version or base["digest"] != params.digest:
        raise ValueError(f"the offline configuration {base['path']} changed (version {params.version}, digest "
                         f"{params.digest}); this online configuration pins version {base['version']}, digest "
                         f"{base['digest']}.")
    out = json.loads(json.dumps(data))
    out["_digest"] = sc.canonical_digest(data)
    out["_path"] = str(path)
    return out


def online_run_starts(params: sc.ParameterSet, *, max_steps: int, lookahead: int, count: int,
                      stream: int = 0) -> list[int]:
    """First TTIs of online runs, drawn reproducibly inside the exploration partition (TTIs 201-3500).

    The draw depends on ``max_steps`` (the longest run of the study), not on a
    run's own length, so shorter runs that start at the same TTI are prefixes
    of longer ones (the timing stage is a prefix of the main stage).
    """

    first = int(params.data["partitions"]["exploration"]["first_tti"])
    last = int(params.data["partitions"]["exploration"]["last_tti"]) - int(max_steps) - int(lookahead) + 1
    if last < first:
        raise ValueError("the run does not fit in the exploration partition.")
    sequence = np.random.SeedSequence(entropy=int(params.data["seeds"]["root_entropy"]),
                                      spawn_key=(_ONLINE_WINDOWS_PURPOSE, int(stream)))
    starts = np.random.default_rng(sequence).choice(np.arange(first, last + 1), size=int(count), replace=False)
    return sorted(int(s) for s in starts)


# ---------------------------------------------------------------------------
# Cases and realised data
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OnlineCase:
    """One online run's data: a Stage I window plus packet size, buffer rule and energy level."""

    seed: int
    station: str
    start_tti: int
    steps: int
    packet_bits: float
    buffer_delay_ttis: float
    lookahead: int = 2
    energy_level: str = "article_literal"
    energy_factor: float = 1000.0
    initial_queue: str = "empty"
    initial_battery: str = "half"
    partition: str = "exploration"

    def __post_init__(self) -> None:
        if int(self.steps) < 1 or int(self.lookahead) < 0:
            raise ValueError("steps must be positive and lookahead non-negative.")
        if not (float(self.packet_bits) > 0 and float(self.buffer_delay_ttis) > 0 and float(self.energy_factor) > 0):
            raise ValueError("packet_bits, buffer_delay_ttis and energy_factor must be positive.")

    @property
    def label(self) -> str:
        return (f"s{self.seed}-{self.station}-t{self.start_tti}-L{self.steps}-ell{self.packet_bits:g}-"
                f"D{self.buffer_delay_ttis:g}-k{self.energy_factor:g}")


def build_truth(params: sc.ParameterSet, case: OnlineCase) -> eo.OnlineTruth:
    """Realised data of ``case``: ``steps + lookahead`` TTIs from :func:`fl_downlink.stage2_scenario.build_instance`.

    The packet size is set exactly; harvest and battery are multiplied by the
    energy factor and the initial battery is set from the case's mode on the
    scaled battery. Arrivals, gains and the random streams are those of the
    offline builder for the same seed, station and first TTI.
    """

    T = int(case.steps) + int(case.lookahead)
    sc.check_window(params, int(case.start_tti), T, case.partition)
    spec = sc.ScenarioSpec(seed=int(case.seed), station=case.station, start_tti=int(case.start_tti), T=T,
                           harvest_scale=case.energy_level, buffer_delay_ttis=float(case.buffer_delay_ttis),
                           initial_queue=case.initial_queue, initial_battery=case.initial_battery,
                           partition=case.partition)
    base, meta = sc.build_instance(params, spec)
    data = base.to_dict()
    factor = float(case.energy_factor)
    data["packet_size_bits"] = float(case.packet_bits)
    data["harvest_j"] = (np.asarray(data["harvest_j"], dtype=float) * factor).tolist()
    data["battery_capacity_j"] = float(data["battery_capacity_j"]) * factor
    data["initial_battery_j"] = data["battery_capacity_j"] / 2.0 if case.initial_battery == "half" else 0.0
    instance = om.Eq40Instance.from_dict(data)
    tau = float(params.value("tti_tau"))
    mean_harvest = sc.harvest_powers(params, case.energy_level)["mean_w"] * tau * factor
    record = {
        "case": asdict(case), "label": case.label, "spec": spec.as_dict(), "config_version": params.version,
        "config_digest": params.digest, "instance_digest": sc.instance_digest(instance),
        "base_instance_digest": meta["instance_digest"], "spawn_keys": meta["spawn_keys"],
        "distance_m": meta["channel"]["distance_m"], "large_scale_gain": meta["channel"]["large_scale_gain"],
        "buffer_capacity": instance.buffer_capacity.tolist(), "user_mean_arrivals": meta["user_mean_arrivals"],
        "battery_capacity_j": instance.battery_capacity_j, "mean_harvest_j": mean_harvest,
    }
    return eo.OnlineTruth.from_instance(instance, large_scale_gain=np.asarray(meta["channel"]["large_scale_gain"]),
                                        mean_harvest_j=mean_harvest, meta=record)


def radio_capacity_packets(*, packet_bits: float, resource_blocks: int, top_bits: float) -> int:
    """Whole packets one TTI carries when every resource block uses the top MCS for one user (upper bound)."""

    return int(math.floor(int(resource_blocks) * float(top_bits) / float(packet_bits) + 1e-9))


def energy_certificate(truth: eo.OnlineTruth, *, steps: int) -> dict:
    """Policy-independent check that energy cannot limit any allocation in the first ``steps`` TTIs.

    The most expensive allocation a TTI admits uses the top MCS on every
    resource block for the user with the largest Eq. (3) energy on it (energy
    grows with the SNR threshold). Starting from the initial battery, the
    battery is charged with the true harvest (capped at ``Bmax``) and
    discharged by that worst allocation; a TTI is *certified* when the energy
    available covers it. In a certified TTI no decision of any policy can be
    cut by (40k)-(40m), whatever the earlier decisions were (a failing TTI
    resets the recursion to an empty battery, the worst case).
    """

    inst = truth.instance
    steps = int(steps)
    top = np.where(inst.link_enabled, inst.energy_j[..., -1], np.nan)[:steps]
    worst = np.nan_to_num(np.nanmax(np.where(np.isnan(top), -np.inf, top), axis=2), neginf=0.0).sum(axis=1)
    cheapest = np.nan_to_num(np.nanmin(np.where(np.isnan(top), np.inf, top), axis=2), posinf=0.0).sum(axis=1)
    level, certified = float(inst.initial_battery_j), []
    for i in range(steps):
        available = min(float(inst.battery_capacity_j), level + float(inst.harvest_j[i]))
        certified.append(bool(available >= worst[i]))
        level = max(0.0, available - worst[i])

    def stats(values):
        return {"median": float(np.median(values)), "p90": float(np.percentile(values, 90)),
                "max": float(np.max(values))}

    return {"certified": certified, "certified_fraction": float(np.mean(certified)),
            "uncertified_ttis": [i for i, ok in enumerate(certified) if not ok],
            "worst_full_capacity_j": stats(worst), "cheapest_full_capacity_j": stats(cheapest),
            "battery_capacity_j": float(inst.battery_capacity_j), "mean_harvest_j": float(np.mean(inst.harvest_j))}


# ---------------------------------------------------------------------------
# Policies, cases and the offline reference
# ---------------------------------------------------------------------------


def make_policy(name: str, solver):
    kind, _, _ = POLICIES[name]
    return eo.MilpPolicy(solver, name=name) if kind == "milp" else eo.LongestQueueFirstPolicy()


def offline_reference(truth: eo.OnlineTruth, length: int, solver) -> dict:
    """Offline optimum C of Eq. (40) over the first ``length`` TTIs (true data, same initial state)."""

    instance = truth.prefix(int(length))
    record = solver(om.build_eq40_model(instance))
    out = {"window_ttis": int(length), "status": record.status, "objective": None, "drops": None, "backlog": None,
           "best_bound": record.best_bound, "mip_gap": record.mip_gap, "wall_time_s": record.wall_time_s,
           "deterministic_ticks": (record.extra or {}).get("deterministic_ticks")}
    if record.solution is not None:
        solution = record.solution.rounded()
        out.update({"objective": int(round(record.objective)), "drops": int(solution.d.sum()),
                    "backlog": int(solution.Q.sum()), "served": int(solution.s.sum())})
    return out


def run_case(params: sc.ParameterSet, case: OnlineCase, *, policies, solver, execution: str = "truncate",
             channel_info: str = "oracle", regret_policies=(), regret_horizon: int = 3,
             regret_solver=None, offline_window: int | None = None, truth: eo.OnlineTruth | None = None,
             progress=None) -> tuple[list[dict], dict]:
    """Run every named policy on the same realised data; one summary row per policy."""

    truth = truth or build_truth(params, case)
    certificate = energy_certificate(truth, steps=case.steps)
    capacity = radio_capacity_packets(packet_bits=case.packet_bits, resource_blocks=truth.N,
                                      top_bits=float(np.max(truth.instance.bits_per_assignment)))
    offline = offline_reference(truth, offline_window, solver) if offline_window else None
    rows, runs = [], {}
    for name in policies:
        kind, arrival_info, horizon = POLICIES[name]
        regret = name in tuple(regret_policies)
        run = eo.run_online(truth, make_policy(name, solver), steps=case.steps, horizon=horizon,
                            arrival_info=arrival_info, channel_info=channel_info, execution=execution,
                            regret_horizon=regret_horizon if regret else None,
                            regret_solver=(regret_solver or solver) if regret else None)
        summary = run.summary()
        row = {**{k: v for k, v in asdict(case).items()}, "case_label": case.label, **summary,
               "policy": name, "policy_kind": kind, "buffer_capacity": truth.buffer_capacity.tolist(),
               "radio_capacity_packets": capacity,
               "offered_load": summary["arrivals_total"] / case.steps / capacity,
               "energy_certified_fraction": certificate["certified_fraction"],
               "instance_digest": truth.meta.get("instance_digest"),
               "config_digest": truth.meta.get("config_digest")}
        if offline is not None:
            W = int(offline_window)
            omega = 1 + W * int(truth.buffer_capacity.sum())
            drops, backlog = int(run.trajectory["drops"][:W].sum()), int(run.trajectory["queue"][:W].sum())
            row.update({"prefix_ttis": W, "prefix_drops": drops, "prefix_backlog": backlog,
                        "prefix_objective": omega * drops + backlog,
                        **{f"offline_{k}": v for k, v in offline.items() if k != "window_ttis"}})
        rows.append(row)
        runs[name] = run
        if progress is not None:
            progress(case, name, row)
    return rows, runs


def stage_cases(config: dict, params: sc.ParameterSet, stage: str, **overrides) -> list[OnlineCase]:
    """Cases of a stage of the configuration (stations x packet sizes x buffer rules x windows)."""

    block = {**config["stages"][stage], **overrides}
    runs = config["runs"]
    steps, lookahead = int(block.get("steps", 100)), int(runs["lookahead"])
    if steps > int(runs["max_steps"]):
        raise ValueError(f"steps = {steps} exceeds runs.max_steps = {runs['max_steps']} of the configuration.")
    starts = online_run_starts(params, max_steps=int(runs["max_steps"]), lookahead=lookahead,
                               count=int(runs["starts_count"]), stream=int(runs["starts_stream"]))
    energy = config["energy"]
    cases = []
    for seed in block.get("stage1_seeds", runs["stage1_seeds"]):
        for station in block.get("stations", stage1.STATION_IDS):
            for ell in block.get("packet_bits", config["traffic"]["packet_bits_candidates"]):
                for delay in block.get("buffer_delay_ttis", config["traffic"]["buffer_delay_ttis_candidates"]):
                    for start in starts:
                        cases.append(OnlineCase(
                            seed=int(seed), station=station, start_tti=int(start), steps=steps,
                            packet_bits=float(ell), buffer_delay_ttis=float(delay), lookahead=lookahead,
                            energy_level=energy["level"], energy_factor=float(block.get("energy_factor",
                                                                                        energy["factor"])),
                            initial_queue=config["traffic"]["initial_queue"],
                            initial_battery=energy["initial_battery"]))
    return cases


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _environment() -> dict:
    import pandas
    import scipy

    out = {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__,
           "scipy": scipy.__version__, "pandas": pandas.__version__, "cplex": None}
    try:  # pragma: no cover - only where CPLEX is installed
        import cplex

        out["cplex"] = cplex.Cplex().get_version()
    except Exception:  # noqa: BLE001 - absent or unlicensed: recorded as None
        pass
    return out


def write_outputs(out_dir, *, rows: list[dict], runs: dict, config: dict, params: sc.ParameterSet,
                  solver_settings: dict, extra: dict | None = None) -> Path:
    """Write ``runs.csv``, ``decisions.csv``, ``regret.csv``, ``trajectories.npz`` and ``manifest.json``."""

    import pandas as pd

    from fl_downlink.stage2_experiments import _git_state

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([{k: (json.dumps(_jsonable(v)) if isinstance(v, (list, dict)) else v)
                           for k, v in row.items()} for row in rows])
    table.to_csv(out / "runs.csv", index=False)
    decisions, regret, arrays = [], [], {}
    for case_label, by_policy in runs.items():
        for policy, run in by_policy.items():
            for record in run.decisions:
                decisions.append({"case_label": case_label, "policy": policy,
                                  **{k: v for k, v in record.items() if not isinstance(v, (dict, list))}})
            for record in run.regret:
                regret.append({"case_label": case_label, "policy": policy, **record})
            for name in _TRAJECTORY_FIELDS:
                values = np.asarray(run.trajectory[name])
                if name == "x":
                    values = values.astype(np.int8)
                arrays[f"{case_label}/{policy}/{name}"] = values
    pd.DataFrame(decisions).to_csv(out / "decisions.csv", index=False)
    if regret:
        pd.DataFrame(regret).to_csv(out / "regret.csv", index=False)
    np.savez_compressed(out / "trajectories.npz", **arrays)
    code = {name: _sha256(stage1.PROJECT_ROOT / "fl_downlink" / name)
            for name in ("eq40_online.py", "eq40_online_experiments.py", "ofdma_milp.py", "stage2_scenario.py")}
    manifest = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "online_config": {"path": Path(config["_path"]).name, "version": config["version"],
                          "status": config["status"], "digest": config["_digest"]},
        "base_config": {"version": params.version, "digest": params.digest},
        "protocol_frozen": bool(config["protocol_frozen"]),
        "solver": solver_settings, "environment": _environment(), "git": _git_state(stage1.PROJECT_ROOT),
        "code_sha256": code, "n_rows": len(rows), "n_decisions": len(decisions), "n_regret": len(regret),
        "files": {p.relative_to(out).as_posix(): _sha256(p) for p in sorted(out.rglob("*"))
                  if p.is_file() and p.name != "manifest.json"},
        "notes": ("Eq. (40) prices drops and backlog only; energy use and the choice among equally good "
                  "allocations are not optimised and may differ between solvers."),
        **(extra or {}),
    }
    (out / "manifest.json").write_text(json.dumps(_jsonable(manifest), indent=1) + "\n", encoding="utf-8")
    return out


def _case_from_row(row) -> OnlineCase:
    values = {k: row[k] for k in _CASE_FIELDS}
    for key in ("seed", "start_tti", "steps", "lookahead"):
        values[key] = int(values[key])
    for key in ("packet_bits", "buffer_delay_ttis", "energy_factor"):
        values[key] = float(values[key])
    return OnlineCase(**values)


def verify_outputs(params: sc.ParameterSet, out_dir) -> "pandas.DataFrame":
    """Re-check every stored run against Eq. (40) on realised data rebuilt from its case.

    For each row of ``runs.csv`` the case is rebuilt with :func:`build_truth`
    (its digest must equal the stored one) and the stored trajectory is checked
    with :func:`fl_downlink.ofdma_milp.verify_solution`; the packet and energy
    balances are recomputed. Overflow indicators and discarded harvest missing
    from older files are derived (``z = 1`` exactly when packets were dropped;
    ``omega`` from the battery balance).
    """

    import pandas as pd

    out = Path(out_dir)
    table = pd.read_csv(out / "runs.csv")
    checks = []
    with np.load(out / "trajectories.npz") as data:
        stored = {k: data[k] for k in data.files}
    truths: dict[str, eo.OnlineTruth] = {}
    for _, row in table.iterrows():
        case = _case_from_row(row)
        truth = truths.setdefault(case.label, build_truth(params, case))
        key = f"{row['case_label']}/{row['policy']}"
        tr = {name.split("/")[-1]: values for name, values in stored.items() if name.startswith(key + "/")}
        steps = int(row["steps"])
        inst = truth.prefix(steps)
        used = np.asarray(tr["energy_used_j"], dtype=float)
        battery = np.asarray(tr["battery_j"], dtype=float)
        overflow = tr["overflow"] if "overflow" in tr else (np.asarray(tr["drops"]) > 0).astype(int)
        if "discarded_j" in tr:
            discarded = np.asarray(tr["discarded_j"], dtype=float)
        else:
            previous = np.concatenate([[inst.initial_battery_j], battery[:-1]])
            discarded = np.maximum(0.0, previous + inst.harvest_j - used - battery)
        solution = om.Eq40Solution(x=tr["x"].astype(float), s=tr["served"], Q=tr["queue"], d=tr["drops"],
                                   z=overflow, b=battery, omega=discarded)
        report = om.verify_solution(inst, solution)
        packets = (inst.initial_queue + inst.arrivals.sum(axis=0) - np.asarray(tr["drops"]).sum(axis=0)
                   - np.asarray(tr["served"]).sum(axis=0) - np.asarray(tr["queue"])[-1])
        energy = (inst.initial_battery_j + inst.harvest_j.sum() - discarded.sum() - used.sum() - battery[-1])
        checks.append({"case_label": row["case_label"], "policy": row["policy"],
                       "verification_ok": bool(report.ok), "n_violations": len(report.violations),
                       "violated_families": ",".join(sorted(report.families())),
                       "packet_balance_residual": int(np.abs(packets).sum()),
                       "energy_balance_residual_j": float(energy),
                       "arrivals_match": bool(np.array_equal(tr["arrivals"], inst.arrivals)),
                       "truth_digest_matches": truth.digest() == row["truth_digest"]})
    return pd.DataFrame(checks)


def run_matrix(params: sc.ParameterSet, cases, *, policies, solver, out_dir, config: dict, solver_settings: dict,
               extra: dict | None = None, progress=None, **case_options) -> list[dict]:
    """Run every case (all policies), rewriting the outputs after each case so an interruption keeps what is done."""

    rows, runs = [], {}
    for case in cases:
        case_rows, case_runs = run_case(params, case, policies=policies, solver=solver, progress=progress,
                                        **case_options)
        rows.extend(case_rows)
        runs[case.label] = case_runs
        write_outputs(out_dir, rows=rows, runs=runs, config=config, params=params, solver_settings=solver_settings,
                      extra={**(extra or {}), "cases_done": len(runs), "cases_total": len(list(cases))})
    return rows

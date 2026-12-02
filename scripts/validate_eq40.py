"""Validate the Eq. (40) implementation with three solvers. Not an experiment.

Run from the project root, with the project's virtual environment active::

    python scripts/validate_eq40.py                         # 30 tiny instances + scale fixture T = 3
    python scripts/validate_eq40.py --scale-T 3 6 12 --time-limit 600 --threads 4
    python scripts/validate_eq40.py --skip-scale            # correctness part only

Part A, correctness. Random tiny instances (synthetic, ``random_tiny_fixture``)
are solved by exhaustive enumeration, by HiGHS and, when the ``cplex`` module
is present, by CPLEX. For every instance the script records whether the
optimal values agree, whether each solution passes the independent verifier,
whether the two-stage lexicographic solve gives the same (D, Phi) as the
weight Omega, and whether the packet decisions replay identically in
``BufferSimulator`` (time convention).

Part B, sizing. The synthetic scale fixture (``synthetic_scale_fixture``:
base-article N = 15, J = 10, 15 MCSs; placeholders elsewhere, labelled
NON-EXPERIMENTAL) is solved by CPLEX, and by HiGHS with ``--highs-scale``, for
each T and energy scale. Each solve records status, objective, best bound,
MIP gap, time, sizes, versions, settings, peak memory and the verifier result.
These numbers size the future experiments of notebook 20; they are not results.

Output: ``results/eq40_validation/validation-<timestamp>.json`` (never
overwritten), CPLEX logs next to it, and a summary on screen. Exit status 0
when every Part A check passes and every Part B solution verifies, 1 otherwise.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fl_downlink import cplex_runtime as cr  # noqa: E402
from fl_downlink import ofdma_milp as om  # noqa: E402
from fl_downlink import ofdma_parameters as op  # noqa: E402

PART_A_LABEL = "Synthetic tiny instances for correctness checks; not an experimental scenario."
PART_A_FIRST_SEED = 1000


def versions() -> dict:
    out = {"python": platform.python_version()}
    for name in ("numpy", "scipy", "cplex", "docplex"):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def verification_summary(instance, solution) -> dict | None:
    if solution is None:
        return None
    report = om.verify_solution(instance, solution)
    return {"ok": report.ok, "violations": len(report.violations), "families": sorted(report.families()),
            "first_violations": [v.__dict__ for v in report.violations[:5]], "observations": list(report.observations),
            "totals": report.totals}


def failure_record(instance, solution, report) -> dict:
    """Everything needed to reproduce a verifier failure elsewhere: violations, totals, solution."""

    return {"families": sorted(report.families()), "violations": [v.__dict__ for v in report.violations],
            "totals": report.totals, "solution": solution.as_dict()}


def part_a(n_instances: int, use_cplex: bool) -> dict:
    rows = []
    for index in range(n_instances):
        seed = PART_A_FIRST_SEED + index  # disjoint from the seeds of the unit tests (0-39, 100-114)
        rng = np.random.default_rng(seed)
        big = index % 5 == 0
        inst = op.random_tiny_fixture(rng, T=3 if big else None, N=1 if big else None)
        model = om.build_eq40_model(inst)
        value, oracle = om.brute_force_optimum(inst)
        highs = om.solve_highs(model, mip_rel_gap=0.0)
        staged = om.solve_highs_lexicographic(model, mip_rel_gap=0.0)
        reports = {"enumeration": om.verify_solution(inst, oracle), "highs": om.verify_solution(inst, highs.solution)}
        weighted_totals = reports["highs"].totals
        staged_totals = om.verify_solution(inst, staged.solution).totals
        row = {
            "seed": seed, "T": inst.T, "N": inst.N, "J": inst.J, "M": inst.M,
            "n_variables": model.n_variables, "n_constraints": model.n_constraints,
            "enumeration_objective": value, "highs_objective": highs.objective, "highs_status": highs.status,
            "highs_matches_enumeration": abs(highs.objective - value) <= 1e-6,
            "verifier_ok_enumeration": reports["enumeration"].ok,
            "verifier_ok_highs": reports["highs"].ok,
            "max_integrality_deviation_highs": reports["highs"].totals["max_integrality_deviation"],
            "matrix_check_ok_enumeration": model.check(model.vector(oracle)) == [],
            "lexicographic_equal": (staged_totals["drops"], staged_totals["backlog"])
            == (weighted_totals["drops"], weighted_totals["backlog"]),
            "buffer_replay_consistent": om.replay_with_buffer_simulator(inst, highs.solution).consistent,
        }
        solutions = {"enumeration": oracle, "highs": highs.solution}
        if use_cplex:
            cplex = om.solve_cplex(model, mip_rel_gap=0.0, threads=1, seed=1)
            if cplex.solution is not None:
                reports["cplex"] = om.verify_solution(inst, cplex.solution)
                solutions["cplex"] = cplex.solution
            row.update(cplex_status=cplex.status, cplex_objective=cplex.objective,
                       cplex_matches_enumeration=cplex.objective is not None and abs(cplex.objective - value) <= 1e-6,
                       verifier_ok_cplex=cplex.solution is not None and reports["cplex"].ok,
                       max_integrality_deviation_cplex=None if cplex.solution is None
                       else reports["cplex"].totals["max_integrality_deviation"])
        failures = {name: failure_record(inst, solutions[name], report)
                    for name, report in reports.items() if not report.ok}
        if failures:
            row["failures"] = failures
            row["instance_data"] = inst.to_dict()
            for name, failure in failures.items():
                worst = max(failure["violations"], key=lambda v: v["amount"])
                print(f"  seed {seed}: {name} solution fails the verifier: {', '.join(failure['families'])}; "
                      f"largest {worst['name']} = {worst['amount']:.3g}")
        rows.append(row)
    checks = [k for k in rows[0] if k.endswith(("_matches_enumeration", "_ok_enumeration", "_ok_highs", "_ok_cplex",
                                                 "_equal", "_consistent"))]
    summary = {k: f"{sum(bool(r[k]) for r in rows)}/{len(rows)}" for k in checks}
    for solver in ("highs", "cplex"):
        key = f"max_integrality_deviation_{solver}"
        values = [(r[key], r["seed"]) for r in rows if r.get(key) is not None]
        if values:
            worst, seed = max(values)
            summary[key] = f"{worst:.3g} (seed {seed})" if worst > 0 else "0 (every instance)"
    passed = all(all(bool(r[k]) for r in rows) for k in checks)
    return {"label": PART_A_LABEL, "instances": rows, "summary": summary, "passed": passed}


def part_b(args, out_dir: Path, stamp: str, use_cplex: bool) -> list:
    entries = []
    for T in args.scale_T:
        for scale in args.energy_scale:
            for seed in args.scale_seeds:
                inst, info = op.synthetic_scale_fixture(T, seed=seed, energy_scale=scale,
                                                        mean_arrivals=args.fixture_load)
                start = time.perf_counter()
                model = om.build_eq40_model(inst)
                entry = {"T": T, "energy_scale": scale, "seed": seed, "fixture": info,
                         "instance": inst.summary(), "build_time_s": time.perf_counter() - start,
                         "n_variables": model.n_variables, "n_constraints": model.n_constraints,
                         "n_nonzeros": model.n_nonzeros}
                if use_cplex:
                    log = out_dir / f"cplex-{stamp}-T{T}-e{scale:g}-s{seed}.log"
                    record = om.solve_cplex(model, time_limit_s=args.time_limit, mip_rel_gap=args.mip_gap,
                                            mip_abs_gap=args.mip_abs_gap, threads=args.threads, seed=args.cplex_seed,
                                            workmem_mb=args.workmem_mb, node_file=args.node_file, log_path=str(log))
                    entry["cplex"] = record.to_dict()
                    entry["cplex_verification"] = verification_summary(inst, record.solution)
                if args.highs_scale:
                    record = om.solve_highs(model, time_limit_s=args.time_limit, mip_rel_gap=args.mip_gap)
                    entry["highs"] = record.to_dict()
                    entry["highs_verification"] = verification_summary(inst, record.solution)
                entries.append(entry)
                print_b_row(entry)
    return entries


def _fmt(value, spec=".6g"):
    return "-" if value is None else format(value, spec)


def print_b_row(entry: dict) -> None:
    for solver in ("cplex", "highs"):
        if solver not in entry:
            continue
        rec, ver = entry[solver], entry.get(f"{solver}_verification")
        print(f"  T={entry['T']:<3} energy x{entry['energy_scale']:<5g} seed={entry['seed']:<3} "
              f"vars={entry['n_variables']:<6} rows={entry['n_constraints']:<5} {solver:<5} {rec['status']:<18} "
              f"obj={_fmt(rec['objective'])} bound={_fmt(rec['best_bound'])} gap={_fmt(rec['mip_gap'], '.3g')} "
              f"time={rec['wall_time_s']:.1f}s peakRSS={_fmt(rec['peak_rss_mb'], '.0f')}MB "
              f"verifier={'-' if ver is None else ('ok' if ver['ok'] else 'FAILED ' + ','.join(ver['families']))}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--instances", type=int, default=30, help="tiny instances in Part A (default 30)")
    parser.add_argument("--skip-scale", action="store_true", help="run Part A only")
    parser.add_argument("--scale-T", type=int, nargs="+", default=[3], help="horizons of Part B (default 3)")
    parser.add_argument("--energy-scale", type=float, nargs="+", default=[1.0, 0.05],
                        help="energy scales of the fixture (default 1.0 and 0.05)")
    parser.add_argument("--scale-seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--time-limit", type=float, default=300.0, help="seconds per solve in Part B")
    parser.add_argument("--fixture-load", type=float, default=3.0,
                        help="mean arrivals per user and TTI of the scale fixture (placeholder; default 3)")
    parser.add_argument("--mip-gap", type=float, default=None, help="relative MIP gap (solver default if omitted)")
    parser.add_argument("--mip-abs-gap", type=float, default=None,
                        help="CPLEX absolute MIP gap; 0.999 proves optimality of the integer objective (40a)")
    parser.add_argument("--threads", type=int, default=None, help="CPLEX threads (CPLEX default if omitted)")
    parser.add_argument("--cplex-seed", type=int, default=1)
    parser.add_argument("--workmem-mb", type=float, default=None, help="CPLEX working memory before node files")
    parser.add_argument("--node-file", type=int, default=None, help="CPLEX mip.strategy.file (3 = compressed on disk)")
    parser.add_argument("--highs-scale", action="store_true", help="also solve Part B with HiGHS")
    parser.add_argument("--no-cplex", action="store_true", help="do not use CPLEX even if installed")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "eq40_validation")
    args = parser.parse_args(argv)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    use_cplex = cr.cplex_available() and not args.no_cplex
    runtime = cr.runtime_report(run_probe=use_cplex) if use_cplex else {"verdict": "not_used",
                                                                       "cplex_available": cr.cplex_available()}
    print(f"Eq. (40) validation {stamp}  (no experiment; synthetic fixtures only)")
    print(f"versions: {versions()}")
    print(f"CPLEX: {runtime['verdict']}")
    print(f"Part A: {args.instances} tiny instances (enumeration, HiGHS{', CPLEX' if use_cplex else ''})")
    result_a = part_a(args.instances, use_cplex)
    for key, value in result_a["summary"].items():
        print(f"  {key:<32} {value}")
    result_b = []
    if not args.skip_scale:
        print(f"Part B: scale fixture, T in {args.scale_T}, energy scales {args.energy_scale}, "
              f"load {args.fixture_load:g} "
              f"({'CPLEX' if use_cplex else 'no CPLEX'}{', HiGHS' if args.highs_scale else ''}); {op.FIXTURE_LABEL}")
        if not use_cplex and not args.highs_scale:
            print("  nothing to solve: CPLEX is not available and --highs-scale was not given")
        result_b = part_b(args, args.out_dir, stamp, use_cplex)
    payload = {"created": stamp, "label": "Eq. (40) validation; synthetic fixtures; not experimental results",
               "versions": versions(), "environment": cr.environment_info(), "cplex_runtime": runtime,
               "part_a": result_a, "part_b": result_b}
    path = args.out_dir / f"validation-{stamp}.json"
    if path.exists():
        path = path.with_name(f"validation-{stamp}-{time.perf_counter_ns()}.json")
    path.write_text(json.dumps(om._jsonable(payload), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Written: {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    verified = all(entry.get(f"{s}_verification") is None or entry[f"{s}_verification"]["ok"]
                   for entry in result_b for s in ("cplex", "highs"))
    ok = result_a["passed"] and verified
    print("VALIDATION " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

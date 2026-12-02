"""Which CPLEX does this virtual environment really use? Prints a report and a verdict.

Run from the project root, with the project's virtual environment active::

    python scripts/check_cplex_runtime.py
    python scripts/check_cplex_runtime.py --cos-dir /opt/ibm/ILOG/CPLEX_Studio2220
    python scripts/check_cplex_runtime.py --json results/eq40_validation/cplex_runtime.json

Installing IBM ILOG CPLEX Optimization Studio is not proof that Python uses it.
The check solves a binary model with 1,500 variables and 1,499 constraints:
the Community Edition installed by ``pip install cplex`` refuses it (CPLEX
error 1016); the full runtime from the academic installation, enabled with
``docplex config --upgrade <COS_DIR>``, solves it at once. The report also
gives the module path, the versions (module, pip distribution, runtime,
docplex) and whether the shared libraries inside the ``cplex`` package are
byte-identical to those of the COS installation, and the hints the runtime
can use to find the installation (``which cpxchecklic``, PATH and
LD_LIBRARY_PATH entries, ``CPLEX*`` variables, whose values are printed only
when they are paths).

Nothing is written unless ``--json`` is given; an existing file is never
overwritten (a timestamp is appended instead).

Exit status: 0 full edition, 1 Community Edition, 2 anything else.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fl_downlink import cplex_runtime as cr  # noqa: E402


def write_new_json(path: Path, payload: dict) -> Path:
    path = Path(path)
    if path.exists():
        path = path.with_name(f"{path.stem}-{time.strftime('%Y%m%d-%H%M%S')}{path.suffix}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def print_report(report: dict) -> None:
    env = report["environment"]
    print(f"CPLEX runtime check  {report['checked_at']}")
    print(f"Python {env['python']}  {env['executable']}  (virtual environment: {'yes' if env['in_virtualenv'] else 'NO'})")
    memory = env.get("memory_total_mb")
    print(f"Machine: {env['platform']}, {env['cpu_count']} CPUs"
          + (f", {memory / 1024:.1f} GiB RAM" if memory else ""))
    print("COS installations found: " + (", ".join(report["cos_installations"]) or "none"))
    hints = report.get("licence_environment", {})
    which = hints.get("which", {})
    print("Installation hints: which cpxchecklic = " + str(which.get("cpxchecklic")) + "; which cplex = "
          + str(which.get("cplex")) + "; which oplrun = " + str(which.get("oplrun")))
    print("  PATH entries with 'cplex': " + (", ".join(hints.get("path_entries", [])) or "none"))
    print("  LD_LIBRARY_PATH entries with 'cplex': " + (", ".join(hints.get("ld_library_path_entries", [])) or "none"))
    print("  CPLEX variables: " + (", ".join(f"{k}={v}" for k, v in hints.get("cplex_variables", {}).items())
                                   or "none"))
    info = report.get("cplex_module")
    if info is None:
        print("cplex module: NOT INSTALLED in this Python environment")
    else:
        print(f"cplex module: {info['module_file']}")
        print(f"  versions: module {info.get('module_version')}, pip distribution {info.get('distribution_version')}, "
              f"runtime {info.get('runtime_version')}, docplex {info.get('docplex_version')}")
        if info.get("runtime_error"):
            print(f"  runtime error: {info['runtime_error']}")
        libs, matches = report.get("package_libraries", []), report.get("library_matches", [])
        print(f"  shared libraries in the package: {len(libs)}; byte-identical to the COS installation: {len(matches)}")
        for match in matches:
            print(f"    {match['name']}  sha256 {match['sha256'][:16]}...  = {match['cos_path']}")
    probe = report.get("probe")
    if probe is not None:
        size = f"{probe['n_variables']} variables, {probe['n_constraints']} constraints"
        if probe.get("solved"):
            print(f"Size probe: {size}: solved ({probe.get('status_string')}), objective {probe['objective']:g} "
                  f"(expected {probe['expected_objective']}), {probe['wall_time_s']:.2f} s")
        else:
            print(f"Size probe: {size}: FAILED ({probe.get('error_kind')}): {probe.get('error')}")
    print(f"VERDICT: {report['verdict']}")
    print(f"  {report['advice']}")
    print(f"  Note: {report['licence_note']}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cos-dir", action="append", default=None,
                        help="CPLEX Optimization Studio directory (repeatable); default: CPLEX_STUDIO_DIR* "
                             "variables, /opt/ibm/ILOG/CPLEX_Studio* and ~/ibm/ILOG/CPLEX_Studio*")
    parser.add_argument("--json", type=Path, default=None, help="also write the full report to this JSON file")
    parser.add_argument("--no-probe", action="store_true", help="skip the size probe (the edition stays unknown)")
    args = parser.parse_args(argv)
    report = cr.runtime_report(run_probe=not args.no_probe, cos_dirs=args.cos_dir)
    print_report(report)
    if args.json is not None:
        print(f"Report written to {write_new_json(args.json, report)}")
    return {"full_edition": 0, "community_edition": 1}.get(report["verdict"], 2)


if __name__ == "__main__":
    raise SystemExit(main())

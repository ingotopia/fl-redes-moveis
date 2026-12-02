"""Which CPLEX does this Python environment really use? Runtime and licence check.

Installing IBM ILOG CPLEX Optimization Studio (COS) does not, by itself, make
Python use it. Since COS 22.1.2 the Python API is installed with
``pip install cplex``; the PyPI wheel is the Community Edition, limited to
1,000 variables and 1,000 constraints, and ``docplex config --upgrade
<COS_DIR>`` replaces its runtime with the one of the local COS installation.
The only reliable proof is therefore empirical: solve a model above the
Community Edition limits. The Community Edition stops with CPLEX error 1016.

The CPLEX API does not report the licence holder; an academic licence and a
commercial one run the same full-edition binary. This module reports the
*edition* actually in use (full or Community), the module path and versions,
and whether the shared libraries inside the ``cplex`` package are
byte-identical to those of a COS installation found on disk (evidence that the
upgrade came from that installation).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import os
import platform
import re
import shutil
import sys
import time
from pathlib import Path

__all__ = [
    "ADVICE",
    "COMMUNITY_EDITION_LIMIT",
    "classify_cplex_error",
    "cplex_available",
    "environment_info",
    "find_cos_installations",
    "licence_environment",
    "matching_libraries",
    "module_info",
    "probe_dimensions",
    "runtime_report",
    "shared_libraries",
    "size_probe",
    "verdict_from_probe",
]

COMMUNITY_EDITION_LIMIT = 1000  # variables and constraints
_PROBE_VARIABLES = 1500

ADVICE = {
    "not_installed": (
        "The cplex module is not installed in this Python environment. With the project's virtual "
        "environment active, run: uv pip install cplex docplex ; then: docplex config --upgrade <COS_DIR> ; "
        "then run this check again."),
    "community_edition": (
        "This is the Community Edition from PyPI: CPLEX error 1016 above 1,000 variables or constraints. "
        "Upgrade it with the local academic installation: docplex config --upgrade <COS_DIR> (for example "
        "/opt/ibm/ILOG/CPLEX_Studio2220), then run this check again."),
    "licence_error": (
        "CPLEX reports a licence problem. Check the academic COS installation and that the upgraded module "
        "points to it (docplex config --upgrade <COS_DIR>)."),
    "unknown": "The size probe failed for another reason; read the error recorded in 'probe'.",
    "not_tested": "The size probe was not run, so the edition is not known.",
    "full_edition": "Full CPLEX runtime: a model above the Community Edition limits was solved to optimality.",
}

LICENCE_NOTE = (
    "The CPLEX API does not expose the licence holder: academic and commercial licences run the same "
    "full-edition binary. A 'full_edition' verdict together with a library match to the academic COS "
    "installation is the evidence that the academic runtime is in use.")


def cplex_available() -> bool:
    return importlib.util.find_spec("cplex") is not None


def classify_cplex_error(error) -> str:
    """``community_edition_limit`` (error 1016), ``licence_error`` or ``other``."""

    args = getattr(error, "args", ()) or (str(error),)
    text = " ".join(str(a) for a in args)
    codes = {a for a in args if isinstance(a, int)}
    codes |= {int(code) for code in re.findall(r"CPLEX Error\s+(\d+)", text)}
    if 1016 in codes or "community edition" in text.lower():
        return "community_edition_limit"
    if "licen" in text.lower():
        return "licence_error"
    return "other"


def probe_dimensions() -> tuple:
    """Variables and constraints of the size probe (both above the Community Edition limit)."""

    return _PROBE_VARIABLES, _PROBE_VARIABLES - 1


def size_probe(*, time_limit_s: float = 120.0) -> dict:
    """Solve a 1,500-variable, 1,499-row binary model; the Community Edition refuses it.

    The model is a maximum independent set on a path, ``max sum x_k`` subject to
    ``x_k + x_{k+1} <= 1``; its optimum is ``ceil(n / 2)`` and its constraint
    matrix is totally unimodular, so any edition solves it at once.
    """

    import cplex
    from cplex.exceptions import CplexError

    n_vars, n_rows = probe_dimensions()
    out = {"n_variables": n_vars, "n_constraints": n_rows, "expected_objective": (n_vars + 1) // 2}
    problem = cplex.Cplex()
    start = time.perf_counter()
    try:
        for setter in (problem.set_log_stream, problem.set_results_stream, problem.set_warning_stream,
                       problem.set_error_stream):
            setter(None)
        problem.objective.set_sense(problem.objective.sense.maximize)
        problem.variables.add(obj=[1.0] * n_vars, lb=[0.0] * n_vars, ub=[1.0] * n_vars, types="B" * n_vars)
        problem.linear_constraints.add(
            lin_expr=[cplex.SparsePair(ind=[k, k + 1], val=[1.0, 1.0]) for k in range(n_rows)],
            senses="L" * n_rows, rhs=[1.0] * n_rows)
        problem.parameters.timelimit.set(float(time_limit_s))
        problem.parameters.threads.set(1)
        problem.solve()
        out["status"] = int(problem.solution.get_status())
        out["status_string"] = problem.solution.get_status_string()
        out["objective"] = float(problem.solution.get_objective_value())
        out["solved"] = True
        out["objective_ok"] = abs(out["objective"] - out["expected_objective"]) < 1e-6
        out["runtime_version"] = problem.get_version()
    except CplexError as error:
        out.update(solved=False, error=str(error), error_kind=classify_cplex_error(error))
    finally:
        out["wall_time_s"] = time.perf_counter() - start
        problem.end()
    return out


def verdict_from_probe(probe) -> str:
    if probe is None:
        return "not_tested"
    if probe.get("solved") and probe.get("objective_ok"):
        return "full_edition"
    kind = probe.get("error_kind")
    if kind == "community_edition_limit":
        return "community_edition"
    if kind == "licence_error":
        return "licence_error"
    return "unknown"


def _is_library(name: str) -> bool:
    return name.endswith((".dll", ".dylib", ".pyd")) or re.search(r"\.so(\.\d+)*$", name) is not None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def shared_libraries(directory) -> list:
    """Name, path, size and SHA-256 of every shared library under ``directory``."""

    root = Path(directory)
    if not root.is_dir():
        return []
    return [{"name": path.name, "path": str(path), "size": path.stat().st_size, "sha256": _sha256(path)}
            for path in sorted(root.rglob("*")) if path.is_file() and _is_library(path.name)]


def matching_libraries(package_libs, cos_libs) -> list:
    """Libraries of the ``cplex`` package that are byte-identical to a COS library."""

    by_hash = {lib["sha256"]: lib for lib in cos_libs}
    return [{"name": lib["name"], "package_path": lib["path"], "cos_path": by_hash[lib["sha256"]]["path"],
             "sha256": lib["sha256"]} for lib in package_libs if lib["sha256"] in by_hash]


_BIN_DIR = re.compile(r"^(?P<root>.+)/cplex/bin/[^/]+/?$")


def _cplex_entries(variable: str) -> list:
    return [entry for entry in os.environ.get(variable, "").split(os.pathsep) if entry and "cplex" in entry.lower()]


def licence_environment() -> dict:
    """What tells the CPLEX runtime where a full installation is: PATH, LD_LIBRARY_PATH, variables.

    The Community Edition runtime looks for the ``cpxchecklic`` program of a full
    installation and otherwise reports "size restricted mode"; a full runtime that
    depends on PATH may therefore fall back to the Community Edition in a process
    started without that PATH (for example a Jupyter kernel). Values of ``CPLEX*``
    variables are recorded only when they are paths (``*DIR*``, ``*PATH*``).
    """

    variables = {key: value if ("DIR" in key.upper() or "PATH" in key.upper()) else "<set>"
                 for key, value in sorted(os.environ.items()) if "CPLEX" in key.upper()}
    return {
        "cplex_variables": variables,
        "path_entries": _cplex_entries("PATH"),
        "ld_library_path_entries": _cplex_entries("LD_LIBRARY_PATH"),
        "which": {name: shutil.which(name) for name in ("cplex", "cpxchecklic", "oplrun")},
    }


def find_cos_installations(*, home=None, system_roots=("/opt/ibm/ILOG", "/opt/IBM/ILOG")) -> list:
    """COS directories from ``CPLEX_STUDIO_DIR*``, from PATH and LD_LIBRARY_PATH entries of the
    form ``<COS>/cplex/bin/<platform>`` (any directory name), and from the default install paths."""

    candidates = [Path(value) for key, value in sorted(os.environ.items())
                  if key.startswith("CPLEX_STUDIO_DIR") and value]
    for entry in _cplex_entries("PATH") + _cplex_entries("LD_LIBRARY_PATH"):
        match = _BIN_DIR.match(entry)
        if match:
            candidates.append(Path(match.group("root")))
    home = Path.home() if home is None else Path(home)
    for root in [Path(r) for r in system_roots] + [home / "ibm" / "ILOG", home / "opt" / "ibm" / "ILOG"]:
        if root.is_dir():
            candidates.extend(sorted(root.glob("CPLEX_Studio*")))
    found: list[Path] = []
    for path in candidates:
        if (path / "cplex").is_dir() and path not in found:
            found.append(path)
    return found


def _distribution_version(name: str):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def module_info() -> dict | None:
    """Location and versions of the ``cplex`` module that Python imports."""

    if not cplex_available():
        return None
    import cplex

    info = {
        "module_file": cplex.__file__,
        "package_dir": str(Path(cplex.__file__).parent),
        "module_version": getattr(cplex, "__version__", None),
        "distribution_version": _distribution_version("cplex"),
        "docplex_version": _distribution_version("docplex"),
    }
    try:
        problem = cplex.Cplex()
        info["runtime_version"] = problem.get_version()
        problem.end()
    except Exception as error:  # noqa: BLE001 - recorded, not hidden
        info["runtime_version"] = None
        info["runtime_error"] = f"{type(error).__name__}: {error}"
    return info


def _memory_total_mb():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        return None
    return None


def environment_info() -> dict:
    return {
        "python": sys.version.split()[0], "executable": sys.executable, "prefix": sys.prefix,
        "base_prefix": sys.base_prefix, "in_virtualenv": sys.prefix != sys.base_prefix,
        "platform": platform.platform(), "machine": platform.machine(), "cpu_count": os.cpu_count(),
        "memory_total_mb": _memory_total_mb(),
    }


def runtime_report(*, run_probe: bool = True, cos_dirs=None, probe_time_limit_s: float = 120.0) -> dict:
    """Everything needed to decide which CPLEX edition this environment uses."""

    cos = find_cos_installations() if cos_dirs is None else [Path(p) for p in cos_dirs]
    report = {
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "environment": environment_info(),
        "cos_installations": [str(p) for p in cos],
        "cplex_module": None,
        "probe": None,
        "licence_environment": licence_environment(),
        "licence_note": LICENCE_NOTE,
    }
    if not cplex_available():
        report.update(verdict="not_installed", advice=ADVICE["not_installed"])
        return report
    info = module_info()
    report["cplex_module"] = info
    package_libs = shared_libraries(info["package_dir"])
    cos_libs = [lib for path in cos for sub in ("cplex/bin", "cplex/python") for lib in shared_libraries(path / sub)]
    report["package_libraries"] = package_libs
    report["library_matches"] = matching_libraries(package_libs, cos_libs)
    if run_probe:
        report["probe"] = size_probe(time_limit_s=probe_time_limit_s)
    verdict = verdict_from_probe(report["probe"])
    report.update(verdict=verdict, advice=ADVICE[verdict])
    return report

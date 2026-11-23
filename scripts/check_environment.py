"""Check that the active environment matches the Stage I reference (WSL2, Python 3.11, Flower 1.40, CPU PyTorch).

Usage (from the project root, with the virtual environment active)::

    python scripts/check_environment.py

The script only reads versions and files. It reports, but does not fix,
differences; the reference versions are listed in
requirements/wsl2-environment-2026-11-23.txt.
"""

from __future__ import annotations

import importlib
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REFERENCE = {"flwr": "1.40.0", "torch": "2.10.0+cpu", "numpy": "2.4.6", "scipy": "1.17.1",
             "scikit-learn": "1.9.1", "pandas": "3.1.1", "matplotlib": "3.11.2", "ray": "2.55.1"}
MODULES = {"scikit-learn": "sklearn"}


def version(name: str) -> str | None:
    try:
        module = importlib.import_module(MODULES.get(name, name))
    except ImportError:
        return None
    return getattr(module, "__version__", "unknown")


def main() -> int:
    problems = 0
    is_wsl = Path("/proc/version").is_file() and "microsoft" in Path("/proc/version").read_text().lower()
    print(f"Platform : {platform.system()} {platform.release()} ({'WSL2' if is_wsl else 'not WSL'})")
    print(f"Python   : {platform.python_version()} at {sys.executable}")
    if sys.version_info[:2] != (3, 11):
        problems += 1
        print("  ! pyproject.toml requires Python 3.11")
    if platform.system() != "Linux":
        problems += 1
        print("  ! Flower simulations are supported here on Ubuntu/WSL2 only (see docs/troubleshooting.md)")
    for name, expected in REFERENCE.items():
        found = version(name)
        mark = "  " if found == expected else " !"
        if found is None:
            mark = " -"
        print(f"{mark} {name:13s} {str(found):14s} (reference {expected})")
        if name in ("flwr", "torch") and (found is None or not found.startswith(expected.split("+")[0][:4])):
            problems += 1
    torch = importlib.import_module("torch") if version("torch") else None
    if torch is not None and torch.version.cuda is not None:
        problems += 1
        print("  ! CUDA PyTorch detected; the reference environment uses CPU-only PyTorch")
    if version("pytest") is None:
        print("  - pytest missing: uv pip install -r requirements/stage1-extras.txt")
    from fl_downlink.provenance import verify_protocol_freeze

    report = verify_protocol_freeze(ROOT)
    print(f"Protocol digests: {'all three match the historical runs' if report.ok else 'MISMATCH'}")
    problems += 0 if report.ok else 1
    print("Environment OK" if not problems else f"{problems} problem(s) found")
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())

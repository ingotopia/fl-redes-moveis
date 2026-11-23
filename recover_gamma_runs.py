"""Recover Experiment 13 without rerunning completed Flower simulations.

Place this file at the fl-redes-moveis project root, beside pyproject.toml.
The local Experiment 13 notebook (13_gamma.ipynb or 13_gamma_sensitivity.ipynb)
must be available in notebooks/ or the project root.

Usage:
    python recover_gamma_runs.py --mode audit
    python recover_gamma_runs.py --mode single
    python recover_gamma_runs.py --mode resume

All notebook code and comments in English (en-GB). Reuses the EXACT training
function and strict cache checks from your existing Experiment 13 notebook.
It does not change the source files included in the protocol checksum.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback

TARGET = (0.6, 777, "mlp")
REQUIRED_NOTEBOOKS = ("13_gamma.ipynb", "13_gamma_sensitivity.ipynb", "notebook_13_gamma_0a1_v2.ipynb")


def locate_notebook(root: Path, selected: str | None) -> Path:
    if selected:
        p = Path(selected).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Notebook not found: {p}")
        return p
    for sub in ("notebooks", ""):
        for name in REQUIRED_NOTEBOOKS:
            p = root / sub / name
            if p.is_file():
                return p
    raise FileNotFoundError(
        "Experiment 13 notebook not found. Supply --notebook path\\to\\13_gamma.ipynb"
    )


def stage(root: Path, notebook: Path) -> dict:
    with notebook.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    cells = obj["cells"]
    def source(cell: dict) -> str:
        x = cell["source"]
        return "".join(x) if isinstance(x, list) else x
    sources = [source(c) for c in cells if c["cell_type"] == "code"]
    try:
        setup = next(s for s in sources if "GAMMAS = tuple" in s and "PROTOCOL_DIGEST" in s)
        data_code = next(s for s in sources if "def data_block(" in s and "records = []" in s)
        flower_code = next(s for s in sources if "def _read_previous" in s and "def run_flower" in s)
    except StopIteration as exc:
        raise ValueError("Experiment 13 cells not recognised. No training will run.") from exc
    import re
    setup, replacements = re.subn(r"(?m)^PILOT\s*=\s*(?:True|False)\b",
                                  "PILOT = False", setup, count=1)
    if replacements != 1:
        raise ValueError("Could not set PILOT=False. No training will run.")
    context = {"__name__": "__main__", "__builtins__": __builtins__}
    old_cwd = Path.cwd()
    os.chdir(root)
    try:
        exec(compile(setup, f"{notebook}:setup", "exec"), context)
        # The dataset validation functions are sufficient for checking gamma=0
        # equivalence. Skip the full diagnostic display and all INGARCH fits.
        generator_functions = data_code.split("records = []", 1)[0]
        if "def same_train_and_validation" not in generator_functions:
            raise ValueError("Dataset identity check missing in the notebook.")
        exec(compile(generator_functions, f"{notebook}:dataset", "exec"), context)
        linear_equivalent = {}
        for seed in context["SEEDS"]:
            linear_equivalent[seed] = all(
                context["same_train_and_validation"](
                    context["data_block"](0.0, seed, bs, generator="nonlinear"),
                    context["data_block"](0.9, seed, bs, generator="linear"),
                )
                for bs in context["STATIONS"]
            )
        if not all(linear_equivalent.values()):
            raise ValueError("The gamma=0 dataset is not identical to the linear control.")
        context["linear_equivalent"] = linear_equivalent
        exec(compile(flower_code, f"{notebook}:flower", "exec"), context)
    finally:
        os.chdir(old_cwd)
    return context


def cached(context: dict, gamma: float, seed: int, model: str) -> tuple[str | None, Path | None]:
    run_dir = context["RUNS_ROOT"] / (
        f"nonlinear_{model}_seed{seed}_r{context['ROUNDS']}_"
        f"e{context['LOCAL_EPOCHS']}_g{gamma:g}"
    )
    existing = context["_read_previous"](
        run_dir, "nonlinear", gamma, model, seed, require_protocol_digest=True
    )
    if existing is not None:
        return "Experiment 13", run_dir
    scenario = ("linear" if gamma == 0 and context["linear_equivalent"][seed]
                else "nonlinear" if gamma == 0.9 else None)
    if scenario:
        old_dir = (context["PROJECT_ROOT"] / "results" / "flower_nonlinear" / "runs" /
                   f"{scenario}_{model}_seed{seed}_r{context['ROUNDS']}_"
                   f"e{context['LOCAL_EPOCHS']}_g0.9")
        if context["_read_previous"](old_dir, scenario, 0.9, model, seed) is not None:
            return "Experiment 10", old_dir
    return None, run_dir


def current_status(folder: Path) -> str:
    metadata = folder / "execution.json"
    if not metadata.is_file():
        return "not_started" if not folder.exists() else "unknown"
    try:
        return str(json.loads(metadata.read_text(encoding="utf-8")).get("status", "unknown"))
    except (OSError, ValueError):
        return "invalid_metadata"


def inventory(context: dict) -> list[dict]:
    rows = []
    for gamma in context["GAMMAS"]:
        for seed in context["SEEDS"]:
            for model in context["MODELS"]:
                label, folder = cached(context, gamma, seed, model)
                status = "reusable" if label else current_status(folder)
                if label is None and status == "success":
                    status = "cache_incompatible"  # Never silently rerun finished runs
                rows.append({
                    "gamma": f"{gamma:.1f}", "seed": seed, "model": model,
                    "status": status, "source": label or "", "folder": str(folder)
                })
    return rows


def save_inventory(context: dict, rows: list[dict]) -> None:
    output = context["RESULTS_ROOT"] / "recovery_inventory.csv"
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    from collections import Counter
    counts = Counter(row["status"] for row in rows)
    print("Strict notebook-level cache audit:")
    for key, count in sorted(counts.items()):
        print(f"  {key}: {count}")
    print("Saved:", output)
    if "cache_incompatible" in counts:
        print("WARNING: A previously completed run failed the strict notebook cache check.")
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("audit", "single", "resume"), default="audit")
    parser.add_argument("--notebook", help="Explicit path to the existing Experiment 13 notebook")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if not (root / "pyproject.toml").is_file():
        print("Copy this script into the fl-redes-moveis project root.", file=sys.stderr)
        return 2
    notebook = locate_notebook(root, args.notebook)
    # Apply the environment configuration which previously worked on this PC.
    os.environ.setdefault("FLWR_HOME", str(Path(tempfile.gettempdir()) / "flwr-diagnostic"))
    os.environ.setdefault("FLWR_LOCAL_SUPERLINK_HTTP_API_PORT", "39191")
    os.environ.pop("FLWR_LOG_LEVEL", None)
    print("Using notebook:", notebook)
    print("Flower state directory:", os.environ["FLWR_HOME"])
    print("Flower local port:", os.environ["FLWR_LOCAL_SUPERLINK_HTTP_API_PORT"])
    context = stage(root, notebook)
    original = inventory(context)
    save_inventory(context, original)
    incompatible = [r for r in original if r["status"] == "cache_incompatible"]
    if incompatible:
        print("ABORT: completed outputs are not compatible with the current protocol.")
        print("Investigate these files before rerunning anything:")
        for r in incompatible[:10]:
            print(" ", r["folder"])
        return 3
    if args.mode == "audit":
        print("Audit only. No Flower runs started.")
        return 0
    if args.mode == "single":
        jobs = [TARGET]
    else:
        jobs = [(g, s, m) for g in context["GAMMAS"] for s in context["SEEDS"] for m in context["MODELS"]]
    failed = []
    for gamma, seed, model in jobs:
        label, folder = cached(context, gamma, seed, model)
        if label:
            print(f"SKIP cached {label}: gamma={gamma:g}, seed={seed}, model={model}")
            continue
        print(f"RUN missing: gamma={gamma:g}, seed={seed}, model={model}", flush=True)
        try:
            context["run_flower"](gamma, seed, model)
        except Exception as err:
            failed.append((gamma, seed, model, str(err)))
            print(f"FAILED: gamma={gamma:g}, seed={seed}, model={model}: {err}", flush=True)
            # Stop immediately so a persistent Flower/Ray issue cannot cause
            # a series of expensive incomplete runs.
            break
        finally:
            save_inventory(context, inventory(context))
    remaining = [r for r in inventory(context) if r["status"] != "reusable"]
    print("Remaining incomplete configurations:", len(remaining))
    if failed:
        print("STOPPED after first error. Inspect the failure log before another attempt.")
        return 1
    if not remaining:
        print("All Flower configurations are complete. Open Experiment 13 with PILOT=False")
        print("and execute its analysis cells; existing runs will be strictly reused.")
    elif args.mode == "single":
        print("Target run is complete. You may now use --mode resume for the remaining runs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

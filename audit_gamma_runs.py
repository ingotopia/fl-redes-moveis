"""Read-only audit for Experiment 13 runs. No training, cleanup or changes to prior runs.

Run from the fl-redes-moveis project root:
    python audit_gamma_runs.py

Writes only a new CSV summary to results/gamma_sensitivity/run_audit.csv.
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

SEEDS = (7, 42, 123, 202, 777)
MODELS = ("ridge", "mlp")
GAMMAS = tuple(i / 10 for i in range(11))
ROUNDS = 30
FAILED_NAME = "nonlinear_mlp_seed777_r30_e3_g0.6"


def project_root() -> Path:
    candidates = [Path.cwd(), *Path.cwd().parents, Path.home() / "fl-redes-moveis"]
    for folder in candidates:
        if (folder / "pyproject.toml").is_file() and (folder / "pytorchexample" / "task.py").is_file():
            return folder.resolve()
    raise FileNotFoundError("Run this script from the fl-redes-moveis directory.")


def inspect(folder: Path, gamma: float, seed: int, model: str, *, legacy: bool = False) -> tuple[bool, str, str]:
    if not folder.is_dir():
        return False, "not_started", ""
    meta_path = folder / "execution.json"
    history_path = folder / "validation_by_round.csv"
    model_path = folder / "global_model.npz"
    if not meta_path.is_file():
        return False, "missing_metadata", ""
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, "invalid_metadata", ""
    status = str(meta.get("status", "unknown"))
    if status != "success":
        return False, status, f"exit_code={meta.get('exit_code', 'unrecorded')}"
    expected_scenario = "linear" if legacy and gamma == 0 else "nonlinear"
    expected_gamma = 0.9 if legacy else gamma
    try:
        compatible = (
            meta.get("scenario") == expected_scenario
            and str(meta.get("model", "")).lower() == model
            and int(meta.get("seed", -1)) == seed
            and int(meta.get("rounds", -1)) == ROUNDS
            and int(meta.get("local_epochs", -1)) == 3
            and math.isclose(float(meta.get("gamma", -1)), expected_gamma, abs_tol=1e-9)
        )
    except (ValueError, TypeError):
        compatible = False
    if not compatible:
        return False, "incompatible_metadata", ""
    if not history_path.is_file() or not model_path.is_file():
        return False, "missing_output", ""
    try:
        with history_path.open(encoding="utf-8", newline="") as f:
            rd = csv.DictReader(f)
            if not {"round", "global_mae_integer", "global_rmse_integer"}.issubset(rd.fieldnames or []):
                return False, "invalid_csv_columns", ""
            records = list(rd)
        if (len(records) != ROUNDS or int(float(records[-1]["round"])) != ROUNDS
                or not all(math.isfinite(float(row[k])) for row in records
                           for k in ("global_mae_integer", "global_rmse_integer"))):
            return False, "invalid_csv_content", ""
        with zipfile.ZipFile(model_path, "r") as z:
            if z.testzip() or not any(x.endswith(".npy") for x in z.namelist()):
                return False, "invalid_npz", ""
    except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile, EOFError):
        return False, "invalid_artifacts", ""
    return True, "success", f"MAE={float(records[-1]['global_mae_integer']):.5f}"


def log_diagnostics(folder: Path) -> None:
    log_file = folder / "flower.log"
    print("\n=== FAILED RUN DIAGNOSTICS ===")
    print("Directory:", folder)
    if not log_file.is_file():
        print("flower.log not found")
        return
    log = log_file.read_text(encoding="utf-8", errors="replace")
    log = re.sub(r"\x1b\[[0-9;]*m", "", log)
    server = [s for s in log.splitlines() if "[SERVER]" in s]
    rounds = [s for s in log.splitlines() if "[ROUND " in s]
    errors = [s for s in log.splitlines() if any(k in s.lower() for k in ("traceback", "error", "failed", "exception"))]
    run_ids = re.findall(r"Successfully started run\s+(\d+)", log)
    print("Run ID(s):", run_ids[-3:] if run_ids else "not found")
    print("Flower round markers:", len(rounds))
    print("[SERVER] artifact/status lines:")
    print("\n".join(server[-12:]) if server else "none found")
    print("Possible error lines:")
    print("\n".join(errors[-12:]) if errors else "none found")
    print("Last 35 log lines:")
    print("\n".join(log.splitlines()[-35:]))


def main() -> int:
    root = project_root()
    runs = root / "results" / "gamma_sensitivity" / "runs"
    old_runs = root / "results" / "flower_nonlinear" / "runs"
    rows = []
    for gamma in GAMMAS:
        for seed in SEEDS:
            for model in MODELS:
                run_name = f"nonlinear_{model}_seed{seed}_r{ROUNDS}_e3_g{gamma:g}"
                folder = runs / run_name
                valid, status, detail = inspect(folder, gamma, seed, model)
                source = "experiment_13" if valid else "none"
                if not valid and gamma in (0.0, 0.9):
                    scenario = "linear" if gamma == 0.0 else "nonlinear"
                    legacy_folder = old_runs / f"{scenario}_{model}_seed{seed}_r{ROUNDS}_e3_g0.9"
                    legacy_valid, legacy_status, legacy_detail = inspect(legacy_folder, gamma, seed, model, legacy=True)
                    if legacy_valid:
                        valid, status, detail, source = legacy_valid, "success", legacy_detail, f"experiment_10_{scenario}"
                rows.append({"gamma": f"{gamma:.1f}", "seed": seed, "model": model,
                             "reusable_files": valid, "status": status,
                             "source": source, "note": detail,
                             "run_folder": str(folder)})
    counts = Counter("reusable" if r["reusable_files"] else r["status"] for r in rows)
    print("Project:", root)
    print("Planned gamma × seed × model configurations:", len(rows))
    print("Summary:")
    for key, val in sorted(counts.items()):
        print(f"  {key}: {val}")
    print("\nConfigurations without complete reusable files:")
    missing = [r for r in rows if not r["reusable_files"]]
    for row in missing[:120]:
        print(f"  gamma={row['gamma']} seed={row['seed']} model={row['model']}: {row['status']} {row['note']}")
    audit_path = root / "results" / "gamma_sensitivity" / "run_audit.csv"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print("\nAudit saved:", audit_path)
    log_diagnostics(runs / FAILED_NAME)
    print("\nIMPORTANT: reusable_files means the basic output files and metadata passed this audit.")
    print("The original notebook also checks the source protocol digest and full command.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

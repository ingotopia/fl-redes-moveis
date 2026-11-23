"""Read-only audit of the historical Flower runs (replaces audit_gamma_runs.py).

Checks, without training or modifying anything:

* notebooks 14b, 15b and 16: every warm-start update has five rounds, three
  sampled base stations, three results and zero failures per round, a
  successful exit, an intact checkpoint (SHA-256 recorded at execution time)
  and a warm start that descends from the expected upstream checkpoint;
* notebook 13 registry (110 configurations, including the reused Experiment 10
  runs): 30 rounds with three participants, complete validation history and a
  readable checkpoint.

Usage (from the project root)::

    uv run python scripts/audit_flower_runs.py            # all experiments
    uv run python scripts/audit_flower_runs.py --only 14b 15b 16

A CSV per experiment is written to results/stage1_audit/.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fl_downlink import config  # noqa: E402
from fl_downlink.audit import (  # noqa: E402
    ParticipationExpectation,
    audit_adaptation_chain,
    audit_fixed_run,
    stage_checkpoint_sha256,
)
from fl_downlink.checkpoints import expected_parameter_shapes, frozen_checkpoint, portable_results_path  # noqa: E402

SHAPES = {model: expected_parameter_shapes(model) for model in config.FEDERATED_MODELS}


def adaptation(label: str) -> list:
    scenario = {"14b": "gradual", "15b": "abrupt", "16": "stationary"}[label]
    experiment = config.ADAPTATION_EXPERIMENTS[scenario]
    if label == "16":
        source = config.ADAPTATION_EXPERIMENTS["abrupt"].root
        initial = {(s, m): stage_checkpoint_sha256(source, s, m, 2)
                   for s in config.DATASET_SEEDS for m in config.FEDERATED_MODELS}
    else:
        initial = {(s, m): frozen_checkpoint(s, m).sha256
                   for s in config.DATASET_SEEDS for m in config.FEDERATED_MODELS}
    return audit_adaptation_chain(experiment.root, seeds=config.DATASET_SEEDS, models=config.FEDERATED_MODELS,
                                  windows=experiment.update_windows, initial_sha256=initial,
                                  parameter_shapes=SHAPES)


def experiment_13() -> list:
    registry = config.RESULTS_ROOT / "gamma_sensitivity" / "full" / "flower_run_registry.csv"
    expected = ParticipationExpectation(rounds=30, participants=3, pool=3)
    audits = []
    with registry.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            folder = portable_results_path(row["folder"])
            meta = {"model": row["model"], "seed": int(row["seed"]), "rounds": 30, "local_epochs": 3}
            audits.append(audit_fixed_run(folder, expected, parameter_shapes=SHAPES[row["model"]],
                                          expected_metadata=meta))
    return audits


def write(label: str, audits: list) -> Path:
    destination = config.AUDIT_RESULTS / f"flower_audit_{label}.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = [audit.as_row(config.PROJECT_ROOT) for audit in audits]
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", choices=("13", "14b", "15b", "16"), default=None)
    args = parser.parse_args()
    labels = args.only or ["13", "14b", "15b", "16"]
    status = 0
    for label in labels:
        audits = experiment_13() if label == "13" else adaptation(label)
        valid = sum(audit.valid for audit in audits)
        warned = sum(bool(audit.warnings) for audit in audits)
        path = write(label, audits)
        print(f"Experiment {label}: {valid}/{len(audits)} valid; {warned} with runtime warnings -> {path.relative_to(config.PROJECT_ROOT)}")
        for audit in audits:
            if not audit.valid:
                status = 1
                print(f"  INVALID {audit.folder.relative_to(config.PROJECT_ROOT)}: {'; '.join(audit.issues)}")
    print("No training was started and no historical file was modified.")
    return status


if __name__ == "__main__":
    raise SystemExit(main())

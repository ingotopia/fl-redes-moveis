"""Reusable audits of Flower runs: participation, run integrity and checkpoint lineage.

The audit reads only artefacts written by earlier executions
(``execution.json``, ``flower.log``, ``global_model.npz``,
``validation_by_round.csv``); it never starts training or edits files.

Participation is judged against an explicit expectation. ``participants`` is
the number of clients the strategy is *meant* to sample in every round, so a
deliberate selection (for example two of three base stations in a future
hybrid architecture) is not reported as a failure, while a missing reply or a
reported failure is.
"""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from fl_downlink.checkpoints import CheckpointError, read_checkpoint_arrays, validate_shapes
from fl_downlink.provenance import sha256_file

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_ROUND = re.compile(r"\[ROUND (\d+)/(\d+)\]")
_DECLARED = re.compile(r"Number of rounds:\s*(\d+)")
_SAMPLED = re.compile(r"configure_(train|evaluate): Sampled (\d+) nodes \(out of (\d+)\)")
_RECEIVED = re.compile(r"aggregate_(train|evaluate): Received (\d+) results and (\d+) failures")
_RUN_ID = re.compile(r"Successfully started run (\d+)")
_FINISHED = re.compile(r"Strategy execution finished")
_ERROR = re.compile(r"^\s*ERROR\b|Traceback \(most recent call last\)|fatal exception", re.IGNORECASE)
#: Output of Ray's node manager process. On Windows its workers printed
#: "access violation" stack dumps while shutting down, even in runs whose every
#: round returned all results with zero failures; these are reported as
#: warnings, not participation failures.
_RAYLET = re.compile(r"^\(raylet\)")


@dataclass
class RoundParticipation:
    round: int
    train_sampled: int | None = None
    train_pool: int | None = None
    train_received: int | None = None
    train_failures: int | None = None
    evaluate_sampled: int | None = None
    evaluate_pool: int | None = None
    evaluate_received: int | None = None
    evaluate_failures: int | None = None


@dataclass
class FlowerLogSummary:
    run_ids: list[str] = field(default_factory=list)
    declared_rounds: int | None = None
    rounds: list[RoundParticipation] = field(default_factory=list)
    finished: bool = False
    error_lines: list[str] = field(default_factory=list)
    runtime_warnings: list[str] = field(default_factory=list)


def parse_flower_log(text: str) -> FlowerLogSummary:
    """Extract round-by-round sampling and aggregation records from a Flower log."""

    summary = FlowerLogSummary()
    current: RoundParticipation | None = None
    for raw in text.splitlines():
        line = _ANSI.sub("", raw)
        if match := _RUN_ID.search(line):
            summary.run_ids.append(match.group(1))
        if (match := _DECLARED.search(line)) and summary.declared_rounds is None:
            summary.declared_rounds = int(match.group(1))
        if match := _ROUND.search(line):
            current = RoundParticipation(round=int(match.group(1)))
            summary.rounds.append(current)
            continue
        if _FINISHED.search(line):
            summary.finished = True
        if _ERROR.search(line):
            target = summary.runtime_warnings if _RAYLET.search(line) else summary.error_lines
            target.append(line.strip()[:300])
        if current is None:
            continue
        if match := _SAMPLED.search(line):
            phase, sampled, pool = match.group(1), int(match.group(2)), int(match.group(3))
            setattr(current, f"{phase}_sampled", sampled)
            setattr(current, f"{phase}_pool", pool)
        elif match := _RECEIVED.search(line):
            phase, received, failures = match.group(1), int(match.group(2)), int(match.group(3))
            setattr(current, f"{phase}_received", received)
            setattr(current, f"{phase}_failures", failures)
    return summary


@dataclass(frozen=True)
class ParticipationExpectation:
    """What a valid run must show in its log."""

    rounds: int
    participants: int
    pool: int | None = None  # expected number of available nodes; ``None`` skips the check
    evaluate: bool = True


def audit_participation(summary: FlowerLogSummary, expected: ParticipationExpectation) -> list[str]:
    """Return problems found in a parsed log; an empty list means the run is valid."""

    issues: list[str] = []
    if summary.declared_rounds is not None and summary.declared_rounds != expected.rounds:
        issues.append(f"declared {summary.declared_rounds} rounds, expected {expected.rounds}")
    numbers = [record.round for record in summary.rounds]
    if numbers != list(range(1, expected.rounds + 1)):
        issues.append(f"round markers {numbers[:3]}...{numbers[-3:] if numbers else []} "
                      f"(n={len(numbers)}), expected 1..{expected.rounds}")
    phases = ("train", "evaluate") if expected.evaluate else ("train",)
    for record in summary.rounds:
        for phase in phases:
            sampled = getattr(record, f"{phase}_sampled")
            pool = getattr(record, f"{phase}_pool")
            received = getattr(record, f"{phase}_received")
            failures = getattr(record, f"{phase}_failures")
            if sampled is None or received is None or failures is None:
                issues.append(f"round {record.round}: incomplete {phase} records")
                continue
            if sampled != expected.participants:
                issues.append(f"round {record.round}: {phase} sampled {sampled}, expected {expected.participants}")
            if expected.pool is not None and pool != expected.pool:
                issues.append(f"round {record.round}: {phase} pool {pool}, expected {expected.pool}")
            if received != sampled:
                issues.append(f"round {record.round}: {phase} received {received} of {sampled} sampled")
            if failures:
                issues.append(f"round {record.round}: {phase} reported {failures} failures")
    if not summary.finished:
        issues.append("strategy completion marker not found")
    if summary.error_lines:
        issues.append(f"{len(summary.error_lines)} error line(s), first: {summary.error_lines[0]}")
    return issues


def _warnings(summary: FlowerLogSummary) -> list[str]:
    if not summary.runtime_warnings:
        return []
    return [f"{len(summary.runtime_warnings)} Ray raylet error line(s) after which every round still returned "
            f"all results (Windows worker teardown); first: {summary.runtime_warnings[0][:120]}"]


# ---------------------------------------------------------------------------
# Run folders
# ---------------------------------------------------------------------------


@dataclass
class RunAudit:
    folder: Path
    valid: bool
    issues: list[str]
    rounds_observed: int = 0
    warnings: list[str] = field(default_factory=list)
    output_sha256: str = ""
    initial_sha256: str = ""
    metadata: dict = field(default_factory=dict)

    def as_row(self, root: Path | None = None) -> dict[str, object]:
        folder = self.folder.relative_to(root).as_posix() if root else self.folder.as_posix()
        return {"folder": folder, "valid": self.valid, "rounds_observed": self.rounds_observed,
                "issues": "; ".join(self.issues), "warnings": "; ".join(self.warnings),
                "output_sha256": self.output_sha256, "initial_sha256": self.initial_sha256}


def _load_metadata(folder: Path, issues: list[str]) -> dict:
    path = folder / "execution.json"
    if not path.is_file():
        issues.append("execution.json missing")
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        issues.append(f"execution.json unreadable: {error}")
        return {}


def _checkpoint_issues(path: Path, shapes: Sequence[tuple[int, ...]] | None) -> list[str]:
    try:
        arrays = read_checkpoint_arrays(path)
        if shapes is not None:
            validate_shapes(arrays, shapes, path.name)
    except (CheckpointError, OSError, ValueError, EOFError) as error:
        return [f"checkpoint invalid: {error}"]
    return []


def audit_update_stage(folder: Path, expected: ParticipationExpectation, *,
                       parameter_shapes: Sequence[tuple[int, ...]] | None = None,
                       expected_initial_sha256: str | None = None,
                       expected_signature: Mapping[str, object] | None = None) -> RunAudit:
    """Audit one warm-start update stage (notebooks 14b, 15b and 16)."""

    issues: list[str] = []
    metadata = _load_metadata(folder, issues)
    signature = metadata.get("signature", {}) if isinstance(metadata.get("signature"), dict) else {}
    if metadata and metadata.get("status") != "success":
        issues.append(f"status={metadata.get('status')!r}")
    if metadata and metadata.get("exit_code") not in (0, None):
        issues.append(f"exit_code={metadata.get('exit_code')}")
    checkpoint = folder / "global_model.npz"
    output_sha = ""
    if not checkpoint.is_file():
        issues.append("global_model.npz missing")
    else:
        output_sha = sha256_file(checkpoint)
        if metadata.get("output_sha256") != output_sha:
            issues.append("output_sha256 does not match global_model.npz")
        issues.extend(_checkpoint_issues(checkpoint, parameter_shapes))
    if signature and int(signature.get("rounds", -1)) != expected.rounds:
        issues.append(f"signature rounds={signature.get('rounds')}, expected {expected.rounds}")
    if expected_initial_sha256 is not None and signature.get("initial_sha256") != expected_initial_sha256:
        issues.append("warm start does not descend from the expected upstream checkpoint")
    for key, value in (expected_signature or {}).items():
        if signature.get(key) != value:
            issues.append(f"signature[{key!r}]={signature.get(key)!r}, expected {value!r}")
    rounds_observed = 0
    warnings: list[str] = []
    log = folder / "flower.log"
    if not log.is_file():
        issues.append("flower.log missing")
    else:
        summary = parse_flower_log(log.read_text(encoding="utf-8", errors="replace"))
        rounds_observed = len(summary.rounds)
        issues.extend(audit_participation(summary, expected))
        warnings = _warnings(summary)
    return RunAudit(folder=folder, valid=not issues, issues=issues, rounds_observed=rounds_observed,
                    output_sha256=output_sha, initial_sha256=str(signature.get("initial_sha256", "")),
                    metadata=metadata, warnings=warnings)


def audit_fixed_run(folder: Path, expected: ParticipationExpectation, *,
                    parameter_shapes: Sequence[tuple[int, ...]] | None = None,
                    expected_metadata: Mapping[str, object] | None = None) -> RunAudit:
    """Audit one complete multi-round run (notebooks 06, 10 and 13)."""

    issues: list[str] = []
    metadata = _load_metadata(folder, issues)
    if metadata and metadata.get("status") != "success":
        issues.append(f"status={metadata.get('status')!r}")
    for key, value in (expected_metadata or {}).items():
        recorded = metadata.get(key)
        same = (math.isclose(float(recorded), float(value), abs_tol=1e-9)
                if isinstance(value, float) and recorded is not None else recorded == value)
        if not same:
            issues.append(f"metadata[{key!r}]={recorded!r}, expected {value!r}")
    history = folder / "validation_by_round.csv"
    if not history.is_file():
        issues.append("validation_by_round.csv missing")
    else:
        with history.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != expected.rounds or (rows and int(float(rows[-1]["round"])) != expected.rounds):
            issues.append(f"validation history has {len(rows)} rounds, expected {expected.rounds}")
        elif not all(math.isfinite(float(row["global_mae_integer"])) for row in rows):
            issues.append("non-finite validation metrics")
    checkpoint = folder / "global_model.npz"
    output_sha = sha256_file(checkpoint) if checkpoint.is_file() else ""
    if not output_sha:
        issues.append("global_model.npz missing")
    else:
        issues.extend(_checkpoint_issues(checkpoint, parameter_shapes))
    rounds_observed = 0
    warnings: list[str] = []
    log = folder / "flower.log"
    if log.is_file():
        summary = parse_flower_log(log.read_text(encoding="utf-8", errors="replace"))
        rounds_observed = len(summary.rounds)
        issues.extend(audit_participation(summary, expected))
        warnings = _warnings(summary)
    else:
        issues.append("flower.log missing")
    return RunAudit(folder=folder, valid=not issues, issues=issues, rounds_observed=rounds_observed,
                    output_sha256=output_sha, metadata=metadata, warnings=warnings)


# ---------------------------------------------------------------------------
# Adaptation chains (historical protocol: 5 rounds, 3 base stations)
# ---------------------------------------------------------------------------

UPDATE_EXPECTATION = ParticipationExpectation(rounds=5, participants=3, pool=3, evaluate=True)


def stage_folder(experiment_root: Path, seed: int, model: str, window: int) -> Path:
    return experiment_root / "runs" / f"seed_{seed}" / model / f"update_after_window_{window}"


def stage_checkpoint_sha256(experiment_root: Path, seed: int, model: str, window: int) -> str:
    """SHA-256 of the checkpoint produced by one update stage."""

    return sha256_file(stage_folder(experiment_root, seed, model, window) / "global_model.npz")


def audit_adaptation_chain(experiment_root: Path, *, seeds: Iterable[int], models: Iterable[str],
                           windows: Sequence[int], initial_sha256: Mapping[tuple[int, str], str],
                           expected: ParticipationExpectation = UPDATE_EXPECTATION,
                           parameter_shapes: Mapping[str, Sequence[tuple[int, ...]]] | None = None) -> list[RunAudit]:
    """Audit every canonical update stage and its warm-start lineage.

    ``initial_sha256[(seed, model)]`` is the checkpoint the first audited
    stage must start from. Later stages must start from the previous stage's
    output. ``*_previous_*`` folders (preserved failed attempts) are ignored.
    """

    audits: list[RunAudit] = []
    for seed in seeds:
        for model in models:
            upstream = initial_sha256[(seed, model)]
            for window in windows:
                folder = stage_folder(experiment_root, seed, model, window)
                result = audit_update_stage(
                    folder, expected,
                    parameter_shapes=(parameter_shapes or {}).get(model),
                    expected_initial_sha256=upstream,
                    expected_signature={"seed": seed, "model": model, "window": window},
                )
                audits.append(result)
                upstream = result.output_sha256 or "<missing>"
    return audits

"""Read-only diagnostics for Flower/Ray simulation failures on Windows.

Place beside pyproject.toml and run:
    python diagnose_flower_runtime.py

This script does not start training, modify checkpoints, delete caches,
stop processes, or alter the existing Flower configuration.
"""
from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

RUN_ID = "16786990427142614583"  # Failed isolated retry, November 17
EXPERIMENT = "nonlinear_mlp_seed777_r30_e3_g0.6"
MAX_LOG_BYTES = 5_000_000
PATTERN = re.compile(
    r"error|fatal|fail|exception|traceback|crash|out.of.memory|memoryerror|"
    r"access violation|winerror|raylet|killed|grpc|connection refused|"
    r"torch_python|dll|segmentation|cannot import|importerror|module.not.found",
    re.IGNORECASE,
)


def tail_lines(path: Path, limit: int = 70) -> list[str]:
    """Return a bounded, decoded tail without loading giant log files."""
    if not path.is_file():
        return ["(file not present)"]
    with path.open("rb") as file:
        file.seek(0, 2)
        size = file.tell()
        file.seek(max(0, size - MAX_LOG_BYTES))
        content = file.read()
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            text = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = content.decode("utf-8", errors="replace")
    return text.splitlines()[-limit:]


def matched_context(path: Path, max_hits: int = 24) -> list[str]:
    """Return a small selection of suspicious log lines with context."""
    if not path.is_file():
        return ["(file not present)"]
    lines = tail_lines(path, 1000)
    indices = [i for i, s in enumerate(lines) if PATTERN.search(s)]
    if not indices:
        return ["(no matching lines found in last 1000 lines)"]
    chosen = indices[-max_hits:]
    selected = set()
    for i in chosen:
        selected.update(range(max(0, i - 1), min(len(lines), i + 3)))
    return [f"{i + 1}: {lines[i][:900]}" for i in sorted(selected)]


def add_section(report: list[str], title: str, lines: list[str]) -> None:
    report.extend(["", "=" * 75, title, "=" * 75, *lines])


def describe_path(path: Path) -> str:
    if path.exists():
        try:
            stat = path.stat()
            changed = datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()
            return f"{path} | size={stat.st_size} | changed_utc={changed}"
        except OSError:
            return f"{path} | inaccessible metadata"
    return f"{path} | not found"


def main() -> None:
    root = Path(__file__).resolve().parent
    if not (root / "pyproject.toml").exists():
        raise SystemExit("Place the script in the project root (beside pyproject.toml).")
    flwr_home = Path(os.environ.get("FLWR_HOME", Path(tempfile.gettempdir()) / "flwr-diagnostic"))
    port = os.environ.get("FLWR_LOCAL_SUPERLINK_HTTP_API_PORT", "39191")
    output = root / "results" / "gamma_sensitivity" / "flower_failure_diagnostics.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    report = [
        "READ-ONLY FLOWER/RAY FAILURE DIAGNOSTICS",
        f"Collected: {datetime.now(timezone.utc).isoformat()}",
        f"Project: {root}",
        f"Python: {sys.executable}",
        f"FLWR_HOME assumed: {flwr_home}",
        f"Flower local port assumed: {port}",
        f"Run ID: {RUN_ID}",
    ]

    folder = root / "results" / "gamma_sensitivity" / "runs" / EXPERIMENT
    for filename in ("execution.json", "flower.log", "validation_by_round.csv", "global_model.npz"):
        path = folder / filename
        add_section(report, f"Run artifact: {filename}", [describe_path(path)])
        if filename == "execution.json" and path.is_file():
            add_section(report, "Execution metadata", tail_lines(path, 75))
        if filename == "flower.log" and path.is_file():
            add_section(report, "Flower log ending", tail_lines(path, 65))
            add_section(report, "Flower log suspicious lines", matched_context(path))

    previous = sorted(folder.parent.glob(EXPERIMENT + "_previous_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    add_section(report, "Preserved previous run folders", [str(p) for p in previous[:8]] or ["none"])

    for path in (
        flwr_home / "local-superlink" / "superlink.log",
    ):
        add_section(report, "SuperLink log", [describe_path(path), *matched_context(path)])

    env = os.environ.copy()
    env["FLWR_HOME"] = str(flwr_home)
    env["FLWR_LOCAL_SUPERLINK_HTTP_API_PORT"] = port
    cli = shutil.which("flwr")
    if cli:
        try:
            proc = subprocess.run([cli, "log", RUN_ID, "--show"], cwd=root,
                                  env=env, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=45)
            add_section(report, "Flower run logs via CLI", [f"Exit code: {proc.returncode}",
                                                          *(proc.stdout + "\n" + proc.stderr).splitlines()[-100:]])
        except (OSError, subprocess.TimeoutExpired) as error:
            add_section(report, "Flower run logs via CLI", [f"Command unavailable: {error}"])
    else:
        add_section(report, "Flower run logs via CLI", ["flwr command was not found in this shell environment"])

    ray_root = Path(tempfile.gettempdir()) / "ray"
    add_section(report, "Ray logs directory", [describe_path(ray_root)])
    if ray_root.exists():
        sessions = sorted([p for p in ray_root.glob("session_*") if p.is_dir()],
                          key=lambda p: p.stat().st_mtime, reverse=True)
        session = sessions[0] if sessions else None
        if session:
            add_section(report, "Most recent Ray session", [str(session)])
            logs = session / "logs"
            candidates = []
            if logs.is_dir():
                for pattern in ("raylet.err", "raylet.out", "gcs_server.err",
                                "dashboard_agent.log", "runtime_env_agent.log",
                                "worker-*.err", "python-core-worker-*.log"):
                    candidates.extend(p for p in logs.glob(pattern) if p.is_file())
            candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            for path in candidates[:10]:
                add_section(report, "Ray log: " + path.name,
                            [describe_path(path), *matched_context(path, max_hits=12)])
        else:
            add_section(report, "Ray sessions", ["No session_* directories found"])

    drive = Path(root.anchor)
    usage = shutil.disk_usage(drive)
    add_section(report, "Disk space", [f"Drive: {drive}",
                                        f"Free GiB: {usage.free / (1024 ** 3):.2f}",
                                        f"Total GiB: {usage.total / (1024 ** 3):.2f}"])
    output.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("Diagnostic report:", output)
    print("No Flower training started; no experiment outputs were modified.")
    print("Review the report for private paths or sensitive details before sharing.")


if __name__ == "__main__":
    main()

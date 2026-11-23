"""Verify that the frozen protocol and the historical artefacts are intact (read-only).

Checks:

1. the three source digests recorded by historical runs (notebook 13, 14b and
   15b) are reproduced from ``pyproject.toml`` and ``pytorchexample/``;
2. every file under ``results/``, ``pytorchexample/``, ``pyproject.toml`` and
   ``LICENSE`` matches ``provenance/historical_artefacts_sha256.csv``
   (new Stage I output folders are not part of that manifest);
3. the historical notebooks still contain exactly their original executable
   code and stored outputs (Markdown cells and ``#`` comments may differ).

Usage (from the project root)::

    python scripts/verify_provenance.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fl_downlink import provenance as pv  # noqa: E402


def main() -> int:
    status = 0
    report = pv.verify_protocol_freeze(ROOT)
    for row in report.as_rows():
        flag = "OK " if row["matches"] else "FAIL"
        print(f"[{flag}] {row['digest']}: {row['recomputed'][:16]}... ({row['detail']})")
    if not report.ok:
        status = 1
        print("A frozen file changed: historical notebooks 13/14b/15b would retrain on re-execution.")
    problems = pv.verify_manifest(ROOT, ROOT / "provenance" / "historical_artefacts_sha256.csv")
    with (ROOT / "provenance" / "historical_artefacts_sha256.csv").open(encoding="utf-8") as stream:
        total = sum(1 for _ in stream) - 1
    print(f"[{'OK ' if not problems else 'FAIL'}] historical artefacts: {total - len(problems)}/{total} unchanged")
    for problem in problems[:20]:
        print("   ", problem)
    status |= bool(problems)
    with (ROOT / "provenance" / "historical_notebooks.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    changed = [r["notebook"] for r in rows
               if pv.notebook_code_fingerprint(ROOT / r["notebook"]) != r["code_and_outputs_fingerprint"]]
    print(f"[{'OK ' if not changed else 'FAIL'}] historical notebooks: {len(rows) - len(changed)}/{len(rows)} "
          "with original code and outputs")
    for name in changed:
        print("   ", name)
    status |= bool(changed)
    return int(status)


if __name__ == "__main__":
    raise SystemExit(main())

"""The frozen protocol and every historical artefact are unchanged (read-only checks)."""

from __future__ import annotations

import csv

import pytest

from fl_downlink import provenance as pv

pytestmark = pytest.mark.integration


def test_recorded_protocol_digests_still_match(project_root):
    report = pv.verify_protocol_freeze(project_root)
    failures = [row for row in report.as_rows() if not row["matches"]]
    assert not failures, (
        "A frozen file changed. Historical notebooks 13/14b/15b would retrain on re-execution. "
        f"Restore pyproject.toml and pytorchexample/ from tag stage1-original: {failures}"
    )


def test_no_new_python_files_inside_the_frozen_package(project_root):
    import json

    recorded = json.loads((project_root / "provenance" / "protocol_digests.json").read_text())["frozen_files"]
    current = {p.relative_to(project_root).as_posix() for p in pv.frozen_files(project_root)}
    assert current == set(recorded), f"Unexpected change to the frozen file set: {current ^ set(recorded)}"


@pytest.mark.slow
def test_historical_artefacts_match_their_manifest(project_root):
    problems = pv.verify_manifest(project_root, project_root / "provenance" / "historical_artefacts_sha256.csv")
    assert not problems, problems[:20]


def test_historical_notebooks_keep_their_code_and_outputs(project_root):
    with (project_root / "provenance" / "historical_notebooks.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 20
    changed = [row["notebook"] for row in rows
               if pv.notebook_code_fingerprint(project_root / row["notebook"]) != row["code_and_outputs_fingerprint"]]
    assert not changed, f"Executable code or stored outputs changed in: {changed}"

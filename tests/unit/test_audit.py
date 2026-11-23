"""Flower participation audit on synthetic logs."""

from __future__ import annotations

import json

import numpy as np

from fl_downlink.audit import (
    ParticipationExpectation,
    audit_participation,
    audit_update_stage,
    parse_flower_log,
)
from fl_downlink.provenance import sha256_file


def make_log(rounds=5, sampled=3, pool=3, received=None, failures=0, finished=True, skip_round=None,
             extra="", evaluate=True):
    received = sampled if received is None else received
    lines = ["Successfully started run 123", "INFO :      \t├── Number of rounds: %d" % rounds]
    for r in range(1, rounds + 1):
        if r == skip_round:
            continue
        lines += [f"\x1b[92mINFO \x1b[0m:      [ROUND {r}/{rounds}]",
                  f"INFO :      configure_train: Sampled {sampled} nodes (out of {pool})",
                  f"INFO :      aggregate_train: Received {received} results and {failures} failures"]
        if evaluate:
            lines += [f"INFO :      configure_evaluate: Sampled {sampled} nodes (out of {pool})",
                      f"INFO :      aggregate_evaluate: Received {received} results and {failures} failures"]
    if finished:
        lines.append("INFO :      Strategy execution finished in 13.72s")
    lines.append(extra)
    return "\n".join(lines)


EXPECT = ParticipationExpectation(rounds=5, participants=3, pool=3)


def test_valid_log_passes():
    summary = parse_flower_log(make_log())
    assert summary.run_ids == ["123"] and summary.declared_rounds == 5 and len(summary.rounds) == 5
    assert audit_participation(summary, EXPECT) == []


def test_missing_round_failures_and_missing_replies_are_reported():
    assert audit_participation(parse_flower_log(make_log(skip_round=3)), EXPECT)
    assert any("failures" in issue for issue in audit_participation(parse_flower_log(make_log(failures=1)), EXPECT))
    assert any("received 2 of 3" in issue for issue in audit_participation(parse_flower_log(make_log(received=2)), EXPECT))
    assert any("completion" in issue for issue in audit_participation(parse_flower_log(make_log(finished=False)), EXPECT))


def test_error_lines_are_reported():
    issues = audit_participation(parse_flower_log(make_log(extra="Traceback (most recent call last):")), EXPECT)
    assert any("error line" in issue for issue in issues)


def test_raylet_teardown_dumps_are_warnings_not_failures():
    dump = "(raylet) Windows fatal exception: access violation"
    summary = parse_flower_log(make_log(extra=dump))
    assert audit_participation(summary, EXPECT) == []
    assert summary.runtime_warnings and not summary.error_lines


def test_intentional_client_selection_is_not_a_failure():
    """Hybrid architecture: two of three base stations sampled on purpose."""

    log = make_log(sampled=2, pool=3)
    hybrid = ParticipationExpectation(rounds=5, participants=2, pool=3)
    assert audit_participation(parse_flower_log(log), hybrid) == []
    # but the same log fails if three participants were expected
    assert audit_participation(parse_flower_log(log), EXPECT)


def test_stage_audit_checks_metadata_checkpoint_and_lineage(tmp_path):
    np.savez_compressed(tmp_path / "global_model.npz", np.zeros(5), np.zeros(1))
    output_sha = sha256_file(tmp_path / "global_model.npz")
    metadata = {"status": "success", "exit_code": 0, "output_sha256": output_sha,
                "signature": {"rounds": 5, "initial_sha256": "abc", "seed": 7, "model": "ridge", "window": 1}}
    (tmp_path / "execution.json").write_text(json.dumps(metadata))
    (tmp_path / "flower.log").write_text(make_log())
    good = audit_update_stage(tmp_path, EXPECT, parameter_shapes=[(5,), (1,)], expected_initial_sha256="abc",
                              expected_signature={"seed": 7, "model": "ridge", "window": 1})
    assert good.valid, good.issues
    wrong_parent = audit_update_stage(tmp_path, EXPECT, expected_initial_sha256="other")
    assert not wrong_parent.valid
    wrong_shape = audit_update_stage(tmp_path, EXPECT, parameter_shapes=[(4,), (1,)])
    assert not wrong_shape.valid
    metadata["output_sha256"] = "0" * 64
    (tmp_path / "execution.json").write_text(json.dumps(metadata))
    assert not audit_update_stage(tmp_path, EXPECT).valid

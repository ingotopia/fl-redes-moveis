"""Participation and lineage audits of the historical warm-start updates (14b, 15b, 16)."""

from __future__ import annotations

import pytest

from fl_downlink import config
from fl_downlink.audit import audit_adaptation_chain, stage_checkpoint_sha256
from fl_downlink.checkpoints import expected_parameter_shapes, frozen_checkpoint

pytestmark = pytest.mark.integration

SHAPES = {model: expected_parameter_shapes(model) for model in config.FEDERATED_MODELS}


def _initial(project_root, scenario):
    if scenario in ("gradual", "abrupt"):
        return {(s, m): frozen_checkpoint(s, m, project_root).sha256
                for s in config.DATASET_SEEDS for m in config.FEDERATED_MODELS}
    # Experiment 16 forks from the 15b checkpoint produced after window 2.
    abrupt = config.ADAPTATION_EXPERIMENTS["abrupt"].root
    return {(s, m): stage_checkpoint_sha256(abrupt, s, m, 2)
            for s in config.DATASET_SEEDS for m in config.FEDERATED_MODELS}


@pytest.mark.parametrize("scenario,expected", [("gradual", 40), ("abrupt", 40), ("stationary", 20)])
def test_every_update_had_five_rounds_three_clients_and_no_failures(project_root, scenario, expected):
    experiment = config.ADAPTATION_EXPERIMENTS[scenario]
    audits = audit_adaptation_chain(
        experiment.root, seeds=config.DATASET_SEEDS, models=config.FEDERATED_MODELS,
        windows=experiment.update_windows, initial_sha256=_initial(project_root, scenario),
        parameter_shapes=SHAPES,
    )
    assert len(audits) == expected
    invalid = {a.folder.relative_to(project_root).as_posix(): a.issues for a in audits if not a.valid}
    assert not invalid, invalid
    assert all(a.rounds_observed == 5 for a in audits)
    if scenario != "gradual":  # only 14b contains Windows-era runs
        assert not any(a.warnings for a in audits)

"""Integration checks on the exports of notebook 18 (``results/buffer_simulation``).

They read the stored files only: no simulation is re-run here.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from fl_downlink import config
from fl_downlink.provenance import sha256_file

pytestmark = pytest.mark.integration
DIRECTORY = config.BUFFER_RESULTS
RUN_KEY = ["seed", "bs_id", "rho_target", "buffer", "capacity", "source", "policy"]


@pytest.fixture(scope="module")
def manifest() -> dict:
    path = DIRECTORY / "manifest.json"
    if not path.is_file():
        pytest.skip("Notebook 18 has not been executed (no manifest.json).")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def runs(manifest) -> pd.DataFrame:
    return pd.read_csv(DIRECTORY / "run_summaries.csv")


def test_manifest_hashes_match_the_files(manifest):
    for name, info in manifest["files"].items():
        assert sha256_file(DIRECTORY / name) == info["sha256"], name


def test_the_forecast_file_used_by_the_interface_check_is_unchanged(manifest):
    path = config.MULTI_STEP_RESULTS / "optimiser_forecasts_abrupt.csv.gz"
    if not path.is_file():
        pytest.skip("Notebook 17 exports are absent.")
    assert sha256_file(path) == manifest["interface_check"]["forecast_file_sha256"]


def test_full_factorial_design_was_run(runs, manifest):
    expected = (len(config.DATASET_SEEDS) * len(config.STATION_IDS) * len(manifest["loads"])
                * len(manifest["buffer_ttis"]) * len(manifest["sources"]) * len(manifest["policies"]))
    assert len(runs) == expected == manifest["rows"]["run_summaries.csv"]
    assert not runs.duplicated(RUN_KEY).any()
    assert (runs.steps == manifest["intervals"]).all()


def test_every_run_respects_the_physical_constraints(runs):
    assert runs[["bounds_ok", "service_ok", "drops_ok"]].all().all()
    assert (runs.conservation_residual == 0).all()
    assert (runs.queue_time_identity_residual == 0).all()
    assert (runs.conservation_residual_max == 0).all()
    work_conserving = runs.policy != "static_equal_share"
    assert (runs.loc[work_conserving, "idle_with_backlog_ttis"] == 0).all()
    assert (runs.transmitted + runs.dropped + runs.packets_queued_at_end == runs.arrived).all()  # buffers start empty


def test_user_rows_add_up_to_their_runs(runs):
    users = pd.read_csv(DIRECTORY / "user_summaries.csv")
    totals = users.groupby(RUN_KEY)[["arrived", "transmitted", "dropped", "packets_queued_at_end"]].sum()
    # merge with suffixes: DataFrame.join(rsuffix=...) is deprecated since pandas 3.1.
    merged = runs.set_index(RUN_KEY)[totals.columns].merge(
        totals, how="left", left_index=True, right_index=True, suffixes=("", "_users"))
    for column in totals.columns:
        assert (merged[column] == merged[f"{column}_users"]).all(), column
    assert (users.max_queue <= users.buffer_capacity).all()


def test_recorded_checks_all_passed(manifest):
    for name in ("consistency_checks.csv", "interface_checks.csv"):
        assert pd.read_csv(DIRECTORY / name).passed.all(), name
    burst = pd.read_csv(DIRECTORY / "burst_overflow_low_load.csv")
    np.testing.assert_allclose(burst.packets_in_bursts_above_buffer_pct, burst.measured_drop_rate_pct, atol=1e-9)


def test_interface_record_follows_the_rolling_horizon_timing(manifest):
    epochs = pd.read_csv(DIRECTORY / "interface_check_epochs.csv")
    assert (epochs.arrival_tti == epochs.origin_tti + 1).all()
    for h in (1, 2, 3):
        assert (epochs[f"target_tti_h{h}"] == epochs.origin_tti + h).all()
    queue = epochs.sort_values(["bs_id", "user_id", "origin_tti"])
    for _, part in queue.groupby(["bs_id", "user_id"]):
        assert (part.queue_before.to_numpy()[1:] == part.queue_after.to_numpy()[:-1]).all()
        flow = part.queue_before - part.decision + part.arrivals_applied - part.dropped
        assert (flow == part.queue_after).all()
    check = manifest["interface_check"]
    assert epochs.origin_tti.min() == check["handover_epoch"] and epochs.origin_tti.max() == check["last_epoch"]

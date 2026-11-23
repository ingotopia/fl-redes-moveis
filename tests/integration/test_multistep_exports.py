"""Integration checks on the exports of notebook 17 (``results/multi_step_forecasting``).

They read the stored files only: no forecasting, no Flower and no PyTorch.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from fl_downlink import config
from fl_downlink import forecasting as fc
from fl_downlink.provenance import sha256_file

pytestmark = pytest.mark.integration
DIRECTORY = config.MULTI_STEP_RESULTS
N_USERS = len(config.STATION_IDS) * len(config.USER_IDS)
N_ORIGINS = config.LAST_FORECAST_ORIGIN - config.FIRST_FORECAST_ORIGIN + 1
KEY = ["seed", "bs_id", "user_id", "model", "origin_tti", "horizon"]


@pytest.fixture(scope="module")
def manifest() -> dict:
    path = DIRECTORY / "manifest.json"
    if not path.is_file():
        pytest.skip("Notebook 17 has not been executed (no manifest.json).")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def forecasts(manifest) -> dict[str, pd.DataFrame]:
    return {scenario: pd.read_csv(DIRECTORY / f"optimiser_forecasts_{scenario}.csv.gz")
            for scenario in config.SCENARIOS}


def test_manifest_hashes_match_the_files(manifest):
    assert manifest["test_targets_accessed"] is False
    for name, info in manifest["files"].items():
        assert sha256_file(DIRECTORY / name) == info["sha256"], name


@pytest.mark.parametrize("scenario", config.SCENARIOS)
def test_optimiser_files_contain_forecasts_only(forecasts, manifest, scenario):
    frame = forecasts[scenario]
    assert list(frame.columns) == list(fc.OPTIMISER_COLUMNS)
    assert not [c for c in frame.columns if "observed" in c or "arrival" in c]
    fc.ForecastProvider(frame)  # accepted by the optimiser interface
    expected = len(config.DATASET_SEEDS) * N_USERS * N_ORIGINS * config.FORECAST_HORIZON * len(fc.STANDARD_SPECS)
    assert len(frame) == expected == manifest["rows"][f"optimiser_forecasts_{scenario}.csv.gz"]
    assert (frame["scenario"] == scenario).all()
    assert not frame.duplicated(KEY).any()


@pytest.mark.parametrize("scenario", config.SCENARIOS)
def test_temporal_rules_hold_in_the_exports(forecasts, scenario):
    frame = forecasts[scenario]
    assert (frame.target_tti == frame.origin_tti + frame.horizon).all()
    assert frame.origin_tti.between(config.FIRST_FORECAST_ORIGIN, config.LAST_FORECAST_ORIGIN).all()
    assert frame.target_tti.max() <= config.VALIDATION_END_TTI
    assert (frame.checkpoint_cutoff_tti <= frame.origin_tti).all()
    assert (frame.forecast_count == fc.to_counts(frame.forecast.to_numpy())).all()
    same_checkpoint = frame.groupby(KEY[:-1]).checkpoint_id.nunique()
    assert (same_checkpoint == 1).all(), "all horizons of an origin must use the same checkpoint"
    updated = frame[frame.model.str.endswith("_updated")]
    assert set(updated.checkpoint_cutoff_tti.unique()) == {config.window_cutoff_tti(w) for w in range(5)}


def test_evaluation_table_joins_realised_arrivals_without_loss(forecasts):
    table = fc.load_evaluation_table("abrupt")
    assert len(table) == len(forecasts["abrupt"])
    assert table.observed_arrivals.notna().all()
    with pytest.raises(fc.LeakageError):
        fc.ForecastProvider(table)


def test_stored_metrics_match_a_recomputation_from_the_exports(manifest):
    metrics = pd.read_csv(DIRECTORY / "metrics_by_horizon.csv")
    table = fc.load_evaluation_table("abrupt")
    for model, horizon in (("mlp_fedavg_updated", 3), ("ingarch_linear_frozen", 1), ("historical_mean", 2)):
        part = table[(table.model == model) & (table.horizon == horizon)]
        row = metrics[(metrics.scenario == "abrupt") & (metrics.model == model) & (metrics.horizon == horizon)]
        mae = (part.forecast_count - part.observed_arrivals).abs().mean()
        bias = (part.forecast - part.observed_arrivals).mean()
        assert mae == pytest.approx(float(row.mae_integer.iloc[0]), abs=1e-12)
        assert bias == pytest.approx(float(row.bias_continuous.iloc[0]), abs=1e-12)


def test_recorded_checks_all_passed(manifest):
    assert pd.read_csv(DIRECTORY / "temporal_checks.csv").passed.all()
    consistency = pd.read_csv(DIRECTORY / "h1_consistency.csv")
    assert int(consistency.mismatches.sum()) == 0 and int(consistency.compared.sum()) > 0

"""Metrics (including the global RMSE rule) and FedAvg weighting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fl_downlink.aggregation import fedavg
from fl_downlink.metrics import (
    flower_weighted_mean,
    global_rmse_from_mse,
    point_metrics,
    pooled_metrics,
    seed_level_interval,
    validate_counts,
)
from pytorchexample.metrics import calculate_metrics


def test_point_metrics_match_definitions():
    observed = np.array([0, 2, 4, 1])
    forecast = np.array([1.0, 2.0, 2.0, 3.0])
    m = point_metrics(observed, forecast)
    assert m["mae"] == pytest.approx(1.25)
    assert m["mse"] == pytest.approx((1 + 0 + 4 + 4) / 4)
    assert m["rmse"] == pytest.approx(np.sqrt(9 / 4))
    assert m["bias"] == pytest.approx((1 + 0 - 2 + 2) / 4)


def test_point_metrics_agree_with_frozen_flower_metrics():
    rng = np.random.default_rng(0)
    y = rng.poisson(3, 500)
    mean = y + rng.normal(0, 1, 500)
    counts = np.maximum(0, np.rint(mean)).astype(np.int64)
    frozen = calculate_metrics(y, mean, counts)
    assert frozen["mae-integer"] == pytest.approx(point_metrics(y, counts)["mae"])
    assert frozen["mse-continuous"] == pytest.approx(point_metrics(y, mean)["mse"])
    assert frozen["bias-continuous"] == pytest.approx(point_metrics(y, mean)["bias"])


def test_global_rmse_uses_pooled_squared_error_not_mean_of_rmses():
    rng = np.random.default_rng(1)
    groups = [rng.normal(0, s, n) for s, n in ((0.5, 100), (2.0, 400), (1.0, 50))]
    mses = [np.mean(g ** 2) for g in groups]
    counts = [g.size for g in groups]
    pooled = np.sqrt(np.mean(np.concatenate(groups) ** 2))
    assert global_rmse_from_mse(mses, counts) == pytest.approx(pooled)
    assert np.mean(np.sqrt(mses)) != pytest.approx(pooled, rel=1e-3)


def test_server_app_rmse_rule_matches_pooled_rmse():
    # server_app.py: sqrt(Flower's num-examples-weighted mean of client MSEs)
    rng = np.random.default_rng(2)
    clients = [(rng.poisson(lam, n), rng.poisson(lam, n)) for lam, n in ((1.0, 2250), (4.0, 2250), (7.0, 2250))]
    mses = [np.mean((p - y) ** 2.0) for y, p in clients]
    weighted = flower_weighted_mean(mses, [len(y) for y, _ in clients])
    pooled = np.mean(np.concatenate([(p - y) ** 2.0 for y, p in clients]))
    assert np.sqrt(weighted) == pytest.approx(np.sqrt(pooled))


def test_pooled_metrics_by_group():
    frame = pd.DataFrame({"g": ["a", "a", "b"], "y": [1, 3, 0], "f": [2.0, 3.0, 2.0]})
    out = pooled_metrics(frame, ["g"], "y", "f").set_index("g")
    assert out.loc["a", "n"] == 2 and out.loc["a", "mae"] == pytest.approx(0.5)
    assert out.loc["b", "rmse"] == pytest.approx(2.0) and out.loc["b", "bias"] == pytest.approx(2.0)


def test_validate_counts_rejects_fractional_or_negative_values():
    validate_counts([0, 1, 2])
    with pytest.raises(ValueError):
        validate_counts([0.5, 1])
    with pytest.raises(ValueError):
        validate_counts([-1, 1])


def test_seed_level_interval():
    out = seed_level_interval([1.0, 2.0, 3.0, 4.0, 5.0])
    assert out["mean"] == 3.0 and out["n"] == 5
    assert out["ci_low"] < 3.0 < out["ci_high"]
    assert out["ci_high"] - 3.0 == pytest.approx(2.776445 * np.std([1, 2, 3, 4, 5], ddof=1) / np.sqrt(5), rel=1e-5)


def test_fedavg_weights_by_number_of_examples():
    a = [np.array([1.0, 1.0]), np.array([0.0])]
    b = [np.array([3.0, 5.0]), np.array([2.0])]
    out = fedavg([a, b], [1, 3])
    np.testing.assert_allclose(out[0], [2.5, 4.0])
    np.testing.assert_allclose(out[1], [1.5])


def test_fedavg_with_equal_weights_is_the_arithmetic_mean_and_keeps_dtype():
    clients = [[np.full((2, 2), v, dtype=np.float32)] for v in (1.0, 2.0, 6.0)]
    out = fedavg(clients, [10_485] * 3)
    assert out[0].dtype == np.float32
    np.testing.assert_allclose(out[0], np.full((2, 2), 3.0))


def test_fedavg_rejects_mismatched_structures():
    with pytest.raises(ValueError):
        fedavg([[np.zeros(2)], [np.zeros(3)]], [1, 1])
    with pytest.raises(ValueError):
        fedavg([[np.zeros(2)]], [0])

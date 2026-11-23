"""Recursive multi-step forecasting, INGARCH multi-step means and leakage guards."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fl_downlink import forecasting as fc
from fl_downlink.checkpoints import AvailabilityError, CheckpointRecord, CheckpointSchedule
from fl_downlink.series import UserTrajectory


class LinearAR:
    """Toy window model: weighted sum of lags plus intercept."""

    def __init__(self, weights, intercept):
        self.weights = np.asarray(weights, float)
        self.intercept = float(intercept)
        self.calls = []

    def predict_mean(self, X):
        X = np.asarray(X, float)
        if np.any(X < 0):
            raise ValueError("negative input")
        self.calls.append(X.copy())
        return X @ self.weights + self.intercept


def trajectory(counts, scenario="stationary"):
    return UserTrajectory(scenario, 7, "BS1", 1, np.asarray(counts, dtype=np.int64))


def test_recursive_strategy_feeds_back_forecasts_as_newest_lag():
    model = LinearAR([0.0, 0.0, 0.5, 0.25, 0.25], 1.0)
    windows = np.array([[0, 0, 4, 8, 2]], float)
    result = fc.recursive_window_forecast(model, windows, 3)
    f1 = 0.5 * 4 + 0.25 * 8 + 0.25 * 2 + 1.0
    f2 = 0.5 * 8 + 0.25 * 2 + 0.25 * f1 + 1.0
    f3 = 0.5 * 2 + 0.25 * f1 + 0.25 * f2 + 1.0
    np.testing.assert_allclose(result.forecasts, [[f1, f2, f3]])
    np.testing.assert_allclose(model.calls[1][0], [0, 4, 8, 2, f1])


def test_horizon_one_equals_the_one_step_model_output():
    model = LinearAR([0.1, 0.2, 0.3, 0.2, 0.1], 0.5)
    windows = np.random.default_rng(0).integers(0, 9, size=(50, 5)).astype(float)
    result = fc.recursive_window_forecast(model, windows, 3)
    np.testing.assert_allclose(result.forecasts[:, 0], windows @ model.weights + 0.5)


def test_negative_forecasts_are_reported_raw_but_clipped_in_the_feedback():
    model = LinearAR([0, 0, 0, 0, 1.0], -3.0)
    result = fc.recursive_window_forecast(model, np.array([[0, 0, 0, 0, 1.0]]), 3)
    np.testing.assert_allclose(result.forecasts, [[-2.0, -3.0, -3.0]])
    assert result.negative_feedback == 2
    np.testing.assert_array_equal(fc.to_counts(result.forecasts), [[0, 0, 0]])


def test_rounding_is_half_to_even_like_predict_counts():
    np.testing.assert_array_equal(fc.to_counts(np.array([0.5, 1.5, 2.5, -0.4, 2.51])), [0, 2, 2, 0, 3])


def test_window_forecasts_do_not_depend_on_future_arrivals():
    rng = np.random.default_rng(3)
    counts = rng.poisson(3, 4250)
    model = LinearAR([0.1, 0.1, 0.2, 0.2, 0.3], 0.4)
    schedule = CheckpointSchedule([CheckpointRecord("c", Path("c"), "0", 3500, "ridge", 7, "t", "frozen")])

    def forecast(traj, origins):
        return fc.window_model_forecasts(traj, schedule, origins, 3, lambda record: model, 5)[0]

    origins = np.array([3500, 3600, 4000, 4247])
    assert fc.verify_no_lookahead(forecast, trajectory(counts), origins) == 4
    altered = counts.copy()
    altered[3601:] += 50  # change every arrival after origin 3601
    np.testing.assert_allclose(forecast(trajectory(counts), np.array([3600, 3601])),
                               forecast(trajectory(altered), np.array([3600, 3601])))


class BatchSensitiveAR(LinearAR):
    """Causal model whose float output depends slightly on the batch size, like float32 BLAS kernels."""

    def predict_mean(self, X):
        return super().predict_mean(X) + 1e-7 * (np.asarray(X).shape[0] > 1)


def test_lookahead_check_is_not_confused_by_batch_size_effects():
    counts = np.random.default_rng(5).poisson(3, 4250)
    model = BatchSensitiveAR([0.1, 0.1, 0.2, 0.2, 0.3], 0.4)
    schedule = CheckpointSchedule([CheckpointRecord("c", Path("c"), "0", 3500, "mlp", 7, "t", "frozen")])

    def forecast(traj, origins):
        return fc.window_model_forecasts(traj, schedule, origins, 3, lambda record: model, 5)[0]

    assert fc.verify_no_lookahead(forecast, trajectory(counts), np.array([3519, 3600, 4247])) == 3


def test_lookahead_check_detects_a_forecaster_that_reads_future_arrivals():
    counts = np.random.default_rng(6).poisson(3, 4250)

    def leaking(traj, origins):  # uses the whole stored trajectory, including arrivals after the origin
        return np.full((np.asarray(origins).size, 3), traj.counts.mean())

    with pytest.raises(fc.LeakageError):
        fc.verify_no_lookahead(leaking, trajectory(counts), np.array([3600]))


def test_recursion_fixed_point_of_a_linear_window_model():
    model = LinearAR([0.1, 0.1, 0.2, 0.2, 0.3], 0.4)  # sum of weights 0.9 -> level 0.4 / 0.1 = 4
    for start in (0.0, 1.0, 9.0):
        assert fc.recursion_fixed_point(model, 5, start=start) == pytest.approx(4.0, abs=1e-7)
    long_run = fc.recursive_window_forecast(model, np.array([[1.0, 2.0, 1.0, 2.0, 1.0]]), 400).forecasts[0, -1]
    assert long_run == pytest.approx(4.0, abs=1e-6)


def test_recursion_fixed_point_returns_nan_without_convergence():
    explosive = LinearAR([0.3] * 5, 1.0)  # sum of weights 1.5
    assert np.isnan(fc.recursion_fixed_point(explosive, 5, start=1.0, max_iter=100))


def test_updated_checkpoint_is_not_used_before_its_cutoff():
    counts = np.ones(4250, dtype=np.int64)
    early, late = LinearAR([0] * 5, 1.0), LinearAR([0] * 5, 2.0)
    schedule = CheckpointSchedule([
        CheckpointRecord("initial", Path("a"), "0", 3500, "mlp", 7, "t", "frozen"),
        CheckpointRecord("after_w1", Path("b"), "0", 3650, "mlp", 7, "t", "updated"),
    ])
    models = {"initial": early, "after_w1": late}
    origins = np.array([3500, 3649, 3650, 4000])
    forecasts, index, _ = fc.window_model_forecasts(trajectory(counts), schedule, origins, 3,
                                                    lambda r: models[r.checkpoint_id], 5)
    np.testing.assert_allclose(forecasts[:, 0], [1.0, 1.0, 2.0, 2.0])
    with pytest.raises(AvailabilityError):
        fc.window_model_forecasts(trajectory(counts), schedule, np.array([3499]), 3,
                                  lambda r: models[r.checkpoint_id], 5)


def test_origin_range_excludes_test_targets_and_pre_training_origins():
    origins = fc.forecast_origins()
    assert origins[0] == 3500 and origins[-1] == 4247 and (origins + 3).max() == 4250
    with pytest.raises(fc.LeakageError):
        fc.forecast_origins(last=4248)
    with pytest.raises(fc.LeakageError):
        fc.forecast_origins(first=3499)


def test_ingarch_mean_recursion_and_one_step_intensity():
    params = fc.IngarchParameters(0.8, 0.3, 0.5)
    counts = np.array([2, 5, 1, 4], dtype=np.int64)
    lam = fc.ingarch_intensities(counts, params)
    expected = [4.0]
    for y in counts:
        expected.append(0.8 + 0.3 * y + 0.5 * expected[-1])
    np.testing.assert_allclose(lam, expected)
    means = fc.ingarch_mean_forecasts(lam[[2, 4]], params, 3)
    np.testing.assert_allclose(means[:, 1], 0.8 + 0.8 * lam[[2, 4]])
    np.testing.assert_allclose(means[:, 2], 0.8 + 0.8 * means[:, 1])


@pytest.mark.parametrize("gamma", [0.0, 1.0])
def test_ingarch_multi_step_mean_matches_monte_carlo(gamma):
    """E[A(t+h) | F_t] = m_h holds for the linear and the mean-preserving nonlinear recursion."""

    params = fc.IngarchParameters(0.8, 0.3, 0.5, gamma)
    rng = np.random.default_rng(11)
    lam1 = 6.0
    n = 400_000
    y1 = rng.poisson(lam1, n)
    lam2 = 0.8 + 0.3 * ((1 - gamma) * y1 + gamma * y1 ** 2 / (lam1 + 1)) + 0.5 * lam1
    y2 = rng.poisson(lam2)
    lam3 = 0.8 + 0.3 * ((1 - gamma) * y2 + gamma * y2 ** 2 / (lam2 + 1)) + 0.5 * lam2
    y3 = rng.poisson(lam3)
    exact = fc.ingarch_mean_forecasts(np.array([lam1]), params, 3)[0]
    simulated = [y1.mean(), y2.mean(), y3.mean()]
    np.testing.assert_allclose(simulated, exact, atol=0.03)
    if gamma:
        plug_in = 0.8 + 0.3 * (lam1 ** 2 / (lam1 + 1)) + 0.5 * lam1
        assert abs(plug_in - exact[1]) > 0.1  # plug-in would be biased


def test_forecast_table_export_and_optimiser_view():
    counts = np.arange(4250) % 7
    traj = trajectory(counts)
    origins = np.array([3500, 3501])
    forecasts = np.array([[1.4, 2.5, -0.2], [0.6, 1.5, 3.49]])
    table = fc.forecast_table(traj, "toy", origins, forecasts, ["c1", "c1"], [3500, 3500])
    assert list(table.columns) == list(fc.OPTIMISER_COLUMNS)
    np.testing.assert_array_equal(table["target_tti"], [3501, 3502, 3503, 3502, 3503, 3504])
    np.testing.assert_array_equal(table["forecast_count"], [1, 2, 0, 1, 2, 3])
    evaluation = fc.attach_observed(table, {traj.key: traj})
    np.testing.assert_array_equal(evaluation["observed_arrivals"], counts[table["target_tti"] - 1])
    view = fc.optimiser_view(evaluation)
    assert "observed_arrivals" not in view.columns
    with pytest.raises(fc.LeakageError):
        fc.ForecastProvider(evaluation)
    provider = fc.ForecastProvider(view)
    assert provider.horizon == 3


def test_forecast_provider_returns_only_the_requested_origin():
    frames = []
    for user in (1, 2, 3):
        traj = UserTrajectory("stationary", 7, "BS1", user, np.ones(4250, dtype=np.int64))
        origins = np.array([3600, 3601])
        frames.append(fc.forecast_table(traj, "m", origins, np.full((2, 3), float(user)) + origins[:, None] / 1e4,
                                        ["c"] * 2, [3500] * 2))
    provider = fc.ForecastProvider(pd.concat(frames, ignore_index=True))
    block = provider.forecasts_at(3601, scenario="stationary", seed=7, model="m", bs_id="BS1")
    assert block.target_ttis == (3602, 3603, 3604) and block.mean.shape == (3, 3)
    np.testing.assert_allclose(block.mean[:, 0], [1.3601, 2.3601, 3.3601])
    with pytest.raises(KeyError):
        provider.forecasts_at(3602, scenario="stationary", seed=7, model="m", bs_id="BS1")


def test_validation_rejects_inconsistent_tables():
    traj = trajectory(np.ones(4250))
    table = fc.forecast_table(traj, "m", np.array([3600]), np.ones((1, 3)), ["c"], [3700])
    with pytest.raises(fc.LeakageError):
        fc.validate_forecast_frame(table)
    table = fc.forecast_table(traj, "m", np.array([3600]), np.ones((1, 3)), ["c"], [3500])
    table.loc[0, "target_tti"] = 9999
    with pytest.raises(ValueError):
        fc.validate_forecast_frame(table)


def test_trajectory_guards():
    with pytest.raises(ValueError):
        UserTrajectory("stationary", 7, "BS1", 1, np.ones(4251, dtype=np.int64))  # would reach test data
    traj = trajectory(np.arange(4250) % 5)
    np.testing.assert_array_equal(traj.windows(np.array([5]), 5)[0], [0, 1, 2, 3, 4])
    assert traj.truncated(3600).last_tti == 3600
    with pytest.raises(ValueError):
        traj.at(np.array([4251]))
    assert not traj.counts.flags.writeable

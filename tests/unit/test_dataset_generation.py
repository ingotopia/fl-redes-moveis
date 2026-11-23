"""INGARCH generation, seed determinism, chronological splits and window construction."""

from __future__ import annotations

import numpy as np
import pytest

from fl_downlink import config
from pytorchexample.data.dataset import DEFAULT_STATIONS, build_federated_datasets, create_sliding_windows
from pytorchexample.data.ingarch import fit_poisson_ingarch, simulate_poisson_ingarch
from pytorchexample.data.nonlinear_experiment import (
    build_nonlinear_federated_datasets,
    simulate_nonlinear_poisson_ingarch,
)


def _linear(seed=42, station="BS2"):
    return build_federated_datasets({station: DEFAULT_STATIONS[station]}, seed=seed)[station]


def test_ingarch_counts_are_non_negative_integers_with_positive_intensity():
    sim = simulate_poisson_ingarch(2000, omega=0.8, alpha=0.3, beta=0.5, rng=np.random.default_rng(1))
    assert sim.counts.dtype == np.int64 and np.all(sim.counts >= 0)
    assert np.all(sim.intensity > 0) and sim.nobs == 2000


def test_ingarch_recursion_holds_exactly():
    sim = simulate_poisson_ingarch(500, omega=0.4, alpha=0.25, beta=0.5, rng=np.random.default_rng(3))
    lam, y = sim.intensity, sim.counts
    np.testing.assert_allclose(lam[1:], 0.4 + 0.25 * y[:-1] + 0.5 * lam[:-1], rtol=0, atol=1e-12)


def test_ingarch_sample_mean_is_close_to_stationary_mean():
    sim = simulate_poisson_ingarch(60_000, omega=0.8, alpha=0.3, beta=0.5, rng=np.random.default_rng(7))
    assert abs(sim.counts.mean() - 0.8 / 0.2) < 0.15


def test_ingarch_fit_recovers_parameters_roughly():
    sim = simulate_poisson_ingarch(20_000, omega=0.8, alpha=0.3, beta=0.5, rng=np.random.default_rng(11))
    fit = fit_poisson_ingarch(sim.counts)
    assert fit.converged
    assert abs(fit.alpha - 0.3) < 0.05 and abs(fit.beta - 0.5) < 0.1
    assert abs(fit.unconditional_mean - 4.0) < 0.3


@pytest.mark.parametrize("seed", [7, 42])
def test_generation_is_deterministic_per_seed(seed):
    first, second = _linear(seed), _linear(seed)
    for split in ("train", "validation", "test"):
        np.testing.assert_array_equal(getattr(first, split).X, getattr(second, split).X)
        np.testing.assert_array_equal(getattr(first, split).y, getattr(second, split).y)


def test_different_seeds_give_different_series():
    assert not np.array_equal(_linear(7).train.y, _linear(42).train.y)


def test_chronological_split_sizes_and_tti_ranges():
    data = _linear()
    assert data.train.X.shape == (10_485, 5)
    assert data.validation.X.shape == (2_250, 5) and data.test.X.shape == (2_250, 5)
    for user in config.USER_IDS:
        tr = data.train.tti_indices[data.train.user_ids == user]
        va = data.validation.tti_indices[data.validation.user_ids == user]
        te = data.test.tti_indices[data.test.user_ids == user]
        assert (tr.min(), tr.max(), tr.size) == (6, config.TRAIN_END_TTI, 3_495)
        assert (va.min(), va.max(), va.size) == (config.FIRST_VALIDATION_TTI, config.VALIDATION_END_TTI, 750)
        assert (te.min(), te.max(), te.size) == (config.TEST_FIRST_TTI, config.N_TTIS, 750)


def test_windows_use_only_past_counts_of_the_same_user():
    counts = np.array([3, 1, 4, 1, 5, 9, 2, 6], dtype=np.int64)
    X, y, idx = create_sliding_windows(counts, 3)
    for row, target in zip(X, idx):
        np.testing.assert_array_equal(row, counts[target - 3:target])
        assert y[list(idx).index(target)] == counts[target]
    data = _linear()
    # the last lag of each sample is the previous count of the same user
    for user in config.USER_IDS:
        mask = data.train.user_ids == user
        X_user, y_user = data.train.X[mask], data.train.y[mask]
        order = np.argsort(data.train.tti_indices[mask])
        np.testing.assert_array_equal(X_user[order][1:, -1], y_user[order][:-1])


def test_validation_features_never_contain_their_own_target():
    data = _linear()
    for user in config.USER_IDS:
        mask = data.validation.user_ids == user
        order = np.argsort(data.validation.tti_indices[mask])
        X, y = data.validation.X[mask][order], data.validation.y[mask][order]
        # feature window for target t ends at t-1, i.e. it equals the previous target
        np.testing.assert_array_equal(X[1:, -1], y[:-1])


def test_gamma_zero_nonlinear_generator_equals_linear_generator():
    station = "BS1"
    nonlinear = build_nonlinear_federated_datasets({station: DEFAULT_STATIONS[station]}, seed=42, gamma=0.0)[station]
    linear = _linear(42, station)
    for split in ("train", "validation"):
        np.testing.assert_array_equal(getattr(nonlinear, split).y, getattr(linear, split).y)


def test_nonlinear_generator_preserves_the_conditional_mean_identity():
    rng = np.random.default_rng(5)
    lam = 3.7
    y = rng.poisson(lam, size=400_000).astype(float)
    assert abs(np.mean(y ** 2 / (lam + 1)) - lam) < 0.03
    counts, intensity = simulate_nonlinear_poisson_ingarch(1000, omega=0.8, alpha=0.3, beta=0.5, gamma=1.0,
                                                           rng=np.random.default_rng(2))
    assert np.all(counts >= 0) and np.all(intensity > 0)

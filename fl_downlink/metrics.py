"""Pooled forecast metrics, Flower-equivalent aggregation and seed-level summaries.

Global RMSE
-----------
A global RMSE must come from the pooled squared error,

.. math:: \\mathrm{RMSE} = \\sqrt{\\frac{\\sum_k N_k\\,\\mathrm{MSE}_k}{\\sum_k N_k}},

never from the arithmetic mean of local RMSEs. ``server_app.py`` follows this
rule (it takes the square root of the Flower-aggregated MSE); the helpers below
do the same for any grouping.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats


def validate_counts(values, name: str = "counts") -> np.ndarray:
    """Return a 1-D int64 array after checking finite, non-negative integer values.

    This also closes a gap documented for ``pytorchexample.metrics``, which
    checks observed targets for non-negativity but not for integrality.
    """

    array = np.asarray(values)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D array.")
    as_float = array.astype(np.float64)
    if not np.all(np.isfinite(as_float)) or np.any(as_float < 0) or np.any(as_float != np.rint(as_float)):
        raise ValueError(f"{name} must contain finite non-negative integers.")
    return as_float.astype(np.int64)


def point_metrics(observed, forecast) -> dict[str, float]:
    """MAE, MSE, RMSE and bias (forecast minus observed) for one sample."""

    observed = np.asarray(observed, dtype=np.float64)
    forecast = np.asarray(forecast, dtype=np.float64)
    if observed.shape != forecast.shape or observed.ndim != 1 or observed.size == 0:
        raise ValueError("observed and forecast must be non-empty 1-D arrays of equal length.")
    if not (np.all(np.isfinite(observed)) and np.all(np.isfinite(forecast))):
        raise ValueError("Metric inputs must be finite.")
    error = forecast - observed
    mse = float(np.mean(error ** 2))
    return {"n": int(error.size), "mae": float(np.mean(np.abs(error))), "mse": mse,
            "rmse": float(np.sqrt(mse)), "bias": float(np.mean(error))}


def flower_weighted_mean(values: Sequence[float], weights: Sequence[float]) -> float:
    """Sample-weighted mean, as FedAvg with ``weighted_by_key='num-examples'``."""

    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if values.shape != weights.shape or values.size == 0 or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Need matching values and non-negative weights with a positive sum.")
    return float(np.sum(values * weights) / np.sum(weights))


def global_rmse_from_mse(mse_values: Sequence[float], sample_counts: Sequence[float]) -> float:
    """Global RMSE from local MSEs: square root of their sample-weighted mean."""

    return float(np.sqrt(flower_weighted_mean(mse_values, sample_counts)))


def pooled_metrics(frame: pd.DataFrame, by: Sequence[str], observed: str, forecast: str) -> pd.DataFrame:
    """MAE, RMSE and bias per group from pooled errors (not averages of group metrics)."""

    error = frame[forecast].astype(np.float64) - frame[observed].astype(np.float64)
    work = frame[list(by)].copy()
    work["_abs"] = error.abs()
    work["_sq"] = error ** 2
    work["_err"] = error
    grouped = work.groupby(list(by), sort=True, observed=True)
    out = grouped.agg(n=("_err", "size"), mae=("_abs", "mean"), mse=("_sq", "mean"), bias=("_err", "mean"))
    out["rmse"] = np.sqrt(out["mse"])
    return out.reset_index()[[*by, "n", "mae", "rmse", "bias", "mse"]]


def seed_level_interval(values: Iterable[float], confidence: float = 0.95) -> dict[str, float]:
    """Mean, sample SD and two-sided t interval with seeds as the unit of replication."""

    data = np.asarray(list(values), dtype=np.float64)
    n = data.size
    if n == 0:
        raise ValueError("No values supplied.")
    mean = float(data.mean())
    if n == 1:
        return {"n": 1, "mean": mean, "sd": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    sd = float(data.std(ddof=1))
    half = float(stats.t.ppf(0.5 + confidence / 2, n - 1) * sd / np.sqrt(n))
    return {"n": int(n), "mean": mean, "sd": sd, "ci_low": mean - half, "ci_high": mean + half}

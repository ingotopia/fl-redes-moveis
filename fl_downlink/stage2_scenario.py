"""Experimental parameters and scenario builder for the offline Eq. (40) study (notebook 20).

The parameters live in a versioned JSON file, ``config/stage2/eq40_offline_v1.json``.
Every entry records its symbol, unit, value, class, references, the equations
where it appears, how it is generated, why it was chosen and whether a
sensitivity analysis is needed (``docs/stage2-experimental-parameters.md``).
Classes:

* ``literature``: printed in a cited source (base article, 3GPP, peer-reviewed work);
* ``derived``: computed from literature values by a documented equation, with no free choice;
* ``data``: the project's Stage I data (arrivals, users, stations, seeds);
* ``hypothesis``: an experimental choice of this project, pending the supervisor's review;
* ``protocol``: solver or experiment-management setting.

The builder turns a :class:`ScenarioSpec` into an :class:`Eq40Instance`:

* arrivals ``A`` are the Stage I series of one station (three users), read only
  from the partition the protocol allows (training TTIs 201-3500 for
  exploration; validation only after the protocol freeze; test never);
* channel gains ``alpha`` follow 3GPP TR 36.814 (macro path loss, 8 dB
  shadowing, 14 dBi base-station antenna) with Rayleigh block fading;
* harvested energies ``H_i`` are exogenous sequences without states or
  transition matrices (i.i.d. uniform, or constant), in joules per TTI;
* the battery capacity ``B_max`` keeps the base article's ratio to the peak
  harvest (208/112), a conversion that relies on the hypothesis that both
  printed powers are turned into energies with the same ``tau``.

Random streams are derived from ``SeedSequence(root, spawn_key=(purpose, Stage I
seed, station, first TTI))``: an instance is reproducible from its spec, and the
instance of horizon ``T`` is a prefix of the instance of a longer horizon that
starts at the same TTI. Nothing here changes Eq. (40) or :mod:`fl_downlink.ofdma_milp`.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path

import numpy as np

from fl_downlink import config as stage1
from fl_downlink import ofdma_parameters as op
from fl_downlink.ofdma_milp import Eq40Instance, energy_unit_for

__all__ = [
    "CHANNEL_MODELS",
    "DEFAULT_CONFIG",
    "HARVEST_PROFILES",
    "PARAMETER_CLASSES",
    "REQUIRED_PARAMETER_FIELDS",
    "ParameterSet",
    "PartitionError",
    "ScenarioSpec",
    "battery_capacity_j",
    "buffer_capacities",
    "build_instance",
    "calibrate_energy_scale",
    "canonical_digest",
    "check_window",
    "dimensional_report",
    "energy_limited_bits",
    "exploratory_window_starts",
    "harvest_powers",
    "instance_digest",
    "load_parameters",
    "mcs_table",
    "min_energy_for_bits",
    "noise_power_w",
    "packet_size_bits",
    "perturbed",
    "presolve_checks",
    "rate_reading_alternatives",
    "rate_reading_evidence",
    "rescale_tau",
    "sample_gains",
    "sample_geometry",
    "sample_harvest",
    "station_loads",
    "thermal_noise_w",
    "validate_parameters",
    "window_arrivals",
]

DEFAULT_CONFIG = stage1.PROJECT_ROOT / "config" / "stage2" / "eq40_offline_v1.json"
REQUIRED_PARAMETER_FIELDS = ("symbol", "unit", "value", "class", "references", "equations", "generation",
                             "justification", "sensitivity")
PARAMETER_CLASSES = ("literature", "derived", "data", "hypothesis", "protocol")
REQUIRED_SECTIONS = ("schema", "version", "status", "protocol_frozen", "parameters", "calibration", "partitions",
                     "seeds", "solver_protocol", "experiment_design", "references")
REQUIRED_CALIBRATION = ("e_star_j", "mean_harvest_power_w", "target_capacity_fraction", "draws", "seed",
                        "user_mean_arrivals")
CHANNEL_MODELS = ("tr36814_rayleigh", "printed_range_loguniform")
HARVEST_PROFILES = ("iid_uniform", "constant")
INITIAL_MODES = ("empty", "half")
_PURPOSES = {"channel": 1, "harvest": 2, "windows": 3}
_USERS = tuple(range(1, stage1.USERS_PER_STATION + 1))


class PartitionError(RuntimeError):
    """A window would read data outside the partition that the experimental protocol allows."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def canonical_digest(data: dict) -> str:
    """SHA-256 of the canonical JSON form (sorted keys, no whitespace) of ``data``."""

    text = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_parameters(data: dict) -> list[str]:
    """Problems that make a parameter set unusable (empty list when it is complete)."""

    problems = [f"missing section {name!r}" for name in REQUIRED_SECTIONS if name not in data]
    if problems:
        return problems
    references = data["references"]
    for key, ref in references.items():
        if not str(ref.get("citation", "")).strip():
            problems.append(f"reference {key}: no citation")
        if not any(ref.get(k) for k in ("doi", "url", "isbn", "internal")):
            problems.append(f"reference {key}: no DOI, URL, ISBN or internal location")
    for key, entry in data["parameters"].items():
        missing = [f for f in REQUIRED_PARAMETER_FIELDS if f not in entry]
        if missing:
            problems.append(f"parameter {key}: missing {missing}")
            continue
        if entry["class"] not in PARAMETER_CLASSES:
            problems.append(f"parameter {key}: unknown class {entry['class']!r}")
        if not entry["equations"]:
            problems.append(f"parameter {key}: no equation")
        if not str(entry["justification"]).strip():
            problems.append(f"parameter {key}: empty justification")
        if not isinstance(entry["sensitivity"], dict) or not isinstance(entry["sensitivity"].get("needed"), bool):
            problems.append(f"parameter {key}: sensitivity must state needed = true/false")
        for ref in entry["references"]:
            if ref not in references:
                problems.append(f"parameter {key}: unknown reference {ref!r}")
    for name in REQUIRED_CALIBRATION:
        if name not in data["calibration"]:
            problems.append(f"calibration: missing {name!r}")
    return problems


@dataclass(frozen=True)
class ParameterSet:
    """A validated parameter set and the digest of its canonical JSON form."""

    data: dict
    path: Path | None
    digest: str

    @classmethod
    def from_data(cls, data: dict, *, path: Path | None = None) -> ParameterSet:
        problems = validate_parameters(data)
        if problems:
            raise ValueError("Invalid parameter set: " + "; ".join(problems))
        copy = json.loads(json.dumps(data))
        return cls(data=copy, path=Path(path) if path else None, digest=canonical_digest(copy))

    @property
    def version(self) -> str:
        return str(self.data["version"])

    @property
    def status(self) -> str:
        return str(self.data["status"])

    @property
    def protocol_frozen(self) -> bool:
        return bool(self.data["protocol_frozen"])

    def entry(self, key: str) -> dict:
        return self.data["parameters"][key]

    def value(self, key: str):
        return self.data["parameters"][key]["value"]


def load_parameters(path: Path | str | None = None) -> ParameterSet:
    """Read and validate the parameter set (default: ``config/stage2/eq40_offline_v1.json``)."""

    path = Path(path) if path else DEFAULT_CONFIG
    return ParameterSet.from_data(json.loads(path.read_text(encoding="utf-8")), path=path)


# ---------------------------------------------------------------------------
# MCS rates, TTI and noise
# ---------------------------------------------------------------------------


def _printed_rates() -> np.ndarray:
    return np.array([r for _, r in op.ARTICLE_MCS_TABLE[1:]], dtype=float)


def rate_reading_evidence(counts=range(100, 201)) -> dict:
    """Numerical test of the reading ``r_m = floor(K * efficiency_m)`` with the LTE 4-bit CQI table.

    Returns the per-level comparison for ``K = 168`` (12 subcarriers x 14 OFDM
    symbols, one resource-block pair in a 1 ms subframe) and the integers ``K``
    in ``counts`` for which truncation (``floor``) or rounding reproduces all 15
    printed rates.
    """

    printed = _printed_rates()
    eff = np.asarray(op.LTE_CQI_EFFICIENCY, dtype=float)
    floor_counts = [int(k) for k in counts if np.array_equal(np.floor(k * eff), printed)]
    round_counts = [int(k) for k in counts if np.array_equal(np.round(k * eff), printed)]
    k = op.RESOURCE_ELEMENTS_PER_RB_PAIR
    rows = [{"cqi": i + 1, "efficiency": float(e), "r_printed": int(r), "product_168": float(k * e),
             "floor_168_eff": math.floor(k * e), "round_168_eff": round(k * e)}
            for i, (e, r) in enumerate(zip(eff, printed, strict=True))]
    return {"floor_matches_all": bool(np.array_equal(np.floor(k * eff), printed)),
            "matching_counts_floor": floor_counts, "matching_counts_round": round_counts, "rows": rows}


def mcs_table(params: ParameterSet) -> tuple[np.ndarray, np.ndarray]:
    """Rates in bit/s per resource block and linear SNR thresholds of the 15 positive-rate MCSs.

    ``rates * tau`` equals the printed ``r_m``: bits carried by one resource
    block during one 1 ms TTI. The printed values are not altered.
    """

    rates, gammas = op.article_mcs(rate_unit="kbit_per_s_per_resource_block")
    printed = np.asarray(params.value("rates_r"), dtype=float)
    if not np.array_equal(printed, _printed_rates()):
        raise ValueError("rates_r in the parameter set differs from the base article's printed rates.")
    if not np.allclose(rates * params.value("tti_tau"), printed):
        raise ValueError("tau * r_m must equal the printed rates (bits per resource block per TTI).")
    return rates, gammas


def rate_reading_alternatives(params: ParameterSet, packet_bits: float | None = None) -> dict:
    """Compare the plausible readings of the printed ``r_m`` (bits carried by one assignment)."""

    tau = params.value("tti_tau")
    printed = _printed_rates()
    ell = float(packet_bits if packet_bits is not None else params.value("packet_size"))
    n_rb = params.value("subcarriers_N")

    def summary(bits: np.ndarray, note: str) -> dict:
        return {"min_bits_per_assignment": float(bits.min()), "max_bits_per_assignment": float(bits.max()),
                "packets_per_rb_at_top_mcs": float(bits.max() / ell),
                "packet_fits_all_rbs": bool(n_rb * bits.max() >= ell), "note": note}

    return {
        "bits_per_rb_per_tti": summary(
            printed, "Adopted. r_m = floor(168 x CQI efficiency) bits per RB pair in one 1 ms subframe "
                     "(rates_bps = 1000 r_m with tau = 1 ms)."),
        "as_printed_bit_per_s": summary(
            printed * tau, "Rejected. 'r in bps' taken literally gives less than one bit per resource block "
                           "and TTI; no packet of any realistic size fits a TTI."),
        "kbit_per_s_with_other_tau": {
            "note": "Rejected. 1000 r_m bit/s with tau != 1 ms would scale the bits per assignment, but the "
                    "168 resource elements behind every r_m span exactly one 1 ms subframe."},
    }


def thermal_noise_w(bandwidth_hz: float, noise_figure_db: float, density_dbm_hz: float = -174.0) -> float:
    """Noise power in watts: ``density + 10 log10(B) + NF`` dBm (3GPP: -174 dBm/Hz at 290 K)."""

    if not (bandwidth_hz > 0 and math.isfinite(noise_figure_db)):
        raise ValueError("bandwidth_hz must be positive and noise_figure_db finite.")
    return 10.0 ** ((density_dbm_hz + 10.0 * math.log10(bandwidth_hz) + noise_figure_db) / 10.0) * 1e-3


def noise_power_w(params: ParameterSet, variant: str = "rb") -> float:
    """``sigma^2`` of Eq. (2): ``"rb"`` over one resource block (180 kHz), ``"literal"`` as printed."""

    entry = params.entry("noise_sigma2")
    if variant == "rb":
        return thermal_noise_w(entry["bandwidth_hz"], entry["noise_figure_db"], entry["density_dbm_hz"])
    if variant == "literal":
        return float(op.ARTICLE_PARAMETERS["noise_power_w"].value)
    raise ValueError("noise variant must be 'rb' or 'literal'.")


# ---------------------------------------------------------------------------
# Channel gains
# ---------------------------------------------------------------------------


def sample_geometry(rng: np.random.Generator, n_users: int, params: ParameterSet) -> dict:
    """User distances (uniform in the annulus), TR 36.814 path loss, shadowing and large-scale gains."""

    c = params.entry("channel_model")["components"]
    r_min, r_max = float(c["min_distance_m"]), float(c["cell_radius_m"])
    distance = np.sqrt(r_min ** 2 + rng.random(n_users) * (r_max ** 2 - r_min ** 2))
    path_loss = c["path_loss_intercept_db"] + c["path_loss_slope_db"] * np.log10(distance / 1000.0)
    shadowing = rng.normal(0.0, c["shadowing_std_db"], n_users)
    gain_db = c["bs_antenna_gain_dbi"] + c["ue_antenna_gain_dbi"] - path_loss + shadowing
    return {"distance_m": distance, "path_loss_db": path_loss, "shadowing_db": shadowing,
            "large_scale_gain": 10.0 ** (gain_db / 10.0)}


def sample_gains(rng: np.random.Generator, T: int, N: int, J: int, params: ParameterSet, *,
                 model: str = "tr36814_rayleigh", fading_block_ttis: int = 1) -> tuple[np.ndarray, dict]:
    """Downlink power gains ``alpha[i, n, j]`` (shape ``(T, N, J)``) and their metadata.

    ``tr36814_rayleigh``: large-scale gain per user (geometry, path loss,
    shadowing, antenna gains) times Rayleigh fading ``|h|^2 ~ Exp(1)``,
    independent across resource blocks and users and constant over blocks of
    ``fading_block_ttis`` TTIs. ``printed_range_loguniform``: gains i.i.d.
    log-uniform over the article's printed range (sensitivity only).
    """

    if fading_block_ttis < 1:
        raise ValueError("fading_block_ttis must be a positive integer.")
    if model == "tr36814_rayleigh":
        geometry = sample_geometry(rng, J, params)
        blocks = math.ceil(T / fading_block_ttis)
        fading = np.repeat(rng.exponential(1.0, (blocks, N, J)), fading_block_ttis, axis=0)[:T]
        gains = geometry["large_scale_gain"][None, None, :] * fading
        return gains, {"model": model, "fading_block_ttis": int(fading_block_ttis), **geometry}
    if model == "printed_range_loguniform":
        low, high = op.ARTICLE_PARAMETERS["gain_range"].value
        gains = 10.0 ** rng.uniform(math.log10(low), math.log10(high), (T, N, J))
        return gains, {"model": model, "range": [low, high]}
    raise ValueError(f"channel model must be one of {CHANNEL_MODELS}.")


# ---------------------------------------------------------------------------
# Energy harvesting and battery
# ---------------------------------------------------------------------------


def harvest_powers(params: ParameterSet, scale: str = "calibrated") -> dict:
    """Mean and peak harvested power (W) of a harvest level; energy per TTI is power times ``tau``."""

    levels = params.entry("harvest_power_scale")["levels"]
    if scale not in levels:
        raise ValueError(f"harvest scale must be one of {sorted(levels)}.")
    level = levels[scale]
    if isinstance(level, dict):  # the article's printed peak power, used literally
        peak = float(level["peak_w"])
        mean = peak / 2.0
    else:
        mean = float(level) * float(params.data["calibration"]["mean_harvest_power_w"])
        peak = 2.0 * mean
    return {"scale": scale, "mean_w": mean, "peak_w": peak}


def sample_harvest(rng: np.random.Generator, T: int, params: ParameterSet, *, profile: str = "iid_uniform",
                   scale: str = "calibrated") -> tuple[np.ndarray, dict]:
    """Exogenous harvested energies ``H_i`` in joules per TTI (no states, no transition matrix).

    ``iid_uniform``: harvested power i.i.d. uniform on ``[0, P_peak]``.
    ``constant``: harvested power equal to the mean ``P_mean`` in every TTI.
    """

    tau = float(params.value("tti_tau"))
    powers = harvest_powers(params, scale)
    if profile == "iid_uniform":
        watts = rng.uniform(0.0, powers["peak_w"], T)
    elif profile == "constant":
        watts = np.full(T, powers["mean_w"])
    else:
        raise ValueError(f"harvest profile must be one of {HARVEST_PROFILES}.")
    return watts * tau, {"profile": profile, **powers, "unit": "J per TTI", "power_w": watts}


def battery_capacity_j(params: ParameterSet, scale: str = "calibrated", factor: float = 1.0) -> float:
    """``B_max`` in joules: the article's ratio 208/112 times the peak harvest of one TTI.

    The calibrated, scarce and rich harvest levels share the battery of the
    calibrated level (the hardware does not change with the weather); the
    ``article_literal`` level uses the printed 208 mW times ``tau``. Both are
    conversions that rely on the hypothesis that the article's powers turn into
    energies with the same ``tau``.
    """

    if not factor > 0:
        raise ValueError("battery factor must be positive.")
    entry = params.entry("battery_capacity")
    tau = float(params.value("tti_tau"))
    if scale == "article_literal":
        base = float(entry["article_literal_power_w"]) * tau
    else:
        harvest_powers(params, scale)  # validates the level name
        base = float(entry["ratio_to_peak_harvest"]) * harvest_powers(params, "calibrated")["peak_w"] * tau
    return base * float(factor)


# ---------------------------------------------------------------------------
# Energy-limited capacity, packet energy and calibration of the energy scale
# ---------------------------------------------------------------------------


def _hull_segments(gammas: np.ndarray, bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Increments of the upper concave hull of ``{(0, 0), (gamma_m, bits_m)}`` (cost, value)."""

    points = [(0.0, 0.0)] + [(float(g), float(b)) for g, b in zip(gammas, bits, strict=True)]
    hull = [0]
    for k in range(1, len(points)):
        while len(hull) >= 2:
            (xa, ya), (xb, yb), (xc, yc) = points[hull[-2]], points[hull[-1]], points[k]
            if (yb - ya) * (xc - xa) <= (yc - ya) * (xb - xa):  # b on or below the chord a-c
                hull.pop()
            else:
                break
        hull.append(k)
    cost = np.array([points[j][0] - points[i][0] for i, j in itertools.pairwise(hull)])
    value = np.array([points[j][1] - points[i][1] for i, j in itertools.pairwise(hull)])
    return cost, value


def _capacity_breakpoints(best_gains, sigma2, tau, cost_segments, value_segments):
    gains = np.asarray(best_gains, dtype=float)
    gains = gains[gains > 0]
    cost = tau * sigma2 * cost_segments[None, :] / gains[:, None]
    value = np.broadcast_to(value_segments, cost.shape)
    order = np.argsort(-(value / cost), axis=None, kind="stable")
    return (np.concatenate([[0.0], np.cumsum(cost.ravel()[order])]),
            np.concatenate([[0.0], np.cumsum(value.ravel()[order])]))


def energy_limited_bits(best_gains, *, sigma2: float, tau: float, bits, gammas, budget_j: float) -> float:
    """Upper bound on the bits one TTI can carry with ``budget_j`` joules (LP relaxation).

    Each resource block goes to the user with the largest gain (all users have
    the same rates) and picks an MCS; the multiple-choice knapsack is relaxed
    to its LP, solved greedily on the upper concave hull of (SNR, bits).
    """

    cost, value = _hull_segments(np.asarray(gammas, dtype=float), np.asarray(bits, dtype=float))
    energy, carried = _capacity_breakpoints(best_gains, sigma2, tau, cost, value)
    return float(np.interp(max(float(budget_j), 0.0), energy, carried))


def min_energy_for_bits(energy, bits, target_bits) -> float:
    """Exact minimum energy to carry ``target_bits`` with one MCS per resource block (DP over bits).

    ``energy[n, m]`` is the energy of resource block ``n`` at MCS ``m`` (``inf``
    for a disabled link) and ``bits[m]`` the integer bits of one assignment.
    Returns ``inf`` when no allocation carries ``target_bits``.
    """

    energy = np.asarray(energy, dtype=float)
    bits = np.asarray(bits, dtype=float)
    target = math.ceil(float(target_bits) - 1e-9)
    if target <= 0:
        return 0.0
    usable = np.isfinite(energy)
    if not usable.any() or np.sum(np.where(usable, bits[None, :], 0.0).max(axis=1)) < target:
        return math.inf
    if not np.allclose(bits, np.round(bits), rtol=0.0, atol=1e-6):
        raise ValueError("min_energy_for_bits needs an integer number of bits per assignment.")
    step = np.round(bits).astype(np.int64)
    best = np.full(target + 1, np.inf)
    best[0] = 0.0
    index = np.arange(target + 1)
    for n in range(energy.shape[0]):
        candidate = best.copy()
        for m in np.flatnonzero(usable[n]):
            np.minimum.at(candidate, np.minimum(index + step[m], target), best + energy[n, m])
        best = candidate
    return float(best[target])


def calibrate_energy_scale(params: ParameterSet, *, draws: int | None = None, seed: int | None = None) -> dict:
    """Mean harvested energy per TTI at which the energy-limited capacity is a target fraction of the radio capacity.

    The capacity curve averages :func:`energy_limited_bits` over independent
    channel draws (``J`` users, ``N`` resource blocks, best user per block) on a
    logarithmic energy grid; the radio capacity is ``N tau r_max``. The draws
    use their own seed, independent of every experiment stream.
    """

    cal = params.data["calibration"]
    draws = int(draws or cal["draws"])
    seed = int(seed if seed is not None else cal["seed"])
    rng = np.random.default_rng(seed)
    tau = float(params.value("tti_tau"))
    sigma2 = noise_power_w(params, cal["noise_variant"])
    rates, gammas = mcs_table(params)
    bits = rates * tau
    n_rb, n_users = int(params.value("subcarriers_N")), int(params.value("users_J"))
    cost, value = _hull_segments(gammas, bits)
    grid = np.geomspace(float(cal["curve_min_j"]), float(cal["curve_max_j"]), int(cal["curve_points"]))
    total = np.zeros_like(grid)
    for _ in range(draws):
        gains, _ = sample_gains(rng, 1, n_rb, n_users, params, model=cal["channel_model"])
        energy, carried = _capacity_breakpoints(gains[0].max(axis=1), sigma2, tau, cost, value)
        total += np.interp(grid, energy, carried)
    fraction = total / draws / (n_rb * bits.max())
    target = float(cal["target_capacity_fraction"])
    if not fraction[0] < target < fraction[-1]:
        raise ValueError("The calibration grid does not bracket the target capacity fraction.")
    e_star = float(np.exp(np.interp(target, fraction, np.log(grid))))
    return {"e_star_j": e_star, "mean_harvest_power_w": e_star / tau, "peak_harvest_power_w": 2.0 * e_star / tau,
            "capacity_fraction": float(np.interp(math.log(e_star), np.log(grid), fraction)),
            "radio_capacity_bits_per_tti": float(n_rb * bits.max()), "noise_w": sigma2, "draws": draws,
            "seed": seed, "curve_energy_j": grid, "curve_fraction": fraction}


# ---------------------------------------------------------------------------
# Traffic, partitions and buffers
# ---------------------------------------------------------------------------


@cache
def _verified_training(seed: int, station: str, user: int) -> np.ndarray:
    from fl_downlink import series

    counts = series.training_counts(seed, station, user)
    if series.training_digest(counts) != series.recorded_training_digest(seed, station, user):
        raise AssertionError(f"Training series {seed}/{station}/{user} differs from the Stage I record.")
    return counts


def check_window(params: ParameterSet, start_tti: int, T: int, partition: str) -> None:
    """Raise :class:`PartitionError` unless TTIs ``start_tti .. start_tti+T-1`` may be read for ``partition``.

    ``exploration`` allows TTIs 201-3500 (Stage I training after burn-in);
    ``candidates`` allows 3501-4250 (validation) only once ``protocol_frozen``
    is true; the test partition (TTI 4251 on) is refused in every case.
    """

    parts = params.data["partitions"]
    last = int(start_tti) + int(T) - 1
    if T < 1:
        raise ValueError("T must be at least one TTI.")
    if last >= int(parts["test_first_tti"]):
        raise PartitionError(f"TTIs {start_tti}..{last} reach the Stage I test partition "
                             f"(TTI >= {parts['test_first_tti']}), which this study never reads.")
    if partition == "exploration":
        first, final = parts["exploration"]["first_tti"], parts["exploration"]["last_tti"]
    elif partition == "candidates":
        if not params.protocol_frozen:
            raise PartitionError("Validation windows (publication candidates) need a frozen protocol; "
                                 "set protocol_frozen only after the supervisor's review.")
        first, final = parts["candidates"]["first_tti"], parts["candidates"]["last_tti"]
    else:
        raise ValueError("partition must be 'exploration' or 'candidates'.")
    if int(start_tti) < int(first) or last > int(final):
        raise PartitionError(f"Window {start_tti}..{last} lies outside the {partition} range {first}..{final}.")


def window_arrivals(params: ParameterSet, seed: int, station: str, start_tti: int, T: int, *,
                    partition: str = "exploration", scenario: str = "stationary") -> np.ndarray:
    """Stage I arrivals ``A[i, j]`` of the three users of ``station`` for TTIs ``start_tti .. start_tti+T-1``."""

    check_window(params, start_tti, T, partition)
    if partition == "exploration":
        columns = [_verified_training(int(seed), str(station), u)[start_tti - 1:start_tti - 1 + T] for u in _USERS]
        return np.stack(columns, axis=1).astype(np.int64)
    from fl_downlink import series

    table = series.validation_counts(scenario)
    rows = table[(table["seed"] == seed) & (table["station"] == station)
                 & table["TTI"].between(start_tti, start_tti + T - 1)]
    out = np.zeros((T, len(_USERS)), dtype=np.int64)
    for _, row in rows.iterrows():
        out[int(row["TTI"]) - start_tti, int(row["user"]) - 1] = int(row["observed"])
    if len(rows) != T * len(_USERS):
        raise AssertionError("Incomplete validation window.")
    return out


def station_loads(params: ParameterSet) -> dict:
    """Mean arrivals per TTI of every (station, user) over the exploration range, averaged over the Stage I seeds."""

    first = int(params.data["partitions"]["exploration"]["first_tti"])
    last = int(params.data["partitions"]["exploration"]["last_tti"])
    seeds = params.data["seeds"]["stage1_dataset_seeds"]
    return {(station, user): float(np.mean([_verified_training(int(s), station, user)[first - 1:last].mean()
                                            for s in seeds]))
            for station in stage1.STATION_IDS for user in _USERS}


def packet_size_bits(params: ParameterSet, loads: dict | None = None) -> int:
    """``ell``: the reference station's mean offered load equals the energy-limited capacity C(E*).

    ``ell = f * N * tau * r_max / lambda_ref`` with ``f`` the calibration target
    (C(E*) = f N tau r_max), rounded to whole bytes.
    """

    rule = params.entry("packet_size")["rule"]
    loads = loads or station_loads(params)
    rates, _ = mcs_table(params)
    capacity = params.value("subcarriers_N") * params.value("tti_tau") * rates.max()
    reference = sum(loads[(rule["reference_station"], u)] for u in _USERS)
    raw = float(rule["capacity_fraction"]) * capacity / reference
    unit = int(rule["rounding_bits"])
    return int(round(raw / unit) * unit)


def buffer_capacities(params: ParameterSet, station: str, *, loads: dict | None = None,
                      delay_ttis: float | None = None) -> np.ndarray:
    """``F_j = ceil(D * lambda_j)``: the buffer of each user holds ``D`` TTIs of its mean arrivals."""

    loads = loads or station_loads(params)
    delay = float(delay_ttis if delay_ttis is not None else params.value("buffer_capacity")["delay_ttis"])
    if not delay > 0:
        raise ValueError("delay_ttis must be positive.")
    return np.array([max(1, math.ceil(delay * loads[(station, u)] - 1e-9)) for u in _USERS], dtype=np.int64)


def exploratory_window_starts(params: ParameterSet, T: int, count: int, *, stream: int = 0) -> list[int]:
    """First TTIs of exploratory windows, drawn once for every horizon up to the design's maximum.

    The draw does not depend on ``T``: windows of different horizons start at
    the same TTIs, so shorter instances are prefixes of longer ones.
    """

    t_max = int(params.data["experiment_design"]["max_horizon_ttis"])
    if not 1 <= T <= t_max:
        raise ValueError(f"T must lie in 1..{t_max}.")
    first = int(params.data["partitions"]["exploration"]["first_tti"])
    last = int(params.data["partitions"]["exploration"]["last_tti"]) - t_max + 1
    sequence = np.random.SeedSequence(entropy=int(params.data["seeds"]["root_entropy"]),
                                      spawn_key=(_PURPOSES["windows"], int(stream)))
    starts = np.random.default_rng(sequence).choice(np.arange(first, last + 1), size=int(count), replace=False)
    return sorted(int(s) for s in starts)


# ---------------------------------------------------------------------------
# Instances
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScenarioSpec:
    """One offline instance: a Stage I window plus the experimental factors (baseline defaults)."""

    seed: int
    station: str
    start_tti: int
    T: int
    harvest_profile: str = "iid_uniform"
    harvest_scale: str = "calibrated"
    channel_model: str = "tr36814_rayleigh"
    noise: str = "rb"
    battery_factor: float = 1.0
    buffer_delay_ttis: float | None = None
    packet_factor: float = 1.0
    initial_queue: str = "empty"
    initial_battery: str = "empty"
    fading_block_ttis: int = 1
    partition: str = "exploration"
    scenario: str = "stationary"

    def __post_init__(self) -> None:
        if int(self.seed) not in stage1.DATASET_SEEDS:
            raise ValueError(f"seed must be a Stage I dataset seed {stage1.DATASET_SEEDS}.")
        if self.station not in stage1.STATION_IDS:
            raise ValueError(f"station must be one of {stage1.STATION_IDS}.")
        if self.scenario not in stage1.SCENARIOS:
            raise ValueError(f"scenario must be one of {stage1.SCENARIOS}.")
        if int(self.T) < 1:
            raise ValueError("T must be at least one TTI.")

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def label(self) -> str:
        return (f"s{self.seed}-{self.station}-t{self.start_tti}-T{self.T}-{self.harvest_profile}-"
                f"{self.harvest_scale}-{self.channel_model}-{self.noise}")


def _child_rng(params: ParameterSet, spec: ScenarioSpec, purpose: str) -> tuple[np.random.Generator, list]:
    key = [_PURPOSES[purpose], int(spec.seed), stage1.STATION_IDS.index(spec.station), int(spec.start_tti)]
    sequence = np.random.SeedSequence(entropy=int(params.data["seeds"]["root_entropy"]), spawn_key=tuple(key))
    return np.random.default_rng(sequence), key


def instance_digest(instance: Eq40Instance) -> str:
    """SHA-256 of the instance's inputs in canonical JSON form."""

    return canonical_digest(instance.to_dict())


def build_instance(params: ParameterSet, spec: ScenarioSpec) -> tuple[Eq40Instance, dict]:
    """The :class:`Eq40Instance` of ``spec`` and a JSON-friendly record of how it was built."""

    for name, allowed in (("initial_queue", INITIAL_MODES), ("initial_battery", INITIAL_MODES)):
        if getattr(spec, name) not in allowed:
            raise ValueError(f"{name} must be one of {INITIAL_MODES}.")
    if not spec.packet_factor > 0:
        raise ValueError("packet_factor must be positive.")
    arrivals = window_arrivals(params, spec.seed, spec.station, spec.start_tti, spec.T, partition=spec.partition,
                               scenario=spec.scenario)
    tau = float(params.value("tti_tau"))
    rates, gammas = mcs_table(params)
    n_rb, n_users = int(params.value("subcarriers_N")), int(params.value("users_J"))
    channel_rng, channel_key = _child_rng(params, spec, "channel")
    gains, channel = sample_gains(channel_rng, spec.T, n_rb, n_users, params, model=spec.channel_model,
                                  fading_block_ttis=spec.fading_block_ttis)
    harvest_rng, harvest_key = _child_rng(params, spec, "harvest")
    harvest, energy = sample_harvest(harvest_rng, spec.T, params, profile=spec.harvest_profile,
                                     scale=spec.harvest_scale)
    capacity_j = battery_capacity_j(params, spec.harvest_scale, spec.battery_factor)
    loads = station_loads(params)
    buffers = buffer_capacities(params, spec.station, loads=loads, delay_ttis=spec.buffer_delay_ttis)
    ell = packet_size_bits(params, loads) * float(spec.packet_factor)
    queue0 = buffers // 2 if spec.initial_queue == "half" else np.zeros(n_users, dtype=np.int64)
    battery0 = capacity_j / 2.0 if spec.initial_battery == "half" else 0.0
    instance = Eq40Instance(
        tau_s=tau, rates_bps=rates, snr_thresholds=gammas, gains=gains, noise_power_w=noise_power_w(params, spec.noise),
        harvest_j=harvest, battery_capacity_j=capacity_j, initial_battery_j=battery0, packet_size_bits=ell,
        arrivals=arrivals, buffer_capacity=buffers, initial_queue=queue0,
    )
    meta = {
        "spec": spec.as_dict(), "label": spec.label, "partition": spec.partition,
        "config_version": params.version, "config_digest": params.digest, "instance_digest": instance_digest(instance),
        "spawn_keys": {"root_entropy": int(params.data["seeds"]["root_entropy"]), "channel": channel_key,
                       "harvest": harvest_key},
        "channel": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in channel.items()},
        "harvest": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in energy.items()},
        "battery_capacity_j": capacity_j, "packet_size_bits": ell, "buffer_capacity": buffers.tolist(),
        "user_mean_arrivals": [loads[(spec.station, u)] for u in _USERS],
        "noise_power_w": instance.noise_power_w, "drop_weight": instance.drop_weight,
    }
    return instance, meta


def perturbed(instance: Eq40Instance, *, harvest: float = 1.0, gains: float = 1.0, battery: float = 1.0,
              packet: float = 1.0) -> Eq40Instance:
    """Copy of ``instance`` with harvest, gains, battery capacity or packet size multiplied (sensitivity tests)."""

    for name, factor in (("harvest", harvest), ("gains", gains), ("battery", battery), ("packet", packet)):
        if not (math.isfinite(factor) and factor >= 0):
            raise ValueError(f"{name} factor must be finite and non-negative.")
    if not (battery > 0 and packet > 0):
        raise ValueError("battery and packet factors must be positive.")
    data = instance.to_dict()
    data["harvest_j"] = (np.asarray(data["harvest_j"], dtype=float) * harvest).tolist()
    data["gains"] = (np.asarray(data["gains"], dtype=float) * gains).tolist()
    data["battery_capacity_j"] = float(data["battery_capacity_j"]) * battery
    data["initial_battery_j"] = min(float(data["initial_battery_j"]), data["battery_capacity_j"])
    data["packet_size_bits"] = float(data["packet_size_bits"]) * packet
    return Eq40Instance.from_dict(data)


def rescale_tau(instance: Eq40Instance, factor: float) -> Eq40Instance:
    """Same instance with ``tau`` multiplied by ``factor``, energies kept as power x tau and bits per TTI fixed."""

    if not factor > 0:
        raise ValueError("factor must be positive.")
    data = instance.to_dict()
    data["tau_s"] = float(data["tau_s"]) * factor
    data["rates_bps"] = (np.asarray(data["rates_bps"], dtype=float) / factor).tolist()
    data["harvest_j"] = (np.asarray(data["harvest_j"], dtype=float) * factor).tolist()
    data["battery_capacity_j"] = float(data["battery_capacity_j"]) * factor
    data["initial_battery_j"] = float(data["initial_battery_j"]) * factor
    return Eq40Instance.from_dict(data)


# ---------------------------------------------------------------------------
# Pre-solve checks and the dimensional report
# ---------------------------------------------------------------------------


def presolve_checks(instance: Eq40Instance) -> dict:
    """Can packets be transmitted at all? Radio and energy checks that need no solver."""

    bits = np.asarray(instance.bits_per_assignment, dtype=float)
    ell = float(instance.packet_size_bits)
    n_rb = instance.N
    fits_all = bool(n_rb * bits.max() >= ell - 1e-9)
    lowest = next((m + 1 for m in range(bits.size) if n_rb * bits[m] >= ell - 1e-9), None)
    integral = np.allclose(bits, np.round(bits), rtol=0.0, atol=1e-6)
    energy = np.where(instance.link_enabled[..., None], instance.energy_j, np.inf)
    per = np.full((instance.T, instance.J), np.inf)
    if fits_all and integral:
        for i in range(instance.T):
            for j in range(instance.J):
                per[i, j] = min_energy_for_bits(energy[i, :, j, :], bits, ell)
    feasible = per <= instance.battery_capacity_j * (1.0 + 1e-9)
    return {
        "packet_size_bits": ell,
        "bits_per_assignment": bits.tolist(),
        "rbs_per_packet_by_mcs": [math.ceil(ell / b - 1e-9) for b in bits],
        "packet_fits_one_rb_at_top_mcs": bool(bits.max() >= ell - 1e-9),
        "packet_fits_all_rbs": fits_all,
        "lowest_mcs_able_to_carry_a_packet": lowest,
        "packet_energy_min_j": per.tolist(),
        "packet_energy_feasible_fraction": float(feasible.mean()),
        "users_never_servable": [j + 1 for j in range(instance.J) if not feasible[:, j].any()],
        "battery_capacity_j": float(instance.battery_capacity_j),
        "mean_harvest_j": float(np.mean(instance.harvest_j)),
    }


def _row(check, expression, value, unit, expected, passed, note=""):
    return {"check": check, "expression": expression, "value": value, "unit": unit, "expected": expected,
            "passed": bool(passed), "note": note}


def dimensional_report(params: ParameterSet) -> list[dict]:
    """Unit and magnitude checks of every quantity that enters Eq. (40) (one row per check)."""

    from fl_downlink import ofdma_milp as om

    tau = float(params.value("tti_tau"))
    rates, gammas = mcs_table(params)
    evidence = rate_reading_evidence()
    sigma_sc = thermal_noise_w(15e3, params.entry("noise_sigma2")["noise_figure_db"])
    printed_sigma = float(op.ARTICLE_PARAMETERS["noise_power_w"].value)
    sigma_rb = noise_power_w(params, "rb")
    spec = ScenarioSpec(seed=42, station="BS2", start_tti=int(params.data["partitions"]["exploration"]["first_tti"]),
                        T=3)
    instance, meta = build_instance(params, spec)
    enabled = instance.link_enabled[..., None]
    expected_energy = tau * instance.noise_power_w * instance.snr_thresholds[None, None, None, :] / np.where(
        instance.link_enabled, instance.gains, 1.0)[..., None]
    energy_ok = np.allclose(np.where(enabled, instance.energy_j, 0.0), np.where(enabled, expected_energy, 0.0))
    scaled = rescale_tau(instance, 2.5)
    tau_ok = (np.allclose(scaled.energy_j / scaled.harvest_j.max(), instance.energy_j / instance.harvest_j.max(),
                          equal_nan=True)
              and np.allclose(scaled.bits_per_assignment, instance.bits_per_assignment)
              and math.isclose(scaled.battery_capacity_j / scaled.harvest_j.max(),
                               instance.battery_capacity_j / instance.harvest_j.max()))
    data = instance.to_dict()
    data["noise_power_w"] *= 7.0
    data["harvest_j"] = (np.asarray(data["harvest_j"]) * 7.0).tolist()
    data["battery_capacity_j"] *= 7.0
    both = om.Eq40Instance.from_dict(data)
    noise_ok = np.allclose(both.energy_j / both.battery_capacity_j, instance.energy_j / instance.battery_capacity_j,
                           equal_nan=True)
    peak = harvest_powers(params, "calibrated")["peak_w"]
    ratio = battery_capacity_j(params, "calibrated") / (peak * tau)
    ell = float(params.value("packet_size"))
    loads = station_loads(params)
    reference = sum(loads[(params.entry("packet_size")["rule"]["reference_station"], u)] for u in _USERS)
    capacity = params.value("subcarriers_N") * tau * rates.max()
    target = float(params.data["calibration"]["target_capacity_fraction"])
    unit = energy_unit_for(instance)
    gamma_db = 10.0 * np.log10(gammas)
    large = np.asarray(meta["channel"]["large_scale_gain"])
    return [
        _row("rate reading (168 resource elements)", "r_m = floor(168 * efficiency_m)",
             evidence["matching_counts_floor"], "resource elements", [168],
             evidence["floor_matches_all"] and evidence["matching_counts_floor"] == [168],
             "TS 36.213 Table 7.2.3-1 and TS 36.211 Table 6.2.3-1 (12 x 7 x 2)"),
        _row("bits per assignment", "tau [s] * r_m [bit/s]", [float(x) for x in rates * tau], "bit",
             "printed r_m", np.allclose(rates * tau, _printed_rates())),
        _row("SNR thresholds are linear", "10 log10(gamma_m)", [round(float(x), 2) for x in gamma_db], "dB",
             "about -6 to 21 dB (LTE CQI range)", gamma_db.min() > -6 and gamma_db.max() < 21),
        _row("noise of one subcarrier", "-174 dBm/Hz + 10 log10(15 kHz) + 9 dB", sigma_sc, "W", printed_sigma,
             abs(sigma_sc / printed_sigma - 1.0) < 2e-3, "the article's sigma^2 is the noise of one 15 kHz subcarrier"),
        _row("noise per resource block", "12 * sigma^2(15 kHz)", sigma_rb, "W", 12 * sigma_sc,
             math.isclose(sigma_rb, 12 * sigma_sc, rel_tol=1e-9) and math.isclose(
                 sigma_rb, float(params.value("noise_sigma2")), rel_tol=1e-9),
             "rates are per resource block (180 kHz), so the noise must be too"),
        _row("energy per assignment", "e = tau [s] * sigma^2 [W] * gamma / alpha", [
            float(np.nanmin(instance.energy_j)), float(np.nanmax(instance.energy_j))], "J",
             "tau * required power (Eqs. (2)-(3))", energy_ok),
        _row("harvest energy per TTI", "H_i = P_i [W] * tau [s]", [float(instance.harvest_j.min()),
                                                                 float(instance.harvest_j.max())], "J",
             f"<= peak power x tau = {peak * tau:.4g} J", bool(np.all(instance.harvest_j <= peak * tau * (1 + 1e-12)))),
        _row("battery ratio", "B_max / (P_peak * tau)", ratio, "-", 208.0 / 112.0, math.isclose(ratio, 208.0 / 112.0),
             "hypothesis: the article's 208 mW and 112 mW convert to energy with the same tau"),
        _row("tau invariance", "rescale tau by 2.5 with energies = power x tau", 2.5, "-",
             "identical e/H, B/H and bits per assignment", tau_ok,
             "Eq. (40) depends on tau only through tau * r_m once energies are powers times tau"),
        _row("noise-harvest invariance", "multiply sigma^2, H and B_max by 7", 7.0, "-", "identical e/B_max", noise_ok,
             "only P_h / sigma^2 matters: the noise hypothesis and the harvest scale share one axis"),
        _row("packet fits the radio", "ell <= tau r_max and ell <= N tau r_max", ell, "bit",
             f"<= {rates.max() * tau:g} (one RB at MCS 15)", ell <= rates.max() * tau),
        _row("reference load equals the energy-limited capacity", "ell * lambda_ref / (f N tau r_max)",
             ell * reference / (target * capacity), "-", 1.0, abs(ell * reference / (target * capacity) - 1.0) < 0.01),
        _row("gain range", "median large-scale gain of the sample instance", float(np.median(large)), "-",
             "[1e-10, 1e-8] (article)", bool(1e-11 <= np.median(large) <= 1e-7),
             "TR 36.814 geometry with 14 dBi; per-instance draws vary"),
        _row("energy unit of the matrix", "B_max / u", float(instance.battery_capacity_j / unit), "-", "[100, 1000)",
             100 <= instance.battery_capacity_j / unit < 1000 or np.max(instance.harvest_j) / unit >= 100),
        _row("drop weight", "Omega = 1 + T sum_j F_j", int(instance.drop_weight), "-",
             f"> T sum F = {instance.T * int(instance.buffer_capacity.sum())}",
             instance.drop_weight > instance.T * int(instance.buffer_capacity.sum())),
    ]

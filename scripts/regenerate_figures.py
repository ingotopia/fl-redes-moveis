"""Redraw the main Stage I figures from stored results with the shared scientific style.

Nothing is retrained. Figures are rebuilt from the CSV tables and checkpoints
in ``results/``; the deterministic generator is re-run only where the original
figure showed simulated series (notebooks 01 and 05), and the regenerated
series is checked against the stored values. Each figure is written to
``figures/<experiment>/<name>.pdf`` (vector), ``.png`` (300 dpi) and ``.csv``
(the plotted values).

Usage (from the project root)::

    python scripts/regenerate_figures.py            # all figures
    python scripts/regenerate_figures.py 06 16      # only some experiments
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fl_downlink import checkpoints as ck  # noqa: E402
from fl_downlink import config  # noqa: E402
from fl_downlink import plotting as p  # noqa: E402
from fl_downlink.metrics import seed_level_interval  # noqa: E402

RESULTS = ROOT / "results"
OUT = ROOT / "figures"
UNIT = "packets per TTI"
FIGURES = {}


def figure(experiment: str):
    def register(function):
        FIGURES.setdefault(experiment, []).append(function)
        return function
    return register


def save(fig, experiment: str, name: str, data: pd.DataFrame) -> None:
    p.save_figure(fig, OUT / experiment / name, data=data)
    plt.close(fig)
    print(f"  figures/{experiment}/{name}.pdf")


def _label(model: str) -> str:
    return {"mlp": "MLP FedAvg", "ridge": "Ridge FedAvg", "MLP": "MLP FedAvg", "RIDGE": "Ridge FedAvg"}.get(model, model)


def _mstyle(model: str, **kw) -> dict:
    key = "mlp_fedavg_frozen" if model.lower().startswith("mlp") else "ridge_fedavg_frozen"
    style = p.model_style(key, **kw)
    style["label"] = _label(model if model in ("mlp", "ridge") else model.lower())
    style["markerfacecolor"] = style["color"]
    style["linestyle"] = "-" if key.startswith("mlp") else "--"
    return style


# ---------------------------------------------------------------------------
# 01 and 05: generator
# ---------------------------------------------------------------------------


def _simulated_series():
    from pytorchexample.data.ingarch import simulate_poisson_ingarch

    cfg = json.loads((RESULTS / "ingarch_validation" / "configuration.json").read_text())
    sim = simulate_poisson_ingarch(cfg["n_observations"], omega=cfg["omega"], alpha=cfg["alpha"], beta=cfg["beta"],
                                   burn_in=cfg["burn_in"], rng=np.random.default_rng(cfg["seed"]))
    stored = pd.read_csv(RESULTS / "ingarch_validation" / "predictions.csv")
    hold_out = sim.counts[cfg["training_observations"]:]
    if not np.array_equal(hold_out, stored["actual_arrivals"].to_numpy()):
        raise AssertionError("Regenerated series differs from the stored notebook 01 predictions.")
    return sim, cfg


@figure("01")
def ingarch_series():
    sim, cfg = _simulated_series()
    n = 150
    t = np.arange(1, n + 1)
    data = pd.DataFrame({"tti": t, "arrivals": sim.counts[:n], "intensity": sim.intensity[:n]})
    fig, ax = p.figure("double", aspect=0.34)
    ax.step(t, data["arrivals"], where="mid", label="Arrivals $A_t$", color=p.OKABE_ITO["black"], linewidth=0.8,
            marker="none")
    ax.plot(t, data["intensity"], label=r"Intensity $\lambda_t$", color=p.CATEGORICAL_ORDER[0], linestyle="--",
            marker="none")
    ax.axhline(cfg["omega"] / (1 - cfg["alpha"] - cfg["beta"]), label="Stationary mean", **p.REFERENCE_LINE)
    ax.set(xlabel="TTI", ylabel=f"Arrivals ({UNIT})", xlim=(1, n))
    p.legend_below(fig, ncol=3)
    save(fig, "01", "ingarch_counts_and_intensity", data)


@figure("01")
def ingarch_acf():
    sim, _ = _simulated_series()
    x = sim.counts.astype(float) - sim.counts.mean()
    lags = np.arange(1, 21)
    acf = np.array([np.dot(x[:-k], x[k:]) / np.dot(x, x) for k in lags])
    bound = 1.96 / np.sqrt(sim.counts.size)
    data = pd.DataFrame({"lag_tti": lags, "sample_acf": acf, "white_noise_bound_95": bound})
    fig, ax = p.figure("single", aspect=0.6)
    ax.vlines(lags, 0, acf, color=p.CATEGORICAL_ORDER[0], linewidth=1.2)
    ax.plot(lags, acf, "o", color=p.CATEGORICAL_ORDER[0], label="Sample autocorrelation")
    ax.axhspan(-bound, bound, color="#BBBBBB", alpha=0.35, linewidth=0, label="95 % white-noise band")
    ax.axhline(0, color="#333333", linewidth=0.6)
    ax.set(xlabel="Lag (TTIs)", ylabel="Autocorrelation", xticks=[1, 5, 10, 15, 20])
    ax.legend()
    save(fig, "01", "ingarch_autocorrelation", data)


@figure("05")
def station_means():
    from pytorchexample.data.dataset import DEFAULT_STATIONS, build_federated_datasets

    datasets = build_federated_datasets(seed=42)
    rows = []
    for station, ds in datasets.items():
        cfg = DEFAULT_STATIONS[station]
        for user in config.USER_IDS:
            y = ds.train.y[ds.train.user_ids == user]
            factor = np.linspace(cfg.min_user_load, cfg.max_user_load, cfg.n_users)[user - 1]
            rows.append({"station": station, "user": user, "empirical_mean": y.mean(),
                         "stationary_mean": cfg.omega * factor / (1 - cfg.alpha - cfg.beta)})
    data = pd.DataFrame(rows)
    fig, ax = p.figure("single", aspect=0.65)
    x = np.arange(len(config.STATION_IDS))
    for user, offset in zip(config.USER_IDS, (-0.18, 0.0, 0.18)):
        part = data[data.user == user]
        ax.plot(x + offset, part.empirical_mean, **{**p.USER_STYLES[user], "linestyle": "none",
                                                     "label": f"User {user} (empirical)"})
        ax.plot(x + offset, part.stationary_mean, linestyle="none", marker="_", markersize=10, color="#333333")
    ax.plot([], [], linestyle="none", marker="_", markersize=10, color="#333333", label="Stationary mean")
    ax.set(xticks=x, xticklabels=config.STATION_IDS, ylabel=f"Mean arrivals ({UNIT})", xlabel="Base station")
    ax.legend(fontsize=6.5)
    save(fig, "05", "mean_arrivals_by_station", data)


# ---------------------------------------------------------------------------
# 06: Flower integration (seed 42)
# ---------------------------------------------------------------------------


def _latest_run(model: str, rounds: int = 30) -> Path:
    runs = sorted((RESULTS / "flower_notebook").glob(f"*_{model}_r{rounds}_e3"))
    if not runs:
        raise FileNotFoundError(model)
    return runs[-1]


@figure("06")
def mae_by_round():
    frames = []
    for model in config.FEDERATED_MODELS:
        run = _latest_run(model)
        history = pd.read_csv(run / "validation_by_round.csv")
        frames.append(history.assign(model=model, run=run.name))
    data = pd.concat(frames)[["model", "run", "round", "global_mae_integer", "global_rmse_integer"]]
    fig, ax = p.figure("single", aspect=0.62)
    for model in config.FEDERATED_MODELS:
        part = data[data.model == model]
        ax.plot(part["round"], part["global_mae_integer"], markevery=3, **_mstyle(model))
    ax.set(xlabel="Federated round", ylabel=f"Validation MAE ({UNIT})", xlim=(1, 30))
    ax.legend()
    save(fig, "06", "validation_mae_by_round", data)


@figure("06")
def bias_by_station():
    from pytorchexample.data.dataset import build_federated_datasets

    datasets = build_federated_datasets(seed=42)
    rows = []
    for model in config.FEDERATED_MODELS:
        run = _latest_run(model)
        predictor = ck.build_predictor(model, ck.read_checkpoint_arrays(run / "global_model.npz"))
        for station, ds in datasets.items():
            mean = predictor.predict_mean(ds.validation.X)
            rows.append({"model": model, "run": run.name, "station": station,
                         "bias_continuous": float(np.mean(mean - ds.validation.y)),
                         "backend": ck.predictor_backend(predictor)})
    data = pd.DataFrame(rows)
    fig, ax = p.figure("single", aspect=0.62)
    x = np.arange(len(config.STATION_IDS))
    for model, offset in zip(config.FEDERATED_MODELS, (-0.08, 0.08)):
        part = data[data.model == model]
        ax.plot(x + offset, part.bias_continuous, **{**_mstyle(model), "linestyle": "none"})
    ax.axhline(0, **p.REFERENCE_LINE)
    ax.set(xticks=x, xticklabels=config.STATION_IDS, xlabel="Base station",
           ylabel=f"Bias of continuous forecasts ({UNIT})")
    ax.legend()
    save(fig, "06", "bias_by_station_round30", data)


@figure("06")
def mae_vs_communication():
    data = pd.read_csv(RESULTS / "flower_notebook" / "communication_proxy_30rounds.csv")
    data["cumulative_kib"] = data["Cumulative parameter bytes"] / 1024
    fig, ax = p.figure("single", aspect=0.62)
    for model in ("Ridge", "MLP"):
        part = data[data.Model == model]
        ax.plot(part.cumulative_kib, part["Global MAE"], markevery=3, **_mstyle(model.lower()))
    ax.set_xscale("log")
    ax.set(xlabel="Cumulative parameters exchanged (KiB, log scale)", ylabel=f"Validation MAE ({UNIT})")
    ax.legend()
    save(fig, "06", "mae_vs_communication", data)


# ---------------------------------------------------------------------------
# 07: heterogeneity
# ---------------------------------------------------------------------------

SCENARIO_ORDER = ["homogeneous", "moderate", "high"]


@figure("07")
def fedavg_penalty():
    data = pd.read_csv(RESULTS / "heterogeneity" / "statistics" / "summary_5seeds.csv")
    fig, ax = p.figure("single", aspect=0.62)
    x = np.arange(3)
    for model, offset in (("RIDGE", -0.06), ("MLP", 0.06)):
        part = data[data.Model == model].set_index("Scenario").loc[SCENARIO_ORDER]
        ax.errorbar(x + offset, part.Gap_mean_pct, yerr=part.Gap_sd_pp, **_mstyle(model))
    ax.axhline(0, **p.REFERENCE_LINE)
    ax.set(xticks=x, xticklabels=[s.capitalize() for s in SCENARIO_ORDER], xlabel="Heterogeneity scenario",
           ylabel="FedAvg MAE penalty versus local (%)")
    ax.legend(title="Mean ± SD over 5 seeds", title_fontsize=6.5)
    save(fig, "07", "fedavg_penalty_by_scenario", data)


@figure("07")
def local_bias():
    data = pd.read_csv(RESULTS / "heterogeneity" / "statistics" / "local_bias_summary.csv")
    fig, ax = p.figure("single", aspect=0.62)
    x = np.arange(3)
    for model, offset in (("RIDGE", -0.06), ("MLP", 0.06)):
        part = data[data.Model == model].set_index("Scenario").loc[SCENARIO_ORDER]
        ax.errorbar(x + offset, part.MAB_mean, yerr=part.MAB_sd, **_mstyle(model))
    ax.set(xticks=x, xticklabels=[s.capitalize() for s in SCENARIO_ORDER], xlabel="Heterogeneity scenario",
           ylabel=f"Mean |station bias| of FedAvg ({UNIT})")
    ax.legend(title="Mean ± SD over 5 seeds", title_fontsize=6.5)
    save(fig, "07", "station_bias_by_scenario", data)


# ---------------------------------------------------------------------------
# 10-13: nonlinear generator and gamma sweep
# ---------------------------------------------------------------------------


@figure("10")
def flower_rounds_linear_nonlinear():
    history = pd.read_csv(RESULTS / "flower_nonlinear" / "historico_rodadas.csv")
    data = history.groupby(["cenario", "modelo", "rodada"]).MAE.agg(["mean", "min", "max"]).reset_index()
    data.columns = ["scenario", "model", "round", "mae_mean", "mae_min", "mae_max"]
    fig, axes = p.figure("double", aspect=0.3, ncols=2, sharey=True)
    for ax, scenario, title in zip(axes, ("linear", "nonlinear"), ("Linear generator", "Nonlinear generator (γ = 0.90)")):
        for model in ("RIDGE", "MLP"):
            part = data[(data.scenario == scenario) & (data.model == model)]
            style = _mstyle(model)
            ax.fill_between(part["round"], part.mae_min, part.mae_max, color=style["color"], alpha=0.15, linewidth=0)
            ax.plot(part["round"], part.mae_mean, markevery=3, **style)
        ax.set(title=title, xlabel="Federated round", xlim=(1, 30))
    axes[0].set_ylabel(f"Validation MAE ({UNIT})")
    axes[1].legend(title="Mean of 5 seeds; band: min–max", title_fontsize=6.5)
    save(fig, "10", "flower_mae_by_round", data)


@figure("10")
def paired_difference():
    data = pd.read_csv(RESULTS / "flower_nonlinear" / "interacao_pareada.csv")
    fig, ax = p.figure("single", aspect=0.75)
    for _, row in data.iterrows():
        ax.plot([0, 1], [row.linear, row.nonlinear], color=p.CATEGORICAL_ORDER[0], marker="o", linewidth=1.0,
                linestyle="-")
    # label positions spread apart where seeds end close together
    ordered = data.sort_values("nonlinear")
    positions, last = [], -np.inf
    span = float(np.ptp(data[["linear", "nonlinear"]].to_numpy()))
    for value in ordered.nonlinear:
        last = max(value, last + 0.06 * span)
        positions.append(last)
    for (_, row), y in zip(ordered.iterrows(), positions):
        ax.annotate(f"seed {int(row.seed)}", (1, row.nonlinear), xytext=(1.06, y), textcoords="data",
                    va="center", fontsize=6.5, arrowprops={"arrowstyle": "-", "color": "#999999", "linewidth": 0.5})
    ax.axhline(0, **p.REFERENCE_LINE)
    ax.set(xticks=[0, 1], xticklabels=["Linear", "Nonlinear (γ = 0.90)"], xlim=(-0.2, 1.35),
           ylabel="MAE(MLP) − MAE(Ridge) (packets per TTI)")
    save(fig, "10", "paired_mlp_minus_ridge_by_seed", data)


@figure("11")
def nonlinear_benchmark():
    data = pd.read_csv(RESULTS / "statistical_vs_flower" / "summary_all_models.csv")
    names = {"oracle_known_parameters_median": "Oracle (true parameters), median",
             "ingarch_nonlinear_fitted_median": "Nonlinear INGARCH, median",
             "ingarch_nonlinear_fitted_round": "Nonlinear INGARCH, rounded mean",
             "ingarch_linear_fitted_median": "Linear INGARCH, median",
             "ingarch_linear_fitted_round": "Linear INGARCH, rounded mean",
             "Flower FedAvg Mlp": "MLP FedAvg (Flower)", "Flower FedAvg Ridge": "Ridge FedAvg (Flower)",
             "persistence": "Persistence", "historical_mean": "Historical mean"}
    data = data[data.scenario == "nonlinear"].sort_values("mae_mean").assign(label=lambda d: d.model.map(names))
    fig, ax = p.figure("single", aspect=0.75)
    for i, (_, row) in enumerate(data.iterrows()):
        oracle = row.model.startswith("oracle")
        ax.errorbar(row.mae_mean, i, xerr=row.mae_sd, linestyle="none", marker="o",
                    color="#777777" if oracle else p.CATEGORICAL_ORDER[0],
                    markerfacecolor="white" if oracle else p.CATEGORICAL_ORDER[0])
    y = np.arange(len(data))
    ax.set(yticks=y, yticklabels=data.label, xlabel=f"Validation MAE ({UNIT}); mean ± SD, 5 seeds",
           title="Nonlinear generator (γ = 0.90); hollow = idealised oracle")
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    save(fig, "11", "nonlinear_benchmark_mae", data)


@figure("12")
def gap_uncertainty():
    data = pd.read_csv(RESULTS / "nonlinear_reliability" / "paired_reliability.csv")
    data = data[data.comparator == "ingarch_nonlinear_fitted_median"]
    fig, ax = p.figure("single", aspect=0.34)
    y = np.arange(len(data))
    for i, (_, row) in enumerate(data.iterrows()):
        style = _mstyle(row.model.split()[-1].lower())
        ax.errorbar(row.mean_delta_mae, i, xerr=[[row.mean_delta_mae - row.ci95_lower], [row.ci95_upper - row.mean_delta_mae]],
                    color=style["color"], marker=style["marker"], linestyle="none")
    ax.set(yticks=y, yticklabels=[_label(m.split()[-1].lower()) for m in data.model],
           xlabel="MAE gap to nonlinear INGARCH (packets per TTI); mean and 95 % CI")
    ax.set_xlim(left=0)
    ax.set_ylim(-0.6, len(data) - 0.4)
    ax.invert_yaxis()
    save(fig, "12", "gap_to_nonlinear_ingarch", data)


@figure("13")
def gap_by_gamma():
    data = pd.read_csv(RESULTS / "gamma_sensitivity" / "full" / "paired_summary_by_gamma.csv")
    data = data[data.comparator == "ingarch_nonlinear_fitted_median"]
    fig, ax = p.figure("single", aspect=0.62)
    for model in ("Flower FedAvg Ridge", "Flower FedAvg Mlp"):
        part = data[data.model == model].sort_values("gamma")
        style = _mstyle(model.split()[-1].lower())
        ax.fill_between(part.gamma, part.ci95_lower, part.ci95_upper, color=style["color"], alpha=0.15, linewidth=0)
        ax.plot(part.gamma, part.mean_delta_MAE, **style)
    ax.set(xlabel="Fixed nonlinearity coefficient γ", ylabel="MAE gap to INGARCH (packets per TTI)")
    ax.legend(title="Mean of 5 seeds; band: 95 % CI", title_fontsize=6.5)
    save(fig, "13", "gap_to_ingarch_by_gamma", data)


# ---------------------------------------------------------------------------
# 14-16: drift and adaptation
# ---------------------------------------------------------------------------


@figure("14")
def gradual_mae_by_window():
    data = pd.read_csv(RESULTS / "gradual_gamma_drift" / "full" / "window_summary.csv")
    data = data[data.model.isin(["Flower FedAvg MLP_frozen", "Flower FedAvg RIDGE_frozen"])]
    fig, ax = p.figure("single", aspect=0.8)
    for model, key in (("Flower FedAvg RIDGE_frozen", "ridge"), ("Flower FedAvg MLP_frozen", "mlp")):
        for mode in ("stationary", "gradual"):
            part = data[(data.model == model) & (data["mode"] == mode)]
            style = _mstyle(key)
            style.update(linestyle="-" if mode == "gradual" else ":",
                         markerfacecolor=style["color"] if mode == "gradual" else "white",
                         label=f"{_label(key)} — {mode}")
            ax.plot(part.window, part.mae_mean, **style)
    ax.set(xlabel="Validation window (150 TTIs)", ylabel=f"MAE of frozen models ({UNIT})", xticks=range(1, 6))
    p.legend_below(fig, ncol=2)
    save(fig, "14", "frozen_mae_by_window_gradual", data)


def _gain_plot(source: Path, experiment: str, name: str, change_line: float | None = None):
    data = pd.read_csv(source)
    fig, ax = p.figure("single", aspect=0.62)
    for model, offset in (("ridge", -0.05), ("mlp", 0.05)):
        part = data[data.model == model]
        ax.errorbar(part.window + offset, part.gain, yerr=part.gain_sd, **_mstyle(model))
    ax.axhline(0, **p.REFERENCE_LINE)
    if change_line:
        ax.axvline(change_line, color="#555555", linewidth=0.8, linestyle="-.")
    ax.set(xlabel="Validation window (150 TTIs)", ylabel="MAE gain, frozen − updated (packets per TTI)",
           xticks=range(1, 6))
    ax.legend(title="Mean ± SD over 5 seeds", title_fontsize=6.5)
    save(fig, experiment, name, data)


@figure("14b")
def gradual_gain():
    _gain_plot(RESULTS / "gradual_gamma_adaptation" / "full" / "window_summary.csv", "14b", "update_gain_by_window_gradual")


@figure("15a")
def abrupt_penalty():
    data = pd.read_csv(RESULTS / "abrupt_gamma_drift" / "full" / "window_summary.csv")
    data = data[data.model.isin(["Flower FedAvg MLP_frozen", "Flower FedAvg RIDGE_frozen"])]
    wide = data.pivot_table(index=["model", "window"], columns="mode", values="mae_mean").reset_index()
    wide["penalty"] = wide["abrupt"] - wide["stationary"]
    fig, ax = p.figure("single", aspect=0.62)
    for model, key in (("Flower FedAvg RIDGE_frozen", "ridge"), ("Flower FedAvg MLP_frozen", "mlp")):
        part = wide[wide.model == model]
        ax.plot(part.window, part.penalty, **_mstyle(key))
    ax.axhline(0, **p.REFERENCE_LINE)
    ax.axvline(3, color="#555555", linewidth=0.8, linestyle="-.")
    low, high = ax.get_ylim()
    ax.annotate("change at TTI 3876\n(inside window 3)", (3, low + 0.55 * (high - low)), xytext=(-4, 0),
                textcoords="offset points", ha="right", fontsize=6.5)
    ax.set(xlabel="Validation window (150 TTIs)", ylabel="Abrupt − stationary MAE (packets per TTI)", xticks=range(1, 6))
    ax.legend()
    save(fig, "15a", "frozen_penalty_by_window_abrupt", wide)


@figure("15b")
def abrupt_gain():
    _gain_plot(RESULTS / "abrupt_gamma_adaptation" / "full" / "window_summary.csv", "15b",
               "update_gain_by_window_abrupt", change_line=3.5)


@figure("16")
def gains_abrupt_vs_stationary():
    stationary = pd.read_csv(RESULTS / "stationary_gamma_adaptation" / "full" / "window_comparison.csv")
    data = stationary.groupby(["scenario", "model", "window"]).gain.mean().reset_index()
    fig, ax = p.figure("double", aspect=0.32)
    for model in ("mlp", "ridge"):
        for scenario in ("abrupt", "stationary"):
            part = data[(data.model == model) & (data.scenario == scenario)]
            if part.empty:
                continue
            style = _mstyle(model)
            style.update(linestyle="-" if scenario == "abrupt" else ":",
                         markerfacecolor=style["color"] if scenario == "abrupt" else "white",
                         label=f"{_label(model)} — {'abrupt change' if scenario == 'abrupt' else 'stationary control'}")
            ax.plot(part.window, part.gain, **style)
    ax.axhline(0, **p.REFERENCE_LINE)
    ax.axvline(3.5, color="#555555", linewidth=0.8, linestyle="-.")
    ax.annotate("first window entirely after the change", (3.55, ax.get_ylim()[1]), xytext=(2, -8),
                textcoords="offset points", fontsize=6.5)
    ax.set(xlabel="Validation window (150 TTIs)", ylabel="MAE gain, frozen − updated (packets per TTI)",
           xticks=range(1, 6))
    ax.legend(ncol=2, fontsize=6.5, loc="upper left")
    save(fig, "16", "update_gain_abrupt_vs_stationary", data)


@figure("16")
def extra_benefit():
    per_seed = pd.read_csv(RESULTS / "stationary_gamma_adaptation" / "full" / "paired_extra_benefit_by_seed.csv")
    stored = pd.read_csv(RESULTS / "stationary_gamma_adaptation" / "full" / "stationary_control_summary.csv").set_index("model")
    rows = []
    for model in ("mlp", "ridge"):
        summary = seed_level_interval(per_seed[per_seed.model == model].extra_benefit)
        if not (np.isclose(summary["mean"], stored.loc[model, "mean_extra_benefit"])
                and np.isclose(summary["ci_low"], stored.loc[model, "ci95_lower"])
                and np.isclose(summary["ci_high"], stored.loc[model, "ci95_upper"])):
            raise AssertionError("Recomputed interval differs from the stored notebook 16 summary.")
        rows.append({"quantity": _label(model), **summary})
    wide = per_seed.pivot(index="seed", columns="model", values="extra_benefit")
    rows.append({"quantity": "Difference MLP − Ridge", **seed_level_interval(wide["mlp"] - wide["ridge"])})
    data = pd.DataFrame(rows)
    fig, ax = p.figure("single", aspect=0.5)
    markers = {0: ("mlp", "o"), 1: ("ridge", "s"), 2: (None, "D")}
    for i, row in data.iterrows():
        model, marker = markers[i]
        colour = _mstyle(model)["color"] if model else p.OKABE_ITO["black"]
        ax.errorbar(row["mean"], i, xerr=[[row["mean"] - row.ci_low], [row.ci_high - row["mean"]]],
                    color=colour, marker=marker, linestyle="none")
    ax.axvline(0, **p.REFERENCE_LINE)
    ax.set(yticks=range(len(data)), yticklabels=data.quantity,
           xlabel="Additional adaptive benefit (MAE reduction, packets per TTI)\nmean and exploratory 95 % CI, 5 seeds")
    ax.invert_yaxis()
    save(fig, "16", "extra_benefit_ci", data)


def main(selected: list[str]) -> int:
    p.use_style()
    for experiment, functions in FIGURES.items():
        if selected and experiment not in selected:
            continue
        print(f"Experiment {experiment}:")
        for function in functions:
            function()
    print("Done. No model was retrained; stored results were only read.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

# Results

Historical folders hold the outputs of notebooks 01–16 exactly as they were
produced; they are listed with SHA-256 in
`provenance/historical_artefacts_sha256.csv` and must not be edited, renamed
or regenerated. Some file names and reports inside them are in Portuguese;
they are kept unchanged because notebooks read them by name. Absolute paths
recorded inside tables and metadata (`C:\Users\...`, `/home/...`) document
where runs were executed; read them with
`fl_downlink.checkpoints.portable_results_path`.

## Historical (Stage I, notebooks 01–16)

| Folder | Notebook | Content |
|---|---|---|
| `ingarch_validation/` | 01 | INGARCH estimates and baseline predictions |
| `mlp_validation/` | 03 | MLP configuration sweeps and manual FedAvg |
| `flower_ridge/`, `flower_mlp/` | default `flwr run` | last default server output (`global_model.npz`, `validation_by_round.csv`) |
| `flower_notebook/` | 06 | timestamped Flower runs (3 and 30 rounds), communication proxy |
| `heterogeneity/` | 07 | homogeneous / moderate / high scenarios, local, centralised and FedAvg |
| `ingarch_benchmark/` | 08 | seed-42 benchmark (`metricas_validacao.csv`, `auditoria.json`) |
| `nonlinear_ingarch/` | 09 | manual FedAvg under the nonlinear generator |
| `flower_nonlinear/` | 10 | 20 Flower runs (linear / nonlinear × Ridge / MLP × 5 seeds) — **γ = 0 checkpoints reused by 13–17** |
| `statistical_vs_flower/` | 11 | fitted INGARCH families versus Flower; fit cache |
| `nonlinear_reliability/` | 12 | seed-level uncertainty of the benchmark gap |
| `gamma_sensitivity/` | 13, 13b | 110-configuration γ sweep, run registry, training-only INGARCH fit cache, Windows failure diagnostics |
| `gradual_gamma_drift/` | 14 | frozen models under gradual drift; validation trajectories used by 17 |
| `gradual_gamma_adaptation/` | 14b | 40 warm-start updates, staged Flower app, lineage |
| `abrupt_gamma_drift/` | 15A | frozen models under the abrupt change; validation trajectories used by 17 |
| `abrupt_gamma_adaptation/` | 15B | 40 warm-start updates, staged Flower app, lineage |
| `stationary_gamma_adaptation/` | 16 | 20 stationary-control updates and paired comparison |

Inside the adaptation folders, `runs/seed_<s>/<model>/update_after_window_<w>/`
holds each update; folders ending in `_previous_<timestamp>` are preserved
failed or incompatible attempts and are not results.

## New (Stage I completion, 23 November 2026)

| Folder | Produced by | Content |
|---|---|---|
| `stage1_audit/` | `scripts/audit_flower_runs.py` | per-run participation and integrity audit of experiments 13, 14b, 15b and 16 |
| `multi_step_forecasting/` | notebook 17 | three-step forecasts (optimiser and evaluation tables), metrics by horizon, consistency checks (files below) |
| `buffer_simulation/` | notebook 18 | simulation design, run and per-user summaries, checks, interface check (files below) |
| `milp_formulation/` | notebook 19 | worked examples, exhaustive and simulator checks of the MILP formulation, HiGHS cross-check (files below) |
| `eq40_offline/` | notebook 20 | offline Eq. (40) runs: `exploratory/<run_id>/` (Part A checks and Part B blocks, each with `runs.csv`, trajectories, logs and a manifest); `candidates/` reserved for Part C after the protocol freeze (files below) |
| `eq40_online/` | notebook 20b | online (rolling-horizon) Eq. (40) runs of Phase A: `exploratory/<run_id>/<stage>/` with `runs.csv`, `decisions.csv`, `regret.csv`, `trajectories.npz` and a manifest (files below) |

### `multi_step_forecasting/` (notebook 17)

| File | Content |
|---|---|
| `optimiser_forecasts_<scenario>.csv.gz` | Forecasts for the optimiser: `scenario, seed, bs_id, user_id, model, checkpoint_id, checkpoint_cutoff_tti, origin_tti, target_tti, horizon, forecast, forecast_count` (full precision, **no realised arrivals**); 807,840 rows per scenario |
| `evaluation_observed_arrivals.csv.gz` | Realised arrivals by `scenario, seed, bs_id, user_id, target_tti` for TTIs 3501–4250 (evaluation only); `fl_downlink.forecasting.load_evaluation_table(scenario)` joins it to the forecasts |
| `metrics_by_horizon.csv`, `metrics_by_horizon_station.csv` | Pooled MAE, RMSE and bias by scenario, model and horizon (and base station) |
| `paired_horizon_growth.csv`, `paired_model_contrasts.csv` | Seed-level paired comparisons with 95 % t intervals |
| `recursion_fixed_points.csv` | Fixed point of the recursion for every federated checkpoint used |
| `checkpoints_used.csv` | Checkpoints with experiment, condition, cutoff TTI, SHA-256 and relative path |
| `h1_consistency.csv`, `temporal_checks.csv`, `diagnostics.csv` | Consistency with the stored one-step predictions, leakage and temporal checks, per-model diagnostics |
| `manifest.json` | Versions, predictor backend, frozen-protocol digests, row counts and SHA-256 of every file above |

The realised arrivals are kept in a separate file so that nothing the
optimiser reads can contain them, and so that the 2.4 million forecasts are
not stored twice.

### `buffer_simulation/` (notebook 18)

| File | Content |
|---|---|
| `design.csv` | Capacity, buffer sizes, planning rates and realised loads for each (seed, station, load, buffer size) |
| `run_summaries.csv` | One row per run (1,920): operational metrics and the result of every consistency check |
| `user_summaries.csv` | One row per run and user: arrivals, transmissions, drops, queues and delays |
| `pooled_summary.csv`, `per_user_policy_comparison.csv` | Metrics pooled over the 15 base stations |
| `burst_overflow_low_load.csv`, `change_effect.csv`, `dispersion_by_period.csv` | Analyses of losses at low load and around the abrupt change |
| `consistency_checks.csv`, `saturation_check.csv` | Checks of section 7 of the notebook |
| `interface_check_epochs.csv`, `interface_checks.csv` | Closed-loop record and checks of the rolling-horizon interface (forecasts from `multi_step_forecasting/`) |
| `manifest.json` | Versions, design constants, protocol digests, row counts and SHA-256 of every file above, and of the forecast file used |

### `milp_formulation/` (notebook 19)

| File | Content |
|---|---|
| `examples.json` | The worked examples (hand-checked instance, relaxed and equal-weight counterexamples, horizon example) and the real-epoch instance, with their optima |
| `linearisation_check.csv` | Exhaustive enumeration of integer points: points checked, feasible points, mismatches with tail drop |
| `weight_check.csv` | Sufficient-weight and equal-weight checks on 60 random instances |
| `simulator_consistency.csv` | Planned dynamics versus `BufferSimulator`; conservation, limits and capacity with continuous forecasts |
| `highs_crosscheck.csv` | Two-stage lexicographic solves with HiGHS (SciPy) compared with enumeration |
| `model_rows_example.csv` | The full constraint matrix of the one-user, two-step example |
| `manifest.json` | Versions, protocol digests, hash of the forecast file used, SHA-256 of every file above |

### `eq40_offline/` (notebook 20)

Exploratory runs of the supervisor's offline Eq. (40) with the parameters of
`config/stage2/eq40_offline_v1.json` (draft, pending supervisor review); not
publication results. One folder per execution, `exploratory/<run_id>/`
(`<UTC time>-<solver>`). Two executions are stored: `20261203T214646Z-cplex`,
CPLEX 22.2.0.0 at the full level in WSL2 (the main one), and
`sandbox-highs-quick`, HiGHS at the reduced quick level in the development
sandbox (the cross-check):

| File | Content |
|---|---|
| `parameter_table.csv`, `rate_reading.csv`, `dimensional_report.csv`, `traffic_and_buffers.csv`, `presolve_checks.csv`, `consistency_checks.json` | Part A: parameters, the r_m = floor(168 x efficiency) test, unit checks, loads and buffers, transmission checks, acceptance evidence |
| `<block>/runs.csv` | one row per solve (73 fields: instance digest and factors, solver data, drops, backlog, throughput, energy, battery, binding resources, verification) |
| `<block>/trajectories/<run_id>.json` | per-TTI queues, drops, service, battery (solver and canonical replay), harvest, allocations, instance metadata and the solve record |
| `<block>/logs/` | CPLEX logs (CPLEX runs only) |
| `<block>/manifest.json`, `manifest.json` | configuration digest, solver protocol, environment, git state, file digests; acceptance checks |
| `runs_all.csv`, `summary.csv`, `sensitivity_vs_baseline.csv`, `acceptance.csv` | Part B summaries and the acceptance criteria |
| `figures/` | channel gains, energy scale, incremental horizons, trajectory example, solve times (PDF, PNG and CSV) |

### `eq40_online/` (notebook 20b)

Exploratory online runs of Phase A (revision of 6 December 2026) with
`config/stage2/eq40_online_v1.json` (draft), which pins the offline
configuration by digest; not publication results. One folder per execution,
`exploratory/<run_id>/`, with one subfolder per stage (`s0_timing`,
`s1_energy`, `s2_value_of_information`, `s3_offline_reference`, `s4_regret`,
`s5_sensitivity/<variant>`). `sandbox-highs-pilot` is the development pilot
run with HiGHS in the sandbox (single seed and window); registered runs use
CPLEX in WSL2.

| File | Content |
|---|---|
| `<stage>/runs.csv` | one row per (case, policy): case factors, offered load, drops, backlog, served, energy indicators, corrections, solve statistics, truth and run digests |
| `<stage>/decisions.csv` | one row per decision epoch: solver status, objective, bound, gap, wall time, ticks (CPLEX), window digest, fallback flag |
| `<stage>/regret.csv` | first-decision regret per epoch (stage 4 only) |
| `<stage>/trajectories.npz` | per-TTI arrays keyed `<case>/<policy>/<field>` (arrivals, drops, service, queues, battery, energy, executed allocation) |
| `<stage>/manifest.json` | configuration digests, solver settings, environment, git state, code and file SHA-256 |
| `s1_energy/energy.csv`, `s3_offline_reference/offline.csv` | energy certificate and LQF outcomes by energy factor; offline optimum over the first 24 TTIs |
| `verification.csv` | every stored run re-checked against Eq. (40) on rebuilt realised data (written by notebook 20b) |
| `figures/` | energy certificate and value of information (PDF, PNG and CSV) |


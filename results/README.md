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
| `multi_step_forecasting/` | notebook 17 | three-step forecasts (optimiser and evaluation tables), metrics by horizon, consistency checks |
| `buffer_simulation/` | notebook 18 | simulator scenarios, policy summaries, sensitivity tables, integration check |

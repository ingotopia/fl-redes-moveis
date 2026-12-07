# Notebook index

All notebooks are in `notebooks/`. Notebooks 01–16 are historical records:
their code cells and outputs are unchanged and documentation was added in
Markdown cells. Notebooks 17 and 18 are new in the Stage I completion; notebook 19
opens Stage II. Notebook 20 runs the offline Eq. (40) experimental protocol (exploratory),
and notebook 21 is a structure only (not executed).

| No. | Notebook | Question | Starts Flower? | Main outputs |
|---|---|---|---|---|
| 01 | `01_ingarch.ipynb` | Does the Poisson INGARCH(1,1) generator behave as configured? | no | `results/ingarch_validation/` |
| 02 | `02_ridge.ipynb` | Local, centralised and manual-FedAvg polynomial Ridge: degree, regularisation, epochs | no | printed tables |
| 03 | `03_mlp.ipynb` | MLP architecture, learning rate, epochs, seeds; manual FedAvg | no | `results/mlp_validation/` |
| 05 | `05_dataset.ipynb` | Windows, splits and per-BS datasets used by the Flower clients | no | figures only |
| 06 | `06_flower.ipynb` | Real Flower integration of Ridge and MLP (3 and 30 rounds), checkpoint audit | **yes (no cache)** | `results/flower_notebook/` |
| 07 | `07_heterogeneity.ipynb` | Effect of BS traffic heterogeneity on FedAvg versus local and centralised training | **yes (no cache)** | `results/heterogeneity/` |
| 08 | `08_benchmark_ingarch.ipynb` | Training-fitted INGARCH and simple baselines versus Flower checkpoints (seed 42) | no | `results/ingarch_benchmark/` |
| 09 | `09_nonlinear_ingarch.ipynb` | Sensitivity of Ridge and MLP (manual FedAvg) to a nonlinear generator, γ = 0.90 | no | `results/nonlinear_ingarch/` |
| 10 | `10_flower_verificacao.ipynb` | Does the linear-versus-nonlinear result hold in real Flower runs (5 seeds)? | **yes (skips completed)** | `results/flower_nonlinear/` |
| 11 | `11_statistical_vs_flower.ipynb` | Fitted linear and nonlinear INGARCH versus Flower models | no | `results/statistical_vs_flower/` |
| 12 | `12_nonlinear_reliability.ipynb` | Seed-level uncertainty of the gap to the nonlinear INGARCH benchmark | no | `results/nonlinear_reliability/` |
| 13 | `13_gamma.ipynb` | Fixed-γ sweep 0.0–1.0 (110 Flower configurations) | **yes (strict cache)** | `results/gamma_sensitivity/` |
| 13b | `13b_paired_endpoint_analysis.ipynb` | Paired change of the benchmark gap between γ = 0 and γ = 1 | no | `results/gamma_sensitivity/` |
| 14 | `14_gradual_gamma_drift.ipynb` | Frozen models under a gradual γ drift (phase A) | no | `results/gradual_gamma_drift/` |
| 14b | `14b_gradual_gamma_adaptation.ipynb` | Federated periodic adaptation under gradual drift — first (Windows) version | yes | superseded, see below |
| 14b | `14b_seed42_diagnostics_and_full_pilot.ipynb` | Diagnostics of the seed-42 pilot update | yes | `results/gradual_gamma_adaptation/diagnostics/` |
| 14b | `14b_wsl2_safe_resume.ipynb` | Completion of 14b in WSL2 with lineage audit (**canonical 14b results**) | **yes (strict cache)** | `results/gradual_gamma_adaptation/` |
| 15A | `15a_abrupt_gamma_drift.ipynb` | Frozen models under an abrupt change of γ at TTI 3876 | no | `results/abrupt_gamma_drift/` |
| 15B | `15b_abrupt_gamma_adaptation.ipynb` | Federated adaptation after the abrupt change (saved without outputs) | **yes (strict cache)** | `results/abrupt_gamma_adaptation/` |
| 16 | `16_stationary_updated_control.ipynb` | Same update protocol on the stationary control; extra benefit under change | **yes (strict cache)** | `results/stationary_gamma_adaptation/` |
| 17 | `17_multi_step_forecasting.ipynb` | How do errors evolve from one to three TTIs ahead? | no | `results/multi_step_forecasting/` |
| 18 | `18_buffer_simulation.ipynb` | How do losses and delays respond to load, buffer size, arrival variability and simple rules? Rolling-horizon interface check | no | `results/buffer_simulation/` |
| 19 | `19_milp_mathematical_formulation.ipynb` | Does the MILP describe the simulated buffers exactly? Formulation, exact tail drop, lexicographic objective, validation without CPLEX | no | `results/milp_formulation/` |
| 20 | `20_milp_buffer_management.ipynb` | Offline Eq. (40a)–(40p) with CPLEX: parameter protocol (`docs/stage2-experimental-parameters.md`), consistency tests (Part A), exploratory runs on the training partition (Part B); publication candidates locked (Part C); acceptance criteria B1–B7 and P1–P7 | `results/eq40_offline/exploratory/<run_id>/` | — |
| 20b | `20b_online_value_of_information.ipynb` | Phase A of the revision of 6 December 2026: online Eq. (40) controller (plan at the end of t for t+1..t+H, execute t+1), energy certificate, traffic and buffer stress, value of knowing arrivals (no forecaster), staged execution (`EQ40_ONLINE_STAGES`); see `docs/stage2-online-phase-a.md` | `results/eq40_online/exploratory/<run_id>/` | — |
| 21 | `21_predictive_buffer_evaluation.ipynb` | *Structure only:* evaluation of forecast-driven decisions against rules and an oracle | — | — |

Notes:

* Notebook 04 (`04_results.ipynb`) was an empty file (0 bytes, not a valid
  notebook) and was removed.
* The three 14b notebooks are kept because each one holds part of the
  execution record. The canonical 14b results (40 updates, five seeds) are in
  `results/gradual_gamma_adaptation/full/`, produced through
  `14b_wsl2_safe_resume.ipynb`; 27 of the 40 updates were trained on Windows
  by the first version and validated, not retrained, after the migration.
* Notebook 15B was saved without outputs; its complete results are in
  `results/abrupt_gamma_adaptation/full/` (see `protocol.json` and
  `SUMMARY_FOR_ADVISOR.md` there).
* Notebooks 01–07, 09 and 10 originally had no Markdown; 08 had Portuguese
  Markdown, now translated.

# Federated forecasting of downlink packet arrivals

Research code for **Stage I** of a study on forecasting packet arrivals to the
downlink buffers of mobile base stations with horizontal federated learning.
Three simulated base stations (BS1–BS3), each serving three users, train shared
Ridge and multilayer-perceptron (MLP) forecasters with sample-weighted FedAvg
(McMahan et al., 2017) in [Flower](https://flower.ai/). Arrivals are synthetic
counts from linear and nonlinear Poisson INGARCH(1,1) processes, including
gradual and abrupt changes of the traffic dynamics.

Stage I is complete: notebooks 01–16 hold the historical experiments,
notebook 17 extends the forecasters to three transmission time intervals
(TTIs), and notebook 18 provides the discrete buffer simulator on which the
Stage II mixed-integer linear programme (MILP, IBM ILOG CPLEX) will act.
Stage II has started: notebook 19 states the auxiliary buffer sub-model, and
the supervisor's full Eq. (40) (OFDMA, MCS, channel gains, energy harvesting,
battery and finite buffers) is implemented for the offline case in
`fl_downlink/ofdma_milp.py`, verified with HiGHS and exhaustive enumeration,
with CPLEX as the main solver
([report](docs/eq40-implementation-report.md)). Notebook 20 runs the offline
Eq. (40) experimental protocol: literature-grounded parameters in a versioned
configuration ([parameters](docs/stage2-experimental-parameters.md)),
consistency tests and exploratory runs. Notebook 21 (evaluation) is a
structure only.

> **Frozen protocol.** `pyproject.toml` and every file in `pytorchexample/`
> are kept byte-identical to the versions that produced the historical
> results. Notebooks 13, 14b and 15b hash those bytes to decide whether a
> cached Flower run can be reused; editing them (even a comment) would make
> those notebooks retrain on re-execution. New code lives in `fl_downlink/`.
> `tests/integration/test_historical_provenance.py` fails if a frozen file
> changes. Details: [docs/reproducibility.md](docs/reproducibility.md).

## Repository layout

| Path | Content |
|---|---|
| `pytorchexample/` | Frozen Flower application: data generators (`data/`), Ridge and MLP models (`models/`), `task.py`, `client_app.py`, `server_app.py`, `metrics.py`. |
| `fl_downlink/` | Stage I completion toolkit (configuration, provenance, checkpoints, audits, metrics, multi-step forecasting, buffer simulator, rolling-horizon loop, auxiliary MILP sub-model, the full Eq. (40) MILP with CPLEX and HiGHS adapters, the base-article parameter registry, the CPLEX runtime check, the Stage II scenario builder and experiment records, plotting style). |
| `config/stage2/` | Versioned parameter configuration of the offline Eq. (40) experiments (draft, pending supervisor review). |
| `notebooks/` | Experiments 01–16 (historical, documented, code and outputs unchanged), 17 (multi-step forecasting), 18 (buffer simulation), 19 (MILP formulation) and the structures of 20–21. Index: [docs/notebooks.md](docs/notebooks.md). |
| `results/` | Historical outputs (checkpoints, metrics, logs; never edited) and new Stage I outputs in clearly named folders. Index: [results/README.md](results/README.md). |
| `figures/` | Figures regenerated from stored results with the shared style. |
| `scripts/` | Command-line tools: audits, provenance checks, environment check, CPLEX runtime check, Eq. (40) validation, figure regeneration. |
| `tests/` | `unit/` (fast, no data) and `integration/` (read stored artefacts; no training). |
| `provenance/` | SHA-256 manifests of historical artefacts and the recorded protocol digests. |
| `requirements/` | Extra packages and the exact WSL2 environment record. |
| `docs/` | Installation, running experiments, methodology, troubleshooting, reproducibility, Stage II preparation, the Stage II compliance audit, the Eq. (40) implementation report, the Stage II experimental parameters and the refactoring report. |
| `smoke_test_fl.py`, `instalar_experimento_10.py` | Legacy root scripts kept because notebooks 06 and 10 execute them. |

## Technologies

Python 3.11 in a `uv`-managed virtual environment on Ubuntu (WSL2), Flower 1.40
with the Ray-based simulation engine, PyTorch 2.10 (CPU), NumPy, SciPy,
scikit-learn, pandas and Matplotlib. Exact versions:
[requirements/wsl2-environment-2026-11-23.txt](requirements/wsl2-environment-2026-11-23.txt).

## Quick start (Ubuntu / WSL2)

```bash
cd ~/fl-redes-moveis
source .venv/bin/activate                        # environment from docs/installation.md
uv pip install -r requirements/stage1-extras.txt # pandas, matplotlib, ipykernel, pytest
python scripts/check_environment.py              # versions + frozen-protocol digests
python -m pytest                                 # unit and integration tests (no training)
python scripts/audit_flower_runs.py              # read-only Flower participation audit
```

Do **not** run `uv sync` in this stage: it removes packages that are not
declared in the frozen `pyproject.toml` (pandas, Matplotlib, ipykernel,
pytest). Use `uv run --no-sync ...` or the activated environment.

Quick checks versus full experiments, Flower commands and recovery of
interrupted runs: [docs/running-experiments.md](docs/running-experiments.md).

## Main findings so far (validation data only; the test partition is untouched)

* One-step validation MAE (seed 42): the training-fitted INGARCH benchmark
  (1.465 packets/TTI) remains ahead of Ridge FedAvg (1.567) and MLP FedAvg
  (1.585); see notebook 08.
* Under nonlinear feedback (γ = 0.90) the mean Flower ranking reverses (MLP
  1.552 vs Ridge 1.571 over five seeds; the paired change favoured the MLP in
  every seed), yet both remain above the nonlinear INGARCH benchmark (1.467);
  see notebooks 10–13.
* Federated updates after an abrupt change gave the MLP an additional MAE
  reduction of +0.024 packets relative to a matched stationary control
  (95 % CI 0.006–0.042, five seeds; notebook 16).
* Three TTIs ahead (notebook 17, recursive forecasts from the stored
  checkpoints) every dynamic forecaster loses accuracy: from h = 1 to h = 3
  the MAE rises by 7–12 % for INGARCH and 15–19 % for the updated MLP.
  INGARCH stays best at every horizon, and at h = 3 the per-user historical
  mean beats both federated models in all three scenarios. The shared
  models' recursions drift towards the federation-wide traffic level
  (about 3.9 packets/TTI), so their forecasts become biased by station
  (updated MLP at h = 3: about +1.1 packets/TTI in BS1 and −1.3 in BS3).
* The buffer simulator for Stage II (notebook 18) satisfies its constraints
  exactly in 1,920 runs. At the same mean load the project's INGARCH traffic
  loses about 2–2.7 times as many packets as Poisson traffic with small
  buffers (ρ = 0.95), and the abrupt change raises losses from 6.2 % to
  9.4 % without changing the mean load; simple scheduling rules differ more
  in which user loses packets than in the total.
* The Stage II MILP (notebook 19) reproduces the simulator exactly. That
  holds on 300 random plans, and on every one of 262,584 integer points of
  small instances once tail drop is linearised with binary variables;
  without them the optimiser plans physically impossible drops. Equal
  weights on drops and occupancy are not a lexicographic objective, whereas
  the weight $w_d = w_q(H\sum_u B_u + 1)$ is, for integer forecasts.

All numbers are exploratory (five synthetic seeds); limitations are discussed
in each notebook and in [docs/methodology.md](docs/methodology.md).

## Documentation

* [Installation (Ubuntu / WSL2, Python 3.11, uv)](docs/installation.md)
* [Running experiments](docs/running-experiments.md)
* [Methodology](docs/methodology.md)
* [Troubleshooting (Flower, Ray, Windows history)](docs/troubleshooting.md)
* [Reproducibility and provenance](docs/reproducibility.md)
* [Notebook index](docs/notebooks.md)
* [Preparation of Stage II (MILP with CPLEX)](docs/next-stage-milp.md)
* [Technical report of the Stage I refactoring](docs/refactoring-report.md)
* [MILP formulation of predictive buffer management](docs/milp-formulation.md)
* [Report of the Stage II formulation work (notebooks 19–21)](docs/stage2-formulation-report.md)

## Licence

Research software; all rights reserved (see `LICENSE`). The INGARCH simulator
and estimator are adapted from Diogo Ribeiro's *count-time-series* project
(Apache-2.0); the attribution is kept in `pytorchexample/data/ingarch.py`.

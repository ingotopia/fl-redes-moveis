# Running experiments

All commands assume the activated WSL2 environment of
[installation.md](installation.md) and the project root as working directory.

## Quick checks versus complete experiments

| Task | Command | Trains? | Typical time (CPU) |
|---|---|---|---|
| Environment and frozen-protocol check | `python scripts/check_environment.py` | no | seconds |
| Unit tests | `python -m pytest tests/unit` | no | ~10 s (110 tests) |
| Unit + integration tests | `python -m pytest` | no | ~20 s (156 tests; 8 need PyTorch and run in WSL2) |
| Provenance of historical artefacts | `python scripts/verify_provenance.py` | no | seconds |
| Flower participation audit (13, 14b, 15b, 16) | `python scripts/audit_flower_runs.py` | no | seconds |
| Regenerate standardised figures | `python scripts/regenerate_figures.py` | no | < 1 min |
| Notebook 17 (three-step forecasts from stored checkpoints) | open and run all cells | no | ~40 s without PyTorch (not yet timed in WSL2) |
| Notebook 18 (buffer simulation; needs the exports of notebook 17 for its last section) | open and run all cells | no | ~1.5 min |
| Notebook 19 (MILP formulation; needs the exports of notebook 17 for section 10; no CPLEX) | open and run all cells | no | ~5 s |
| Notebook 20 (offline Eq. (40): consistency tests and exploratory runs; `config/stage2/eq40_offline_v1.json`) | open and run all cells; with CPLEX installed it runs the full level, otherwise a reduced HiGHS level (`EQ40_SOLVER`, `EQ40_RUN_LEVEL` override) | no | CPLEX full level: about 30–60 min (block B.2 up to 30 min); HiGHS quick level: about 15 min |
| Notebook 20b (online Eq. (40), Phase A; `config/stage2/eq40_online_v1.json`) | run all cells; the first code cell selects the stages (`s0,s1` first, then `s2`, then `s3,s4,s5`) and the run to continue; `SMOKE_TEST = True` checks every stage on one tiny case first; see `docs/stage2-online-phase-a.md` | no | sandbox HiGHS: stages `s0,s1` about 1 min, `s2` about 20 min, `s3`–`s5` about 35 min; CPLEX: measured by stage `s0` |
| Notebook 21 | structure only; do not run | — | — |
| One Flower run (30 rounds, 3 SuperNodes) | see below | **yes** | minutes per run |
| Notebooks 07, 10, 13 (full grids) | Jupyter | **yes, unless cached** | hours |
| Notebooks 14b, 15b, 16 (warm-start updates) | Jupyter | **yes, unless cached** | ~1–2 min per update |

Tests never start Flower or train a federated model and never need a CPLEX
licence. Tests that need PyTorch or Flower are skipped automatically when
those packages are absent; in the official WSL2 environment they run.

```bash
python -m pytest -m "not integration"    # unit tests only
python -m pytest -m integration          # read stored artefacts only
python -m pytest -m "not slow"           # skip the full SHA-256 manifest check
```

## The Flower application

`pyproject.toml` declares the frozen application
(`pytorchexample.server_app:app` and `pytorchexample.client_app:app`) and its
default run configuration in `[tool.flwr.app.config]`. The notebooks start it
with the Flower CLI of the virtual environment, three simulated SuperNodes
(one per base station) and run-configuration overrides:

```bash
export FLWR_HOME="${TMPDIR:-/tmp}/flwr-diagnostic"
export FLWR_LOCAL_SUPERLINK_HTTP_API_PORT=39191
flwr run . local \
  --federation-config "num-supernodes=3 client-resources-num-cpus=1" \
  --run-config 'model="mlp" num-server-rounds=30 local-epochs=3 learning-rate=0.001 dataset-seed=42' \
  --stream
```

* `task.station_from_partition` requires exactly three SuperNodes
  (partition 0 → BS1, 1 → BS2, 2 → BS3).
* `server_app.py` writes `results/flower_<model>/global_model.npz` and
  `validation_by_round.csv`. The experiment notebooks move these into their
  own run folders together with `execution.json` (metadata, command, status,
  exit code) and `flower.log` (complete console output).
* Evaluation is done by the clients on their local validation partitions; the
  test partition (TTIs 4251–5000) is never read.

## Seeds

| Key (`--run-config`) | Meaning | Default |
|---|---|---|
| `dataset-seed` | synthetic series; each user also uses the CRC32 of the BS identifier and its user index | 42 |
| `model-seed` | MLP initialisation | 42 |
| `train-seed` | mini-batch order; client seed = `train-seed + 100·round + partition` | 42 |

The five dataset seeds of the multi-seed studies are
`fl_downlink.config.DATASET_SEEDS = (7, 42, 123, 202, 777)`.

## Checkpoints

| Experiment | Location | Keys | Trained on |
|---|---|---|---|
| 06 | `results/flower_notebook/<stamp>_<model>_r<rounds>_e3/` | `parameter_i` | TTIs ≤ 3500 |
| 10 (γ = 0 baseline for 14–16) | `results/flower_nonlinear/runs/linear_<model>_seed<s>_r30_e3_g0.9/` | `parameter_i` | TTIs ≤ 3500 |
| 13 | `results/gamma_sensitivity/runs/nonlinear_<model>_seed<s>_r30_e3_g<γ>/` | `parameter_i` | TTIs ≤ 3500 |
| 14b / 15b / 16 | `results/<experiment>/runs/seed_<s>/<model>/update_after_window_<w>/` | `arr_i` | up to TTI 3500 + 150·w |

Load any of them with:

```python
from fl_downlink import checkpoints as ck
record = ck.frozen_checkpoint(seed=42, model="mlp")          # SHA-256 + cutoff TTI 3500
model = ck.build_predictor("mlp", ck.read_checkpoint_arrays(record.path))
schedule = ck.lineage_schedule("abrupt", seed=42, model="mlp")  # updated chain of notebook 15b
schedule.select(origin_tti=3700)                             # latest checkpoint available at TTI 3700
```

`build_predictor` uses the frozen `pytorchexample.task.create_model` factory
when PyTorch is installed; otherwise it falls back to a NumPy reference
forward pass (`fl_downlink.reference_mlp`) that reproduces every stored
historical MLP prediction.

## Notebooks

Run them from `notebooks/` in numerical order; each one records the files it
reads and writes in its first Markdown cell. Notebooks 01–03, 05, 08, 09, 11,
12, 13b, 14, 15a, 17 and 18 never start Flower (01–03, 05 and 09 retrain only
small local or manual-FedAvg models, in seconds to minutes). The Flower
notebooks differ in how they treat completed work:

| Notebook | Behaviour on re-execution |
|---|---|
| 06, 07 | No run cache: the training cells start new Flower runs (06 writes new timestamped folders). Do not re-run them to refresh figures; use `scripts/regenerate_figures.py`. |
| 10 | Skips a configuration whose `execution.json` and metrics already exist. |
| 13, 14b, 15b, 16 | Reuse a run or update stage only after strict checks of status, SHA-256, upstream lineage, local data hashes and the protocol/application digest. |

## Recovering interrupted experiments

The training notebooks keep one folder per run or update stage and never
overwrite a completed one:

1. **Inspect first.** Run `python scripts/audit_flower_runs.py` (or the
   notebook's read-only *cache audit* cell) to list valid, missing and
   incompatible stages.
2. **Resume.** Re-run the notebook's training cell. A stage is reused only if
   its `execution.json` reports success, its checkpoint SHA-256 matches, its
   upstream checkpoint and local data hashes match and the protocol digest is
   unchanged; otherwise the incomplete folder is renamed
   `<stage>_previous_<UTC timestamp>` (kept for diagnosis) and only that stage
   is retrained.
3. **Do not edit frozen files to "make a cache match".** A digest mismatch
   means the code that produced a checkpoint is not the code now present;
   restore the frozen files (`git checkout stage1-original -- pyproject.toml
   pytorchexample`) instead.
4. Avoid *Run All* while stages are incomplete: run the audit cell, then the
   training cell, then the analysis cells.

## Outputs

New Stage I outputs are written to new folders only:

| Folder | Produced by |
|---|---|
| `results/multi_step_forecasting/` | notebook 17 |
| `results/buffer_simulation/` | notebook 18 |
| `results/stage1_audit/` | `scripts/audit_flower_runs.py` |
| `figures/` | `scripts/regenerate_figures.py` and notebooks 17–18 |

Historical folders are listed in [results/README.md](../results/README.md).

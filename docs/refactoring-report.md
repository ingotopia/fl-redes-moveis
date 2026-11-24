# Technical report: refactoring and completion of Stage I

*23 November 2026. Branch `refactor/stage1-completion`; the project as
received is commit `1766e11`, tagged `stage1-original`.*

## 1. Summary

* The historical record is intact: `pyproject.toml`, every file in
  `pytorchexample/`, `LICENSE` and all 3,226 files under `results/` as
  received are byte-identical to the original, and notebooks 01–16 keep their
  executable code and stored outputs. No federated training was run.
* New code lives in the package `fl_downlink/` (configuration, provenance,
  checkpoints, Flower audit, metrics, multi-step forecasting, buffer
  simulator, rolling-horizon loop, plotting style), with 156 tests (unit and
  integration; 148 ran here, 8 need PyTorch) that need neither Flower
  training nor a CPLEX licence.
* The participation audit independently confirms 110/110 runs of Experiment
  13, 40/40 updates of 14b, 40/40 of 15b and 20/20 of 16.
* Documentation in British English: README, installation, running
  experiments, methodology, troubleshooting, reproducibility, notebook index,
  results and figures indexes, Stage II preparation and this report; Markdown
  guides for notebooks 01–16.
* A shared Matplotlib style (Okabe–Ito colours with redundant line styles and
  markers, vector PDF plus PNG, a CSV per figure) and 19 historical figures
  regenerated from stored results.
* New experiments: notebook 17 (recursive three-step forecasts) and notebook
  18 (discrete-time buffer simulation and a rolling-horizon interface check),
  both executed here.

## 2. Starting point

A first archive (`fl-redes-moveis.zip`) contained only nine root files and a
partial `.venv`: the entries stopped inside `.venv`, and `pytorchexample/`,
`notebooks/` and `results/` were missing. Nothing was inferred from it. The
complete project arrived as `fl-redes-moveis-completo.tar.gz`; it contains no
`uv.lock` (the exact WSL2 environment is recorded in
`requirements/wsl2-environment-2026-11-23.txt`, formerly `env-freeze.txt`).
The first commit of the work repository is that project unchanged, so every
change below can be inspected with `git diff stage1-original`.

## 3. Problems found and actions taken

| Problem | Evidence | Action | Effect on results |
|---|---|---|---|
| Editing any frozen file would make notebooks 13, 14b and 15b retrain | Notebook 13 hashes `pyproject.toml` and nine source files (digest `966e3bd8…`); 14b and 15b hash `pyproject.toml`, every `pytorchexample/**/*.py` and helper code embedded in the notebooks (`a97fa9ce…`, `edcc0e85…`) and compare the digest with each cached run | Froze those files; new code in `fl_downlink/`; `provenance/protocol_digests.json`; `tests/integration/test_historical_provenance.py` and `scripts/verify_provenance.py` fail if a frozen file changes | none |
| The 14b application digest depends on the operating system | Paths are hashed with `str(path)`: the Windows value (`a97fa9ce…`, backslashes) differs from the value on Linux (`b4e5cf98…`) for byte-identical files | `fl_downlink.provenance.application_digest` reproduces both; explained in `docs/troubleshooting.md` | none |
| Lineage tables store absolute Windows or WSL paths | `results/*_gamma_adaptation/full/checkpoint_lineage.csv` | `fl_downlink.checkpoints.portable_results_path` maps recorded paths to the local `results/`; every checkpoint is verified against its recorded SHA-256 | none |
| Windows Ray workers print `access violation` dumps in successful runs | `flower.log` of 53 runs of Experiment 13 and 20 updates of 14b | `fl_downlink.audit` reports them as runtime warnings; a run fails the audit only for a missing round, a missing or failed client reply, a non-zero exit status or a checkpoint mismatch | none (all runs valid) |
| Obsolete Windows tools at the root | `diagnose_flower_runtime.py` and `recover_gamma_runs.py` (Windows-specific), `audit_gamma_runs.py` (Experiment 13 only); no notebook, script or test referenced them | Removed (kept in tag `stage1-original`); the audit logic was generalised in `fl_downlink/audit.py` and `scripts/audit_flower_runs.py` | none |
| Root scripts executed by notebooks | `smoke_test_fl.py` is run by notebook 06, which expects the line `All smoke tests passed`; `instalar_experimento_10.py` is run by notebook 10, which checks only its exit code | Kept. Docstrings and messages translated, Windows line endings (CRLF) of `smoke_test_fl.py` converted to LF, the Portuguese marker `EXPERIMENTO 10: generator selection` left unchanged so that the installer stays an idempotent no-op | none |
| Empty notebook | `notebooks/04_results.ipynb` had 0 bytes (not a valid notebook) | Removed | none |
| No project documentation | — | `README.md` rewritten; `docs/` written; `results/README.md`, `figures/README.md` | none |
| Portuguese and English mixed in the notebooks | Markdown and `#` comments | Markdown guides added to notebooks 01–16; Portuguese Markdown of notebook 08 and Portuguese comments translated. Code and outputs unchanged (fingerprints in `provenance/historical_notebooks.csv`); strings printed by historical cells were left as recorded | none |
| `uv sync` removes analysis packages | The frozen `pyproject.toml` does not declare pandas, Matplotlib, ipykernel or pytest, and `uv sync` makes the environment exact | `requirements/stage1-extras.txt`; `uv run --no-sync` documented in `docs/installation.md` | none |
| Windows-specific branches inside notebooks 10–16 (e.g. `flwr.exe` lookup, `FLWR_HOME` under `%TEMP%`) | Notebook code | Left unchanged: the code is part of the execution record, and helper code embedded in 14b and 15b enters their application digest. They are harmless on Linux and documented in `docs/troubleshooting.md` | none |

Problems found in the new code during this work:

| Problem | Action |
|---|---|
| The look-ahead check of notebook 17 compared a batched call with a single-origin call; the float32 MLP rounds differently for different batch sizes (up to 4.8 × 10⁻⁷), which was flagged as leakage although the inputs were identical | `verify_no_lookahead` now compares single-origin forecasts on the full and the truncated trajectory, exactly; batch effects are reported separately (`batch_consistency`: largest difference 1.9 × 10⁻⁶, no integer forecast changed). Unit tests cover both the false alarm and a forecaster that does read future data |
| Notebooks 17 and 18 used `display`/`Markdown` without importing them, which works in the headless runner used here but not in a Jupyter kernel | Both import them from `IPython.display` |
| Gzip headers and PDF metadata contain timestamps, so re-executing a notebook changed the hashes of unchanged files (notebook 18 records the hash of the forecast file it reads) | Gzip exports use `mtime = 0`; `fl_downlink.plotting.save_figure` writes PDFs without a creation date |

## 4. Files

### 4.1 Preserved byte for byte

`pyproject.toml`, `pytorchexample/` (all files), `LICENSE`, and the 3,226
files of `results/` listed in `provenance/historical_artefacts_sha256.csv`
(including the `_previous_<timestamp>` folders of failed or incompatible
attempts, which are evidence and are ignored by the audits).

### 4.2 Modified

| File | Change |
|---|---|
| `README.md` | Rewritten (overview, layout, quick start, findings, documentation) |
| `.gitignore` | Python, Jupyter and operating-system caches |
| `smoke_test_fl.py` | Docstring note; CRLF → LF |
| `instalar_experimento_10.py` | Docstring and messages in English; logic and marker unchanged |
| `notebooks/01`–`16` (20 files) | New Markdown cells; translated Markdown (notebook 08) and comments; code cells and outputs unchanged |

### 4.3 Removed or moved

`audit_gamma_runs.py`, `diagnose_flower_runtime.py`, `recover_gamma_runs.py`,
`notebooks/04_results.ipynb` (removed); `env-freeze.txt` →
`requirements/wsl2-environment-2026-11-23.txt` (moved).

### 4.4 Added

| Path | Content |
|---|---|
| `fl_downlink/` | `config`, `provenance`, `checkpoints`, `reference_mlp`, `audit`, `metrics`, `aggregation`, `series`, `forecasting`, `buffers`, `rolling_horizon`, `plotting` |
| `scripts/` | `check_environment.py`, `verify_provenance.py`, `audit_flower_runs.py`, `regenerate_figures.py` |
| `tests/`, `pytest.ini` | `unit/` (8 files) and `integration/` (6 files), markers `integration`, `requires_torch`, `requires_flwr`, `slow` |
| `provenance/` | SHA-256 manifest of historical artefacts, notebook fingerprints, protocol digests |
| `requirements/` | Extras and the WSL2 environment record |
| `docs/` | Six guides (installation, running experiments, methodology, troubleshooting, reproducibility, notebook index), the Stage II preparation and this report |
| `notebooks/17_multi_step_forecasting.ipynb`, `notebooks/18_buffer_simulation.ipynb` | New experiments (executed) |
| `results/stage1_audit/`, `results/multi_step_forecasting/`, `results/buffer_simulation/` | New outputs, each with its own description in `results/README.md` |
| `figures/` | 19 regenerated historical figures (experiments 01–16) and the figures of notebooks 17 and 18, each as PDF, PNG and CSV |

## 5. Numerical differences

* **No historical number was changed.** Historical tables, checkpoints and
  logs are untouched (verified by SHA-256), and notebooks 01–16 were not
  re-executed.
* **Regenerated figures** read the stored tables. Three of them recompute
  values and check them: figure 01 regenerates the INGARCH series and asserts
  that its hold-out equals the stored predictions; figure 16 recomputes the
  95 % interval and asserts that it equals the stored summary; figure 06
  recomputes the station biases from the stored seed-42 checkpoints (there is
  no stored station-level table to compare with; the backend used is written
  in the figure's CSV).
* **Notebook 17 at h = 1** reproduces all 740,520 stored one-step integer
  predictions of notebooks 11, 14, 14b, 15A, 15b and 16 with no mismatch. Two
  deliberate definitions differ from the one-step protocol only for
  $h \ge 2$: the INGARCH integer forecast is the rounded exact conditional
  mean (the historical Poisson median is reproduced at $h = 1$), and the
  federated models feed back $\max(0, \hat A)$.
* **The look-ahead fix** changes no forecast; it changes only how the check
  compares forecasts.

## 6. Verification

### 6.1 Executed in this environment

Linux sandbox, Python 3.13.18, NumPy 2.5.3, pandas 3.0.5, Matplotlib 3.11.2;
**no PyTorch, Flower or Ray** (the official environment uses Python 3.11.18,
NumPy 2.4.6, pandas 3.1.1, PyTorch 2.10.0+cpu, Flower 1.40.0).

| Command | Result |
|---|---|
| `python -m pytest` | 148 passed, 8 skipped (the PyTorch-dependent tests) |
| `python scripts/verify_provenance.py` | the three historical digests reproduced; 3,226/3,226 artefacts unchanged; 20/20 notebooks with original code and outputs |
| `python scripts/audit_flower_runs.py` | Experiment 13: 110/110 valid (53 with runtime warnings); 14b: 40/40 (20 with warnings); 15b: 40/40; 16: 20/20 |
| `python scripts/regenerate_figures.py` | 19 figures; all consistency assertions passed |
| Notebooks 17 and 18 | executed end to end by a headless runner (code cells run in order in one namespace; tables and figures stored in the notebooks); all assertions in the notebooks passed |

Notebook 17 ran its MLP forecasts through the NumPy reference forward pass
(`fl_downlink.reference_mlp`), because PyTorch is not installed here; Ridge
used the project's own NumPy class. The reference pass reproduces every stored
MLP prediction exactly (section 5).

### 6.2 To run in the official WSL2 environment

1. `python scripts/check_environment.py` and
   `python scripts/verify_provenance.py`.
2. `python -m pytest`: runs the 8 tests skipped here
   (`tests/integration/test_flower_application.py`, the PyTorch part of
   `tests/integration/test_one_step_consistency.py` and one test of
   `tests/unit/test_checkpoints.py`), which compare the frozen PyTorch models
   with the stored checkpoints and predictions.
3. Re-execute notebook 17 in Jupyter (it then uses the PyTorch MLP), compare
   `results/multi_step_forecasting/metrics_by_horizon.csv` with the version
   committed here, and only then use the exports in Stage II. Identical
   integers are expected except, possibly, forecasts within a few float32
   units of a rounding boundary. Then re-execute notebook 18, whose section 11
   reads the forecast files of notebook 17 and records their hash.

## 7. Changes deferred to a protocol v2

These issues are in frozen files. Fixing them would change the digests and
force retraining, so they are recorded here instead:

| Issue | Location | Consequence today |
|---|---|---|
| `pytorchexample.data.dataset` is imported twice (the second import adds `StationConfig`) | `pytorchexample/task.py`, lines 14–18 and 31–36 | none |
| The nonlinear branch of `load_station_data` uses `DEFAULT_STATIONS` and ignores the `scenario` key | `pytorchexample/task.py`, lines 124–144 | none: none of the 106 recorded nonlinear runs passed a scenario, and the default `baseline` scenario is `DEFAULT_STATIONS` |
| The integrality check covers the integer predictions but not the observed targets, although the error message mentions both | `pytorchexample/metrics.py`, lines 51–59 | none: targets are generated counts |
| Analysis and test dependencies (pandas, Matplotlib, ipykernel, pytest) are not declared | `pyproject.toml` | handled by `requirements/stage1-extras.txt` |
| Comments and a marker in Portuguese; mixed spelling | frozen sources | none |

A protocol v2 should fix them together, record new digests and retrain under
the new digests, keeping the v1 results as they are.

## 8. Limitations of this delivery

* No PyTorch, Flower or Ray test could run here (section 6.2), and notebooks
  17 and 18 were executed with Python 3.13 rather than in the official
  environment.
* Notebooks 01–16 were documented but not re-executed, by design (their
  outputs are the record of the experiments).
* All results remain exploratory: five synthetic seeds, validation data only;
  the test partition (TTIs 4251–5000) has not been read.
* The hybrid local/federated architecture is documented
  (`docs/methodology.md`, section 8; `docs/next-stage-milp.md`, section 7)
  but not implemented or evaluated.

## 9. Pending for Stage II (CPLEX)

*Update: the formulation has since been completed and validated without
CPLEX (notebook 19); see [stage2-formulation-report.md](stage2-formulation-report.md).*

See [next-stage-milp.md](next-stage-milp.md): installation of `docplex` and a
CPLEX runtime (the Community Edition is limited to 1,000 variables and 1,000
constraints; the IBM Academic Initiative provides an unrestricted version),
a pinned `requirements/stage2-extras.txt`, the MILP formulation for $H = 1$
and $H = 3$, tail-drop modelling, solver settings for reproducibility, tests
marked `requires_cplex`, an oracle bound and the counterfactual
temporal-separation test for the MILP controller.

# Troubleshooting

## History: Flower and Ray on native Windows

Experiments 01–14b were first run with native Windows Python
(`C:\Users\...\.venv-fl-redes`, kernel *.venv-fl-redes (3.11.9)*). Flower's
simulation engine starts a local SuperLink and a Ray cluster in which each
SuperNode's `ClientApp` runs as a Ray actor. On Windows this produced
intermittent failures that were hard to reproduce:

| Symptom (recorded in `results/`) | Where |
|---|---|
| `Windows fatal exception: access violation` printed by `(raylet)` processes while Ray workers shut down | `flower.log` of 53 Experiment 13 runs and 20 Experiment 14b updates |
| `The raylet exited immediately because one Ray agent failed, agent_name = dashboard_agent`; Ray's own hints mention a `grpcio` version mismatch, a port conflict or the OS killing the agent | `results/gamma_sensitivity/flower_failure_diagnostics.txt` |
| Run `nonlinear_mlp_seed777_r30_e3_g0.6` failed (exit code 1) and an isolated retry on 17 November also failed | same file; `results/gamma_sensitivity/run_audit.csv` |
| Runs stopped part-way (`status = incomplete`) | `results/gamma_sensitivity/runs/*/execution.json` |

**Important distinction.** The access-violation dumps also appear in runs that
completed normally: every round of those runs logged
`Received 3 results and 0 failures` for both training and evaluation, the
strategy finished, the process exited with code 0 and the checkpoint was
saved. `fl_downlink.audit` therefore reports them as *runtime warnings*, not
participation failures; a run is invalid only if a round is missing, a client
reply is missing or failed, the exit status is not success, or the checkpoint
does not match its recorded SHA-256.

### Temporary workarounds used on Windows (now retired)

* A per-user Flower state directory `FLWR_HOME=%TEMP%\flwr-diagnostic` and a
  fixed SuperLink port `FLWR_LOCAL_SUPERLINK_HTTP_API_PORT=39191`, to avoid
  stale state and port clashes between consecutive runs. The notebooks still
  set these defaults; they are harmless on Linux.
* `diagnose_flower_runtime.py` collected the run log, the SuperLink log and
  the latest Ray session logs for one failed run ID; `recover_gamma_runs.py`
  executed the cached-run checks of notebook 13 cell by cell to resume only
  missing configurations; `audit_gamma_runs.py` audited Experiment 13 outputs.
  The first two were Windows-specific and were removed in the Stage I
  refactoring (they remain in the git tag `stage1-original`). The audit logic
  was generalised into `fl_downlink/audit.py` and
  `scripts/audit_flower_runs.py`.
* Failed or incompatible attempts were never overwritten: they were renamed
  `<run>_previous_<UTC timestamp>`. These folders are kept as evidence and are
  ignored by the audits.

### Resolution: Ubuntu on WSL2

Since 19–20 November 2026 all Flower work runs in Ubuntu on WSL2 (kernel
*.venv (3.11.18)*). The run metadata show where each run executed:

| Runs | Windows | WSL2 |
|---|---|---|
| Experiment 10 (reused by 13–16) | 20 successful (14–15 Nov) | — |
| Experiment 13 | 90 successful (17 Nov, after the recovery workflow) | — |
| Experiment 14b updates | 27 (19 Nov) | 13 (20 Nov) |
| Experiment 15b updates | — | 40 (20 Nov) |
| Experiment 16 updates | — | 20 (20 Nov) |

All runs listed are valid by the participation audit. The raylet
access-violation dumps occur only in Windows runs; none of the 73 WSL2 update
logs contains one.

The 14b migration needed one extra step. The notebooks hash relative paths
with `str(path)`, so the application digest recorded on Windows
(`a97fa9ce…`, backslash separators) differs from the digest of byte-identical
files on Linux (`b4e5cf98…`). Notebook `14b_wsl2_safe_resume.ipynb` compared
every staged application file by SHA-256, restored the original Windows-staged
application (keeping the WSL copy in `flower_app_wsl_backup_*`) and then used
the recorded historical digest. `fl_downlink.provenance` reproduces both
values, which confirms that only the separator differed.

## Common problems in WSL2

| Problem | Cause and fix |
|---|---|
| `flwr` not found, or the notebook uses the wrong Python | The notebook kernel is not the project `.venv`. Select the `.venv` kernel; check with `import sys; sys.executable`. |
| `Expected 3 SuperNodes, received 2` | Since Flower 1.32 the default simulation has two SuperNodes. Pass `--federation-config "num-supernodes=3 ..."` as the notebooks do. |
| SuperLink port already in use | A previous `flwr` process is still running: `pkill -f flower-superlink` (or choose another `FLWR_LOCAL_SUPERLINK_HTTP_API_PORT`). |
| Ray fails to start or workers are killed | Usually memory. Limit simultaneous runs (the notebooks run configurations sequentially, one CPU per client) and give WSL2 enough memory in `%UserProfile%\.wslconfig`, for example `[wsl2]` / `memory=8GB`, then `wsl --shutdown`. |
| Disk fills up | Ray session logs (`/tmp/ray/session_*`) and Flower run environments under `FLWR_HOME` accumulate; delete old ones when no run is active. |
| A notebook wants to retrain completed runs | A frozen file changed (`python scripts/verify_provenance.py` shows which digest). Restore `pyproject.toml` and `pytorchexample/` from tag `stage1-original`; never edit hashes or metadata to force reuse. |
| pandas/Matplotlib/pytest disappeared | `uv sync` removed packages that the frozen `pyproject.toml` does not declare. Reinstall with `uv pip install -r requirements/stage1-extras.txt`; use `uv run --no-sync` or the activated environment. |
| `torch.version.cuda` is not `None` | A CUDA build was installed. Reinstall from the CPU index: `uv pip install torch --index-url https://download.pytorch.org/whl/cpu`. |
| Historical tables contain `C:\Users\...` or `/home/...` paths | They record where the runs happened. Read them through `fl_downlink.checkpoints.portable_results_path`, which maps any recorded path to the local `results/` folder. |
| `14b_wsl2_safe_resume.ipynb` stops at `Original Windows Flower App not found` | Its migration cell expects the original Windows copy under `/mnt/c/...`. The migration is complete; use `scripts/audit_flower_runs.py` to re-check the 14b updates instead of re-running that cell. |

## Diagnosing a failed Flower run

1. Read `execution.json` (status, exit code, command) and the end of
   `flower.log` in the run folder.
2. Run `python scripts/audit_flower_runs.py --only <experiment>`; the CSV in
   `results/stage1_audit/` lists, per run, the round-level issues and warnings.
3. For Ray problems, inspect the newest `/tmp/ray/session_*/logs/` files
   (`raylet.err`, `dashboard_agent.log`, `worker-*.err`).
4. Fix the cause, then re-run only the training cell of the notebook; the
   failed folder is preserved as `_previous_<timestamp>`.

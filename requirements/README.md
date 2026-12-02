# Requirements

| File | Purpose |
|---|---|
| `../pyproject.toml` | Runtime dependencies of the Flower application (frozen in Stage I). |
| `stage1-extras.txt` | Analysis, notebook and test packages used in addition to `pyproject.toml`. |
| `stage2-extras.txt` | CPLEX Python API and DOcplex for the Eq. (40) MILP (Stage II); after installing, upgrade to the academic runtime and verify it (see the file). |
| `wsl2-environment-2026-11-23.txt` | Exact `uv pip freeze` of the WSL2 environment that produced the Stage I results (the machine-specific editable line was removed). |

`torch==2.10.0+cpu` is served by the PyTorch CPU index, so the exact
environment is rebuilt with that index enabled. Step-by-step commands are in
[`docs/installation.md`](../docs/installation.md).

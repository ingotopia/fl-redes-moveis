# Installation (Ubuntu on WSL2)

The reference environment is Ubuntu running under WSL2 with Python 3.11, a
virtual environment managed by [`uv`](https://docs.astral.sh/uv/), Flower 1.40
and CPU-only PyTorch. Native Windows Python is **not** supported for Flower
simulations in this project (see [troubleshooting.md](troubleshooting.md)).

All commands below run in the Ubuntu shell. Keep the project inside the Linux
file system (for example `~/fl-redes-moveis`), not under `/mnt/c/...`: file
access across the Windows boundary is slower and breaks Linux symbolic links in
`.venv/`.

## 1. WSL2 and Ubuntu

From an administrator PowerShell on Windows (once):

```powershell
wsl --install -d Ubuntu
wsl --set-default-version 2
```

Then open *Ubuntu* and update it:

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y build-essential git curl
```

## 2. uv and Python 3.11

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # installs uv into ~/.local/bin
source ~/.bashrc                                   # or open a new shell
uv python install 3.11
```

`uv` can provide Python 3.11 itself, so the Ubuntu system Python does not need
to change.

## 3. Virtual environment

```bash
cd ~/fl-redes-moveis
uv venv --python 3.11 .venv
source .venv/bin/activate
python --version                                   # Python 3.11.x
```

## 4. Dependencies

Two options. **Option A** reproduces the exact environment that produced the
Stage I results; **option B** installs current versions within the declared
ranges.

### Option A — exact Stage I environment (recommended for audits)

`requirements/wsl2-environment-2026-11-23.txt` is the `uv pip freeze` of the
original WSL2 environment. PyTorch `2.10.0+cpu` comes from the PyTorch CPU
index, so that index is added and uv is allowed to pick the best match across
indexes:

```bash
uv pip install -r requirements/wsl2-environment-2026-11-23.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match
uv pip install -e . --no-deps
uv pip install pytest
```

### Option B — fresh install

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -e .                                # flwr[simulation], numpy, scipy, scikit-learn
uv pip install -r requirements/stage1-extras.txt   # pandas, matplotlib, ipykernel, pytest
```

The editable install (`-e .`) adds the project root to `sys.path`, so both the
frozen package `pytorchexample` and the toolkit `fl_downlink` are importable
from notebooks and scripts.

### Why not `uv sync` or a plain `uv run`?

`pyproject.toml` is frozen in Stage I (it is part of the protocol digest; see
[reproducibility.md](reproducibility.md)) and does not list pandas,
Matplotlib, ipykernel or pytest. According to the uv documentation,
`uv sync` performs an *exact* sync and removes packages that are not declared,
and `uv run` locks and syncs the project before running a command, which can
create a `uv.lock` and change installed versions. In this stage, therefore:

* activate the environment and call `python ...` directly, **or**
* use `uv run --no-sync python ...`.

Declaring the extras in `pyproject.toml` is planned for the next protocol
version (Stage II), together with a committed `uv.lock`.

## 5. Check the installation

```bash
python scripts/check_environment.py
```

It reports Python, Flower, PyTorch (and whether it is the CPU build), the main
scientific packages against the reference versions, and recomputes the three
historical protocol digests.

## 6. Jupyter kernel

The notebooks were executed with the project virtual environment as kernel
(VS Code with the Jupyter extension, or JupyterLab):

```bash
python -m ipykernel install --user --name fl-redes-moveis --display-name ".venv (fl-redes-moveis)"
```

Open the notebooks from `notebooks/`; they locate the project root by walking
up to the folder that contains `pyproject.toml` and `pytorchexample/task.py`.
For headless execution, `nbclient` and `nbformat` can be installed on demand,
for example `uv pip install nbclient nbformat`.

## 7. Flower configuration used by the notebooks

The Flower simulation runs through the `flwr` executable inside `.venv/bin`.
The notebooks set two environment variables for the local SuperLink (they keep
any value you export yourself):

| Variable | Value used | Purpose |
|---|---|---|
| `FLWR_HOME` | `$TMPDIR/flwr-diagnostic` | Flower state, installed FABs and run environments. |
| `FLWR_LOCAL_SUPERLINK_HTTP_API_PORT` | `39191` | Fixed port of the local SuperLink. |

How to run Flower, change seeds and reuse checkpoints is described in
[running-experiments.md](running-experiments.md).

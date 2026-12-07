"""Notebook 20b computes every stage it is asked to compute (smoke mode, HiGHS, tiny cases).

A notebook executed only on stored outputs never exercises its computing
branch. The first CPLEX execution in WSL2 skipped every stage without an error
because the stage selection compared ``"s0"`` with ``"s0_timing"``. These tests
run the notebook's code cells in a separate process, in smoke mode (one case of
four TTIs per stage, written to a temporary folder), and check that each
requested stage writes its outputs and passes the integrity checks.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from fl_downlink import config

pytestmark = [pytest.mark.integration, pytest.mark.slow]
NOTEBOOK = config.NOTEBOOKS_ROOT / "20b_online_value_of_information.ipynb"

RUNNER = r"""
import json, sys
import matplotlib
matplotlib.use("Agg")
notebook = json.load(open(sys.argv[1], encoding="utf-8"))
namespace = {"__name__": "__main__", "display": lambda *args, **kwargs: None, "Markdown": str}
for cell in notebook["cells"]:
    if cell["cell_type"] == "code":
        exec(compile("".join(cell["source"]), "<notebook cell>", "exec"), namespace)
print("RESULT " + json.dumps({"stages": namespace["STAGES"], "output": str(namespace["OUTPUT_DIR"]),
                             "checks": {k: bool(v) for k, v in namespace["CHECKS"].items()}}))
"""


def run_notebook(tmp_path, stages: str):
    if not NOTEBOOK.is_file():
        pytest.skip("notebook 20b is not available")
    env = {**os.environ, "FL_REDES_MOVEIS_ROOT": str(config.PROJECT_ROOT), "EQ40_ONLINE_SMOKE": "1",
           "EQ40_SOLVER": "highs", "EQ40_ONLINE_STAGES": stages, "EQ40_ONLINE_RUN_ID": "pytest",
           "EQ40_ONLINE_OUTPUT_ROOT": str(tmp_path), "MPLBACKEND": "Agg"}
    return subprocess.run([sys.executable, "-c", RUNNER, str(NOTEBOOK)], cwd=config.NOTEBOOKS_ROOT, env=env,
                          capture_output=True, text=True, timeout=1200)


def test_every_requested_stage_is_computed_and_verified(tmp_path):
    done = run_notebook(tmp_path, "s0,s1,s2,s3,s4,s5")
    assert done.returncode == 0, done.stderr[-4000:]
    result = json.loads(done.stdout.split("RESULT ", 1)[1].strip().splitlines()[0])
    out = tmp_path / "pytest-smoke"
    assert result["output"] == str(out)
    for relative in ("s0_timing/runs.csv", "s0_timing/decisions.csv", "s1_energy/energy.csv",
                     "s2_value_of_information/runs.csv", "s3_offline_reference/offline.csv", "s4_regret/regret.csv",
                     "s5_sensitivity/execution=fill/runs.csv", "s5_sensitivity/channel_info=causal/runs.csv",
                     "verification.csv", "figures/20b_value_of_information.png"):
        assert (out / relative).is_file(), relative
    assert all(result["checks"][key] for key in ("O1", "O2", "O3", "O4", "O5", "O6", "O7", "O8", "s0_rule")), result["checks"]
    assert "skipped" not in done.stdout


def test_an_unknown_stage_stops_the_notebook(tmp_path):
    done = run_notebook(tmp_path, "s0,s9")
    assert done.returncode != 0
    assert "unknown stage" in done.stderr

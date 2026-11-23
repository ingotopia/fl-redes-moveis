"""Legacy one-off installer of the Experiment 10 generator switch (already applied).

Kept only because notebook 10 checks that this file exists and runs it. On the
current project it is an idempotent no-op: ``task.py`` already contains the
marker ``EXPERIMENTO 10: generator selection`` (the historical Portuguese
marker must not be changed, otherwise the patch would be inserted twice) and
``pyproject.toml`` already defines ``data-generator`` and ``nonlinear-gamma``.

Original behaviour: surgical, repeatable integration with the Flower project.
Run at the project root: ``python instalar_experimento_10.py``. Backups were
saved under results/flower_nonlinear/backup before modifications.
It never touches client_app.py or server_app.py.
"""
from __future__ import annotations

from pathlib import Path
import re
import shutil
import sys
import tomllib
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parent
TASK = PROJECT_ROOT / "pytorchexample" / "task.py"
TOML = PROJECT_ROOT / "pyproject.toml"
MODULE = PROJECT_ROOT / "pytorchexample" / "data" / "nonlinear_experiment.py"
if not (TASK.is_file() and TOML.is_file() and MODULE.is_file()):
    raise FileNotFoundError("Run from the fl-redes-moveis root with task.py, pyproject.toml and nonlinear_experiment.py present.")

with TOML.open('rb') as f:
    config = tomllib.load(f)
if not isinstance(config.get('tool',{}).get('flwr',{}).get('app',{}).get('config'),dict):
    raise KeyError('pyproject.toml lacks the [tool.flwr.app.config] section.')

original_task = TASK.read_text(encoding='utf-8')
original_toml = TOML.read_text(encoding='utf-8')

# Insert a small, explicit branch above the existing original linear return.
marker = '    return build_federated_datasets('
patch = '''    # EXPERIMENTO 10: generator selection, without changing the original linear path.
    generator = str(run_config.get("data-generator", "linear")).strip().lower()
    if generator not in ("linear", "nonlinear"):
        raise ValueError(f"Unsupported data-generator: {generator}")
    if generator == "nonlinear":
        from pytorchexample.data.nonlinear_experiment import build_nonlinear_federated_datasets
        return build_nonlinear_federated_datasets(
            stations={station_id: DEFAULT_STATIONS[station_id]},
            window_size=int(run_config["window-size"]),
            train_fraction=0.70, validation_fraction=0.15,
            burn_in=200, seed=int(run_config["dataset-seed"]),
            gamma=float(run_config.get("nonlinear-gamma", 0.90)),
        )[station_id]
    # Existing linear path remains unchanged.
'''
if 'EXPERIMENTO 10: generator selection' not in original_task:
    if original_task.count(marker) != 1:
        raise ValueError('task.py structure differs from the supplied project; no files were changed. Please inspect load_station_data manually.')
    # Make sure we only patch the existing load_station_data method, not another function.
    function_start = original_task.find('def load_station_data(')
    return_at = original_task.find(marker)
    if function_start == -1 or return_at < function_start:
        raise ValueError('Cannot find load_station_data in task.py; no changes made.')
    new_task = original_task.replace(marker, patch+marker, 1)
else:
    new_task = original_task

# Add config keys in *existing* app.config section, before the next TOML header.
header_re = re.compile(r'^\[tool\.flwr\.app\.config\][ \t]*$', re.M)
match = header_re.search(original_toml)
if not match:
    raise ValueError('Cannot locate [tool.flwr.app.config]; no changes made.')
start = match.end()
next_header = re.search(r'^\[', original_toml[start:], flags=re.M)
end = start + next_header.start() if next_header else len(original_toml)
section = original_toml[start:end]
add = ''
if not re.search(r'^data-generator\s*=', section, flags=re.M):
    add += '\ndata-generator = "linear"'
if not re.search(r'^nonlinear-gamma\s*=', section, flags=re.M):
    add += '\nnonlinear-gamma = 0.90'
new_toml = original_toml[:end].rstrip('\n') + add + '\n\n' + original_toml[end:] if add else original_toml
with __import__('io').BytesIO(new_toml.encode('utf-8')) as f:
    parsed = tomllib.load(f)
assert 'data-generator' in parsed['tool']['flwr']['app']['config']
assert 'nonlinear-gamma' in parsed['tool']['flwr']['app']['config']
compile(new_task, str(TASK), 'exec')

if new_task != original_task or new_toml != original_toml:
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    backups = PROJECT_ROOT / 'results' / 'flower_nonlinear' / 'backup' / stamp
    backups.mkdir(parents=True, exist_ok=False)
    shutil.copy2(TASK, backups / 'task.py')
    shutil.copy2(TOML, backups / 'pyproject.toml')
    TASK.write_text(new_task, encoding='utf-8')
    TOML.write_text(new_toml, encoding='utf-8')
    print('Integration installed. Backups:', backups)
else:
    print('Integration already installed; no file was changed.')
print('Files preserved: client_app.py, server_app.py and the model implementations.')

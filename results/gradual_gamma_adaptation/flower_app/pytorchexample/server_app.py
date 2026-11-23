"""Real Flower ServerApp: FedAvg continued from previous global checkpoint."""
import json
import os
from pathlib import Path
import numpy as np
from flwr.common import Context, ArrayRecord, ConfigRecord
from flwr.serverapp import ServerApp, Grid
from flwr.serverapp.strategy import FedAvg
from pytorchexample.phase14b_common import build_model, read_arrays

app = ServerApp()


@app.main()
def main(grid: Grid, context: Context):
    cfg = context.run_config
    init_file = Path(str(cfg['phase14b-initial-checkpoint']))
    dest = Path(str(cfg['phase14b-output-checkpoint']))
    if not init_file.is_file():
        raise FileNotFoundError(f'Missing warm-start checkpoint: {init_file}')
    model = build_model(str(cfg['model']).lower())
    arrays = read_arrays(init_file, model)
    dest.parent.mkdir(parents=True, exist_ok=True)
    strategy = FedAvg(
        fraction_train=1.0, fraction_evaluate=1.0,
        min_train_nodes=3, min_evaluate_nodes=3, min_available_nodes=3,
        weighted_by_key='num-examples',
    )
    result = strategy.start(
        grid=grid,
        initial_arrays=ArrayRecord(numpy_ndarrays=arrays),
        num_rounds=int(cfg['num-server-rounds']),
        train_config=ConfigRecord({
            'local-epochs': int(cfg['local-epochs']),
            'learning-rate': float(cfg['learning-rate']),
        }),
    )
    updated = result.arrays.to_numpy_ndarrays()
    if len(updated) != len(arrays):
        raise AssertionError('FedAvg returned the wrong parameter count.')
    for current, old in zip(updated, arrays):
        if np.asarray(current).shape != old.shape or not np.isfinite(current).all():
            raise AssertionError('FedAvg returned invalid parameters.')
    # Atomic checkpoint publication prevents an interrupted run looking complete.
    temporary = dest.with_name(dest.stem + '.temporary.npz')
    np.savez_compressed(temporary, *updated)
    os.replace(temporary, dest)
    print(f'[PHASE14B] Saved global checkpoint: {dest}', flush=True)
    print(f'[PHASE14B] Model={cfg["model"]}, seed={cfg["phase14b-seed"]}, '
          f'update_window={cfg["phase14b-window"]}, rounds={cfg["num-server-rounds"]}', flush=True)

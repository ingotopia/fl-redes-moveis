"""Shared Phase 14b model and data helpers (en-GB)."""
from pathlib import Path
import re
import numpy as np
from pytorchexample.models.polynomial import PolynomialRidgeConfig, PolynomialRidgeModel
from pytorchexample.models.mlp import MLPConfig, MLPModel


def build_model(name: str):
    if name == 'ridge':
        return PolynomialRidgeModel(PolynomialRidgeConfig(
            window_size=5, degree=1, l2=.001, input_scale=20.0))
    if name == 'mlp':
        return MLPModel(MLPConfig(
            window_size=5, hidden_sizes=(64, 32), input_scale=20.0, l2=0.0, seed=42))
    raise ValueError(f'Unknown model: {name}')


def read_arrays(path: Path, model):
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        keys = list(data.files)
        matches = [re.search(r'(\d+)$', key) for key in keys]
        if not all(matches):
            raise AssertionError(f'Checkpoint keys lack numeric suffixes: {keys}')
        indices = [int(m.group(1)) for m in matches]
        if sorted(indices) != list(range(len(keys))):
            raise AssertionError(f'Checkpoint ordering is not contiguous: {keys}')
        arrays = [data[key] for _, key in sorted(zip(indices, keys))]
    template = model.get_parameters()
    if len(arrays) != len(template):
        raise AssertionError('Checkpoint parameter count differs from model.')
    for i, (a, b) in enumerate(zip(arrays, template)):
        if a.shape != b.shape or not np.isfinite(a).all():
            raise AssertionError(f'Invalid checkpoint array {i}: shape or finite values.')
    return arrays


def load_local_window(data_root: str, seed: int, window: int, partition: int):
    if partition not in range(3) or window not in range(1, 5):
        raise ValueError('Unexpected partition or window index.')
    filename = Path(data_root) / f'seed_{seed}' / f'window_{window}' / f'BS{partition+1}.npz'
    with np.load(filename, allow_pickle=False) as data:
        X = data['X'].astype(np.int64)
        y = data['y'].astype(np.int64)
        tti = data['tti'].astype(np.int64)
        station = int(data['station'])
    if station != partition + 1 or X.shape != (450, 5) or y.shape != (450,) or tti.shape != (450,):
        raise AssertionError(f'Local data do not match 3 users × 150 TTIs: {filename}')
    cutoff = 3500 + 150 * window
    if not (np.all(tti > cutoff - 150) and np.all(tti <= cutoff) and np.isfinite(X).all()):
        raise AssertionError('Window crosses the time cutoff or contains invalid values.')
    return X, y

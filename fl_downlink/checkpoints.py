"""Checkpoint reading, validation, temporal availability and predictor construction.

Two on-disk layouts exist in ``results/``:

* ``server_app.py`` (30-round runs) saves ``parameter_0, parameter_1, ...``;
* the warm-start applications of notebooks 14b-16 call
  ``np.savez_compressed(path, *arrays)``, which stores ``arr_0, arr_1, ...``.

Both are read in numeric suffix order. A checkpoint carries a *cutoff*: the
last TTI whose observation entered its training data. It may only be used at
forecast origins ``t >= cutoff``; :class:`CheckpointSchedule` enforces this.
"""

from __future__ import annotations

import csv
import importlib.util
import re
from dataclasses import dataclass
from math import comb
from pathlib import Path, PureWindowsPath
from typing import Iterable, Mapping, Sequence

import numpy as np

from fl_downlink import config
from fl_downlink.provenance import sha256_file


class CheckpointError(ValueError):
    """Raised for unreadable, inconsistent or mismatching checkpoints."""


class AvailabilityError(RuntimeError):
    """Raised when a checkpoint would be used before it was available (temporal leakage)."""


# ---------------------------------------------------------------------------
# Reading and validation
# ---------------------------------------------------------------------------

_SUFFIX = re.compile(r"(\d+)$")


def read_checkpoint_arrays(path: Path | str) -> list[np.ndarray]:
    """Load parameter arrays from ``.npz`` in numeric key order (``parameter_i`` or ``arr_i``)."""

    path = Path(path)
    if not path.is_file():
        raise CheckpointError(f"Checkpoint not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        keys = list(data.files)
        if not keys:
            raise CheckpointError(f"Empty checkpoint: {path}")
        matches = [_SUFFIX.search(key) for key in keys]
        if not all(matches):
            raise CheckpointError(f"Checkpoint keys lack numeric suffixes: {keys}")
        prefixes = {key[: match.start()] for key, match in zip(keys, matches)}
        if len(prefixes) != 1:
            raise CheckpointError(f"Mixed checkpoint key families: {sorted(prefixes)}")
        indexed = sorted((int(match.group(1)), key) for key, match in zip(keys, matches))
        if [index for index, _ in indexed] != list(range(len(keys))):
            raise CheckpointError(f"Checkpoint key indices are not contiguous: {keys}")
        arrays = [np.array(data[key]) for _, key in indexed]
    for index, array in enumerate(arrays):
        if not np.issubdtype(array.dtype, np.number) or not np.all(np.isfinite(array)):
            raise CheckpointError(f"Array {index} in {path} is not finite numeric data.")
    return arrays


def expected_parameter_shapes(model: str, app_config: Mapping[str, object] | None = None) -> list[tuple[int, ...]]:
    """Parameter shapes implied by the Flower app configuration (no PyTorch needed)."""

    cfg = app_config or config.flower_app_config()
    window = int(cfg["window-size"])
    if model == "ridge":
        degree = int(cfg["ridge-degree"])
        return [(comb(window + degree, degree) - 1,), (1,)]
    if model == "mlp":
        sizes = (window, *(int(v) for v in str(cfg["mlp-hidden-sizes"]).split(",")), 1)
        shapes: list[tuple[int, ...]] = []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            shapes.extend([(n_out, n_in), (n_out,)])
        return shapes
    raise ValueError(f"Unknown federated model: {model!r}")


def validate_shapes(arrays: Sequence[np.ndarray], shapes: Sequence[tuple[int, ...]], source: str = "") -> None:
    if len(arrays) != len(shapes):
        raise CheckpointError(f"{source}: expected {len(shapes)} arrays, found {len(arrays)}.")
    for index, (array, shape) in enumerate(zip(arrays, shapes)):
        if tuple(array.shape) != tuple(shape):
            raise CheckpointError(f"{source}: array {index} has shape {array.shape}, expected {shape}.")


def portable_results_path(recorded: str, root: Path | None = None) -> Path:
    """Map an absolute path recorded on Windows or WSL to the local project.

    ``C:\\Users\\...\\fl-redes-moveis\\results\\x`` and
    ``/home/.../fl-redes-moveis/results/x`` both become ``<root>/results/x``.
    """

    root = root or config.PROJECT_ROOT
    text = str(recorded).strip()
    parts = PureWindowsPath(text).parts if ("\\" in text or re.match(r"^[A-Za-z]:", text)) else Path(text).parts
    if "results" not in parts:
        raise CheckpointError(f"Recorded path does not point into results/: {recorded}")
    index = len(parts) - 1 - list(reversed(parts)).index("results")
    return root.joinpath(*parts[index:])


# ---------------------------------------------------------------------------
# Records and schedules
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CheckpointRecord:
    """One global model and the moment from which it may be used."""

    checkpoint_id: str
    path: Path
    sha256: str
    cutoff_tti: int
    model: str
    seed: int
    experiment: str
    condition: str  # "frozen" or "updated"

    def verify(self) -> None:
        if not self.path.is_file():
            raise CheckpointError(f"Missing checkpoint {self.checkpoint_id}: {self.path}")
        actual = sha256_file(self.path)
        if actual != self.sha256:
            raise CheckpointError(f"SHA-256 mismatch for {self.checkpoint_id}: {actual} != {self.sha256}")


class CheckpointSchedule:
    """Chronological sequence of checkpoints for one seed and model.

    ``select(origin)`` returns the most recent checkpoint whose cutoff is not
    later than the forecast origin, so a model updated after a window is never
    used to forecast from an earlier origin.
    """

    def __init__(self, records: Iterable[CheckpointRecord]):
        ordered = sorted(records, key=lambda record: record.cutoff_tti)
        if not ordered:
            raise CheckpointError("A schedule needs at least one checkpoint.")
        cutoffs = [record.cutoff_tti for record in ordered]
        if len(set(cutoffs)) != len(cutoffs):
            raise CheckpointError(f"Duplicate checkpoint cutoffs: {cutoffs}")
        if len({(record.seed, record.model) for record in ordered}) != 1:
            raise CheckpointError("A schedule must contain a single seed and model.")
        self.records: tuple[CheckpointRecord, ...] = tuple(ordered)

    @property
    def seed(self) -> int:
        return self.records[0].seed

    @property
    def model(self) -> str:
        return self.records[0].model

    def select(self, origin_tti: int) -> CheckpointRecord:
        eligible = [record for record in self.records if record.cutoff_tti <= origin_tti]
        if not eligible:
            raise AvailabilityError(
                f"No checkpoint is available at origin TTI {origin_tti}; earliest cutoff is "
                f"{self.records[0].cutoff_tti}."
            )
        return eligible[-1]

    def assign(self, origins: np.ndarray) -> np.ndarray:
        """Index (into ``records``) of the checkpoint selected for each origin."""

        origins = np.asarray(origins, dtype=np.int64)
        cutoffs = np.array([record.cutoff_tti for record in self.records], dtype=np.int64)
        index = np.searchsorted(cutoffs, origins, side="right") - 1
        if np.any(index < 0):
            raise AvailabilityError(
                f"Origins before the first cutoff ({cutoffs[0]}): {origins[index < 0][:5].tolist()}"
            )
        return index


def frozen_checkpoint(seed: int, model: str, root: Path | None = None) -> CheckpointRecord:
    """Thirty-round gamma = 0 Flower checkpoint (trained on TTIs up to 3500)."""

    results = (root or config.PROJECT_ROOT) / "results"
    path = results / config.FROZEN_CHECKPOINT_TEMPLATE.format(model=model, seed=seed)
    return CheckpointRecord(
        checkpoint_id=f"exp10/seed{seed}/{model}/round30",
        path=path, sha256=sha256_file(path), cutoff_tti=config.TRAIN_END_TTI,
        model=model, seed=seed, experiment="10", condition="frozen",
    )


def lineage_schedule(scenario: str, seed: int, model: str, root: Path | None = None,
                     *, verify: bool = True) -> CheckpointSchedule:
    """Updated-checkpoint schedule recorded in ``checkpoint_lineage.csv``.

    The historical lineage tables list, for each evaluation window, the
    checkpoint that was used and the last TTI observed before its training.
    """

    root = root or config.PROJECT_ROOT
    experiment = config.ADAPTATION_EXPERIMENTS[scenario]
    lineage = root / experiment.lineage_csv.relative_to(config.PROJECT_ROOT)
    records = []
    with lineage.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if int(row["seed"]) != seed or row["model"] != model:
                continue
            cutoff_key = "last_observed_TTI_before_training" if "last_observed_TTI_before_training" in row else "last_available_TTI"
            window = int(row["evaluation_window"])
            path = portable_results_path(row["evaluated_checkpoint"], root)
            stage = "round30" if window == 1 else f"after_window_{window - 1}"
            source = "10" if window == 1 else _experiment_of(path)
            record = CheckpointRecord(
                checkpoint_id=f"exp{source}/seed{seed}/{model}/{stage}",
                path=path, sha256=row["sha256"], cutoff_tti=int(row[cutoff_key]),
                model=model, seed=seed, experiment=source,
                condition="frozen" if window == 1 else "updated",
            )
            # The checkpoint evaluated in window w was trained on data up to the end of window w-1.
            expected_cutoff = config.window_cutoff_tti(window - 1)
            if record.cutoff_tti != expected_cutoff:
                raise CheckpointError(
                    f"Unexpected cutoff {record.cutoff_tti} for {record.checkpoint_id} (expected {expected_cutoff})."
                )
            if verify:
                record.verify()
            records.append(record)
    if len(records) != config.N_ADAPTATION_WINDOWS:
        raise CheckpointError(f"Expected 5 lineage rows for {scenario}/{seed}/{model}, found {len(records)}.")
    return CheckpointSchedule(records)


def _experiment_of(path: Path) -> str:
    text = path.as_posix()
    for label, folder in (("14b", "gradual_gamma_adaptation"), ("15b", "abrupt_gamma_adaptation"),
                          ("16", "stationary_gamma_adaptation")):
        if f"/{folder}/" in text:
            return label
    return "unknown"


# ---------------------------------------------------------------------------
# Predictors
# ---------------------------------------------------------------------------


def torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def build_predictor(model: str, arrays: Sequence[np.ndarray], *, backend: str = "auto",
                    app_config: Mapping[str, object] | None = None):
    """Instantiate a forecaster with exactly the Flower app configuration.

    ``backend="auto"`` uses the frozen ``pytorchexample.task.create_model``
    factory when PyTorch is installed (identical to the Flower clients) and
    otherwise falls back to the NumPy reference forward pass for the MLP.
    Ridge never needs PyTorch.
    """

    cfg = dict(app_config or config.flower_app_config())
    validate_shapes(arrays, expected_parameter_shapes(model, cfg), f"{model} checkpoint")
    if backend not in ("auto", "torch", "numpy"):
        raise ValueError("backend must be 'auto', 'torch' or 'numpy'.")
    use_torch = backend == "torch" or (backend == "auto" and torch_available())
    if backend == "torch" and not torch_available():
        raise ImportError("PyTorch is not installed; use backend='numpy' or 'auto'.")
    if use_torch:
        from pytorchexample.task import create_model

        predictor = create_model({**cfg, "model": model})
        predictor.set_parameters([np.asarray(array) for array in arrays])
        return predictor
    if model == "ridge":
        from pytorchexample.models.polynomial import PolynomialRidgeConfig, PolynomialRidgeModel

        predictor = PolynomialRidgeModel(PolynomialRidgeConfig(
            window_size=int(cfg["window-size"]), degree=int(cfg["ridge-degree"]),
            l2=float(cfg["ridge-l2"]), input_scale=float(cfg["input-scale"]),
        ))
        predictor.set_parameters([np.asarray(array) for array in arrays])
        return predictor
    from fl_downlink.reference_mlp import NumpyReferenceMLP

    return NumpyReferenceMLP(arrays, window_size=int(cfg["window-size"]), input_scale=float(cfg["input-scale"]))


def predictor_backend(predictor) -> str:
    module = type(predictor).__module__
    if module.startswith("fl_downlink.reference_mlp"):
        return "numpy-reference"
    if module.startswith("pytorchexample.models.mlp"):
        return "pytorch"
    return "numpy"

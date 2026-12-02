"""Shared fixtures. No test trains a federated model.

Tests marked ``requires_cplex`` need the ``cplex`` Python module and are skipped
without it; every other test runs without CPLEX.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_FLWR = importlib.util.find_spec("flwr") is not None
HAS_CPLEX = importlib.util.find_spec("cplex") is not None


def pytest_collection_modifyitems(config, items):
    skip_torch = pytest.mark.skip(reason="PyTorch is not installed in this environment")
    skip_flwr = pytest.mark.skip(reason="Flower is not installed in this environment")
    skip_cplex = pytest.mark.skip(reason="the cplex module is not installed in this environment")
    for item in items:
        if "requires_torch" in item.keywords and not HAS_TORCH:
            item.add_marker(skip_torch)
        if "requires_flwr" in item.keywords and not HAS_FLWR:
            item.add_marker(skip_flwr)
        if "requires_cplex" in item.keywords and not HAS_CPLEX:
            item.add_marker(skip_cplex)


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def results_root(project_root) -> Path:
    path = project_root / "results"
    if not path.is_dir():
        pytest.skip("results/ is not available")
    return path

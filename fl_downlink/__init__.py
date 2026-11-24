"""Stage I completion toolkit for federated downlink packet-arrival forecasting.

This package sits beside the frozen historical Flower application in
``pytorchexample/``. It adds reusable, tested building blocks for:

* provenance checks of the frozen experimental protocol (``provenance``);
* checkpoint loading and temporal availability (``checkpoints``);
* Flower participation and run-integrity audits (``audit``);
* pooled forecast metrics and FedAvg reference aggregation (``metrics``,
  ``aggregation``);
* reconstruction of observed per-user trajectories (``series``);
* recursive multi-step forecasting with leakage guards (``forecasting``);
* a discrete downlink buffer simulator (``buffers``) and the rolling-horizon
  loop that connects forecasts, a controller and the simulator (``rolling_horizon``);
* the Stage II MILP formulation, its exact reference solver and the
  controller interfaces for a future CPLEX solver (``milp``);
* a shared scientific plotting style (``plotting``).

``pytorchexample/`` and ``pyproject.toml`` are deliberately left byte-identical:
historical notebooks hash those files to decide whether cached Flower runs
can be reused. See ``docs/reproducibility.md``.
"""

__all__ = ["__version__"]

__version__ = "0.2.0"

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
* the auxiliary Stage II buffer sub-model with aggregate capacity, its exact
  reference solver and the controller interfaces (``milp``);
* the supervisor's full Eq. (40a)-(40p) for the offline case (OFDMA, MCS,
  channel gains, energy harvesting, battery and finite buffers), with CPLEX
  as the main solver and HiGHS and exhaustive enumeration as independent
  checks (``ofdma_milp``), the base-article parameter registry
  (``ofdma_parameters``) and the check of which CPLEX edition Python really
  uses (``cplex_runtime``);
* the experimental parameters, scenario builder, consistency checks and
  dimensional report of the offline Eq. (40) study (``stage2_scenario``,
  reading ``config/stage2/eq40_offline_v1.json``) and its solver protocol,
  metrics and run records (``stage2_experiments``);
* a shared scientific plotting style (``plotting``).

``pytorchexample/`` and ``pyproject.toml`` are deliberately left byte-identical:
historical notebooks hash those files to decide whether cached Flower runs
can be reused. See ``docs/reproducibility.md``.
"""

__all__ = ["__version__"]

__version__ = "0.2.0"

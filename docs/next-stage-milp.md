# Preparation of Stage II: rolling-horizon MILP with CPLEX

Stage II will decide, at every TTI and for every base station, how many
packets each user receives, by solving a mixed-integer linear programme (MILP)
with IBM ILOG CPLEX through DOcplex, in a rolling horizon of $H = 1$ or
$H = 3$ TTIs fed by the forecasts of notebook 17. This document records what
Stage I leaves ready, the contracts the optimiser must respect, a candidate
formulation and the open decisions. **CPLEX has not been installed or used.**
The formulation itself is now implemented and validated without CPLEX
(notebook 19, [milp-formulation.md](milp-formulation.md)); no realistic
instance has been solved.

> **Status (2 December 2026).** The formulation of notebook 19 is the
> auxiliary aggregate-capacity sub-model. The supervisor's full Eq. (40) is
> now implemented offline in `fl_downlink/ofdma_milp.py`, with CPLEX as the
> main solver and HiGHS and enumeration as independent checks. The academic
> CPLEX Optimization Studio 22.2.0 is installed in WSL2; Python's use of it is
> verified with `scripts/check_cplex_runtime.py`. See
> [eq40-implementation-report.md](eq40-implementation-report.md) and
> [stage2-compliance-audit.md](stage2-compliance-audit.md).

## 1. What is ready

| Component | Where | Status |
|---|---|---|
| Three-step forecasts for every user, origin 3500–4247, eight forecasters, optimiser-only files | `results/multi_step_forecasting/optimiser_forecasts_<scenario>.csv.gz` (notebook 17) | executed here without PyTorch; to be re-run in WSL2 (see [refactoring-report.md](refactoring-report.md)) |
| Read-only forecast interface that refuses realised arrivals | `fl_downlink.forecasting.ForecastProvider`, `ForecastBlock` | unit- and integration-tested |
| Buffer simulator (plant) with strict feasibility checks | `fl_downlink.buffers.BufferSimulator`, `BufferConfig`, `BufferState` | 1,920 runs with exact checks (notebook 18) |
| Rolling-horizon loop with a controller slot | `fl_downlink.rolling_horizon.run_rolling_horizon`, `DecisionContext`, `Controller` | interface check in notebook 18, unit-tested |
| Non-predictive reference rules and their results | `fl_downlink.buffers.STANDARD_POLICIES`; `results/buffer_simulation/` | executed (notebook 18) |
| Metrics | `summarise`, `summarise_users`, `queue_time_identity_residual` | unit-tested |
| MILP formulation, matrix form, exact reference solver, controller interface (`PlanSolver`, `MilpPlan`, `MilpController`) | `fl_downlink.milp`; notebook 19 | validated without CPLEX (proof, exhaustive enumeration, HiGHS cross-check) |

## 2. Time convention and information sets

At decision epoch $t$ (TTI $t$) the controller knows:

* the queue $Q_{u,t}$ of every user, which already contains the arrivals
  $A_{u,t}$ admitted at the end of interval $t-1$;
* the forecasts issued at origin $t$ for TTIs $t+1, \dots, t+H$, produced
  only by checkpoints whose training ended at or before $t$ (the checkpoint
  cutoff), using arrivals up to $A_t$;
* the parameters: buffer sizes $B_u$, capacity $C$ (and, if used, the
  resource-block grid).

It decides $s_{u,t}$. The simulator then transmits, admits the realised
$A_{u,t+1}$ with tail drop and moves to epoch $t+1$. The realised arrivals of
TTI $t+1$ are revealed only after the decision, and only to the simulator.
The forecast for $h = 1$ issued at $t$ targets exactly the TTI whose arrivals
the simulator applies after the decision at $t$.

## 3. Interface contracts

* **Forecasts.** `ForecastProvider(frame).forecasts_at(t, scenario=…, seed=…,
  model=…, bs_id=…)` returns a `ForecastBlock` with `origin_tti == t`,
  `target_ttis == (t+1, …, t+H)`, users in a fixed order, continuous `mean`
  and integer `counts` arrays of shape (users, H) and the checkpoint
  identifiers. Construction fails if the table contains any column whose name
  refers to realised values, if `target_tti ≠ origin_tti + horizon`, if a
  checkpoint cutoff is later than its origin or if a target lies in the test
  partition (TTI > 4250).
* **Controller.** An object with `name` and `decide(context) -> service
  vector`; `context` is a `DecisionContext(state, forecasts, config,
  capacity)` and nothing else. The MILP will be a controller.
* **Simulator.** `BufferSimulator.step(service, arrivals_next)` rejects any
  decision with $s > Q$, $\sum_u s > C$, negative or non-integer entries
  (`InfeasibleDecision`); it never corrects a decision. `BufferConfig` is
  immutable.
* **Loop.** `run_rolling_horizon(config, controller, provider, realised, …)`
  checks the epoch, targets, base station and users of every forecast block,
  applies the realised arrivals of TTI $t+1$ from a separate
  `RealisedArrivals` source and returns a record (per epoch and user) and a
  trace for the metrics.

## 4. Formulation (now in docs/milp-formulation.md)

The formulation is stated, proved and validated without CPLEX in
[milp-formulation.md](milp-formulation.md), implemented in
`fl_downlink/milp.py` and exercised in notebook 19. In short: integer service,
planned queues and drops, one binary overflow indicator per user and step,
exact tail drop through two rows with the tight constants $F_{u,k}$ and
$B_u$, and a lexicographic objective (fewest planned drops, then least
accumulated occupancy). For three users and $H = 3$ the model has 36 variables
and 39 rows.

*Correction (23 November 2026).* An earlier version of this section suggested
that a drop weight $w_d > H\,w_q$ would prevent voluntary drops in a model
without binaries. That is wrong. Notebook 19 shows a case where a voluntary
drop replaces a later tail drop one for one: the number of drops is the same
and the occupancy is lower, so no weight prevents it. Exact tail drop
requires the binary linearisation. A separate condition,
$w_d > w_q\,H \sum_u B_u$ with integer forecasts, makes a weighted objective
equivalent to the lexicographic one.

## 5. Evaluation plan and safeguards for notebooks 20 and 21

* **Split.** Notebook 19 formulates and validates the model without CPLEX
  (done). Notebook 20 implements the CPLEX solver and checks it against the
  acceptance criteria declared in its skeleton. Notebook 21 evaluates the MILP
  controller with each forecaster against the four reference rules of
  notebook 18 and an oracle. Notebooks 20 and 21 exist only as structures.
* **Oracle bound.** Forecasts equal to the realised arrivals give an upper
  bound on the value of forecasting. `ForecastProvider` detects realised
  values only by column name, so an oracle table (realised values stored in
  the `forecast` column under a model name such as `oracle`) would pass: keep
  it in a separate, clearly named file and never mix it with real forecasts.
* **Temporal separation.** The controller must use only `DecisionContext`;
  repeat the counterfactual test of notebook 18 (decisions before epoch
  $\tau$ unchanged when realised arrivals from $\tau$ on are altered) for the
  MILP controller.
* **Test partition.** All current forecasts target validation TTIs
  (≤ 4250). Evaluating on the test partition (4251–5000) needs new forecast
  files and a decision on when the test set is opened; it must not be used to
  tune weights or horizons.
* **What the forecasts imply** (notebook 17): INGARCH forecasts are the most
  accurate at every horizon; the federated recursive forecasts are biased by
  station at $h = 2$–3 (upwards in BS1, downwards in BS3) because the shared
  model's recursion drifts towards the federation-wide traffic level. Notebook
  18 shows that losses also depend on burstiness and rise with dispersion at a
  constant mean, which point forecasts do not describe. Decision quality
  should therefore be judged on losses and delays per user, not only on
  forecast MAE.
* **Metrics to record per solve:** solver status, objective, MIP gap,
  wall-clock time; per run: drop rate, mean and 95th-percentile delay,
  per-user losses, capacity utilisation, plus the consistency checks of
  notebook 18 (conservation and queue–time identity).

## 6. CPLEX and DOcplex requirements

* **Packages.** `docplex` (modelling API) and a CPLEX runtime.
  `pip install cplex` installs the free Community Edition runtime, which IBM
  limits to 1,000 variables and 1,000 constraints — enough for the
  per-station problems sketched above. Unrestricted engines come with IBM ILOG
  CPLEX Optimization Studio, available to students and academics at no cost
  through the IBM Academic Initiative; DOcplex is then pointed at that
  installation with `docplex config --upgrade <installation directory>`.
* **Python.** The `cplex` 22.2.0.1 wheels (July 2026) cover CPython
  3.10–3.14 on Linux x86-64, so the project's Python 3.11 is supported;
  `docplex` 2.32 supports current Python versions. Pin the exact versions when
  Stage II starts.
* **Environment.** Do not add these packages to the frozen `pyproject.toml`
  (it is hashed by notebooks 13, 14b and 15b). Install them as extras, like
  `requirements/stage1-extras.txt`, in a new `requirements/stage2-extras.txt`,
  and record the CPLEX version and licence type in each run's metadata.
* **Reproducibility.** Fix the number of threads and use CPLEX's deterministic
  parallel mode, set and record time limits and MIP-gap tolerances, and store
  the solver log of each run.
* **Tests.** Unit-test the formulation on tiny instances with known optima,
  and check every returned decision with `BufferSimulator.validate_service`;
  mark solver tests (e.g. `requires_cplex`) so that the rest of the suite
  still runs without a licence.

## 7. Hybrid local/federated architecture (supervisor's proposal)

The proposal is that each base station may use either its local MLP or the
federated global MLP, depending on measured performance and on the expected
benefit of collaboration. Two decisions must be kept apart
([methodology.md](methodology.md), section 8):

1. **participation in training** — whether a station sends updates to FedAvg
   in a round; the participation audit already accepts an intended subset of
   participants (`ParticipationExpectation(participants=k, pool=3)`);
2. **use of the global model for prediction** — whether the station's
   forecasts, and therefore its MILP inputs, come from the global or the local
   model. In the interfaces above this is a per-station choice of the `model`
   key passed to `ForecastProvider`.

Nothing of this has been implemented and no benefit has been measured. The
station bias of the federated recursive forecasts at $h = 2$–3 (notebook 17)
motivates the proposal. Local MLP results exist only for the one-step
heterogeneity study of notebook 07; the drift protocol of notebooks 14–17 has
no local-model checkpoints or forecasts, so a comparison would require new
local training under that protocol.

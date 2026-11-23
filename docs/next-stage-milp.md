# Preparation of Stage II: rolling-horizon MILP with CPLEX

Stage II will decide, at every TTI and for every base station, how many
packets each user receives, by solving a mixed-integer linear programme (MILP)
with IBM ILOG CPLEX through DOcplex, in a rolling horizon of $H = 1$ or
$H = 3$ TTIs fed by the forecasts of notebook 17. This document records what
Stage I leaves ready, the contracts the optimiser must respect, a candidate
formulation and the open decisions. **No MILP has been implemented or solved,
and CPLEX has not been installed or used in Stage I.**

## 1. What is ready

| Component | Where | Status |
|---|---|---|
| Three-step forecasts for every user, origin 3500–4247, eight forecasters, optimiser-only files | `results/multi_step_forecasting/optimiser_forecasts_<scenario>.csv.gz` (notebook 17) | executed here without PyTorch; to be re-run in WSL2 (see [refactoring-report.md](refactoring-report.md)) |
| Read-only forecast interface that refuses realised arrivals | `fl_downlink.forecasting.ForecastProvider`, `ForecastBlock` | unit- and integration-tested |
| Buffer simulator (plant) with strict feasibility checks | `fl_downlink.buffers.BufferSimulator`, `BufferConfig`, `BufferState` | 1,920 runs with exact checks (notebook 18) |
| Rolling-horizon loop with a controller slot | `fl_downlink.rolling_horizon.run_rolling_horizon`, `DecisionContext`, `Controller` | interface check in notebook 18, unit-tested |
| Non-predictive reference rules and their results | `fl_downlink.buffers.STANDARD_POLICIES`; `results/buffer_simulation/` | executed (notebook 18) |
| Metrics | `summarise`, `summarise_users`, `queue_time_identity_residual` | unit-tested |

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

## 4. Candidate formulation (for notebook 19; not implemented)

For one base station at epoch $t$, steps $k = 0, \dots, H-1$, users $u$:

* data: $Q_u$ (observed), $B_u$, $C_{t+k}$, forecasts
  $\hat A_{u,k+1} = \hat A_{u,t+k+1 \mid t}$ (integer counts or continuous
  means), weights $w_d > 0$, $w_q \ge 0$;
* variables: service $s_{u,k} \in \mathbb Z_{\ge 0}$, planned queue
  $q_{u,k}$ with $q_{u,0} = Q_u$, planned drops $d_{u,k+1} \ge 0$;
* constraints:

$$
s_{u,k} \le q_{u,k}, \qquad \sum_u s_{u,k} \le C_{t+k}, \qquad
q_{u,k+1} = q_{u,k} - s_{u,k} + \hat A_{u,k+1} - d_{u,k+1}, \qquad
0 \le q_{u,k+1} \le B_u ;
$$

* objective, for example
  $\min \sum_{k} \sum_u \big(w_d\, d_{u,k+1} + w_q\, q_{u,k+1}\big)$, possibly
  with a fairness term such as the largest per-user drop total.

Remarks:

1. The model is always feasible (with $s = 0$ the drops absorb any overflow).
2. In the real system drops are tail drops,
   $d = \max(0, q - s + A - B)$. With a free $d \ge 0$ the optimiser could
   plan voluntary drops if holding a packet is more expensive than dropping
   it. Either choose $w_d > H\,w_q$ (dropping is never cheaper than holding a
   packet to the end of the horizon) or model tail drop exactly with one
   binary variable per user and step (big-M with $M$ bounded by $B_u$ plus the
   largest forecast).
3. Only $s_{\cdot,0}$ is applied; the plan is recomputed at $t+1$ from the
   observed $Q_{t+1}$ (receding horizon). With $H = 1$ the decision can only
   anticipate the arrivals of the next TTI; $H = 3$ can trade service between
   users in view of the next three.
4. Size per station and epoch: about $3 \times H$ integer service variables,
   $3 \times H$ queue and drop variables and fewer than $10 \times H$
   constraints (plus $3 \times H$ binaries for exact tail drop), i.e. fewer
   than 50 variables for $H = 3$.
5. With continuous forecasts the queue and drop variables become continuous
   while the service stays integer; with `forecast_count` the whole model is
   integer. Which input works better for decisions is an empirical question.

## 5. Evaluation plan and safeguards for notebooks 19 and 20

* **Suggested split.** Notebook 19: $H = 1$, validation period, comparison
  with the four reference rules of notebook 18 under identical capacities,
  buffers and arrivals. Notebook 20: $H = 3$ rolling horizon, federated
  forecasts (frozen and updated) versus INGARCH and persistence forecasts.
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

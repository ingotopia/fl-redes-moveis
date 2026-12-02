# Report: Stage II formulation (notebooks 19–21)

*23 November 2026, branch `refactor/stage1-completion`. Scope of this
delivery: the mathematical formulation of predictive buffer management,
validated without CPLEX (notebook 19), interfaces for the future MILP
controller, and the structures of notebooks 20 and 21. No CPLEX was
installed, no Flower training was started and no historical result was
modified.*

> **Status (2 December 2026).** This document describes the *auxiliary* buffer
> sub-model with an aggregate per-TTI capacity. It is not the supervisor's
> Eq. (40). The full model, with OFDMA, MCS, channel gains, energy harvesting,
> the battery and finite buffers, is implemented for the offline case in
> `fl_downlink/ofdma_milp.py` ([eq40-implementation-report.md](eq40-implementation-report.md)).
> This sub-model is kept as a validated reference for the buffer rows.

## 1. Files

**Added.**

| Path | Content |
|---|---|
| `fl_downlink/milp.py` | `PlanningInstance`, exact planned dynamics (`rollout`), solver-independent matrix form (`build_linear_model`, `LinearModel`), `Objective` and `sufficient_drop_weight`, exhaustive reference (`solve_by_enumeration`, `EnumerationSolver`, `enumerate_integer_points`), controller interfaces (`PlanSolver`, `MilpPlan`, `plan_from_solution`, `check_plan`, `MilpController`, `instance_from_context`) |
| `docs/milp-formulation.md` | Indices, parameters, variables, constraints, objective, time convention, proof of the exact tail-drop linearisation, lexicographic weights, resource-block extension, status table, open decisions, references |
| `notebooks/19_milp_mathematical_formulation.ipynb` | Formulation, hand-checked examples, exhaustive validation, counterexamples, simulator consistency, matrix form, independent cross-check, mapping from a real rolling-horizon epoch (executed) |
| `notebooks/20_milp_buffer_management.ipynb`, `notebooks/21_predictive_buffer_evaluation.ipynb` | Structures only: objectives, planned methodology, dependencies, acceptance criteria; Markdown cells, no code, no outputs |
| `tests/unit/test_milp_formulation.py` | 29 tests: instance validation, dynamics, conservation, limits, capacity, simulator equality, exact linearisation (exhaustive), relaxed counterexample, objective weights, HiGHS cross-check, context mapping, link limits, refusal of resource grids, reference solver, plan checks, closed-loop controller run |
| `tests/integration/test_milp_formulation_exports.py` | 4 tests on the exports of notebook 19, recomputing the stored examples |
| `results/milp_formulation/`, `figures/19/` | Exports and figures of notebook 19 |
| `docs/stage2-formulation-report.md` | This report |

**Modified (documentation only).** `README.md`, `docs/methodology.md`
(section 9), `docs/next-stage-milp.md` (status, formulation section,
notebook split; see the correction in section 4), `docs/notebooks.md`,
`docs/running-experiments.md`, `docs/reproducibility.md`,
`docs/refactoring-report.md` (pointer to this report), `results/README.md`,
`figures/README.md`, and the docstring of `fl_downlink/__init__.py`.

**Unchanged.** The public interfaces of `fl_downlink.buffers`,
`fl_downlink.forecasting` and `fl_downlink.rolling_horizon`. The frozen
protocol (`pyproject.toml`, `pytorchexample/`), all 3,226 historical
artefacts and the code and outputs of notebooks 01–18.

## 2. Methodological decisions taken

1. **Time convention.** At epoch $t$ the planning steps $k = 0, 1, 2$ are
   intervals $t, t+1, t+2$. The forecast $F_{u,k}$ is the forecast with
   horizon $h = k+1$ issued at origin $t$, and the observed queue
   $Q_{u,t}$, which contains $A_{u,t}$, is data. This is exactly the
   convention of `BufferSimulator`, `ForecastProvider` and
   `run_rolling_horizon`.
2. **Exact tail drop.** One binary overflow indicator per user and step, and
   two rows with the tightest valid constants ($F_{u,k}$ and $B_u$). A
   proof shows that every feasible drop equals $\max(0, q - s + F - B)$; the
   relaxation without binaries is rejected because it admits voluntary drops.
3. **Objective.** Lexicographic: fewest planned drops, then least accumulated
   queue occupancy (a delay proxy through Little's law). Weighted solves are
   allowed only with integer forecasts and the proved sufficient weight
   $w_d = w_q(H\sum_u B_u + 1)$; continuous forecasts require a pre-emptive
   solve (`minimize_static_lex` in DOcplex).
4. **Reference solvers.** Exhaustive enumeration is the ground truth for small
   instances. HiGHS, the open-source MILP solver shipped with SciPy, is used
   only to cross-check the matrix form on small instances; it is not a
   controller and solves no realistic instance.
5. **Interfaces.** A CPLEX solver will implement `PlanSolver` and return a
   `MilpPlan` through `plan_from_solution`, which replays the plan with the
   exact dynamics. `MilpController` plugs into `run_rolling_horizon` without
   changes to it.
6. **Resource blocks.** The OFDMA extension (RB counts or binary assignment)
   is documented. `instance_from_context` refuses configurations with a
   resource grid rather than ignoring them.

## 3. Verification performed in this environment

Linux sandbox, Python 3.13.18, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1; no
PyTorch, Flower, DOcplex or CPLEX.

| Check | Result |
|---|---|
| `python -m pytest` | 181 passed, 8 skipped (the PyTorch-dependent tests of Stage I); 189 tests collected |
| `tests/unit/test_milp_formulation.py` | 29 passed |
| Mutation check of the exhaustive test (rows removed or big-M constants halved) | each of the six mutants detected in 12–20 of 20 random instances |
| Notebook 19, executed end to end by the headless runner (about 4 s) | all assertions passed |
| Numbers quoted in notebook 19 versus its exports | all match (script check) |
| `python scripts/verify_provenance.py` | protocol digests reproduced; 3,226/3,226 historical artefacts unchanged; 20/20 historical notebooks with original code and outputs |

Main results of notebook 19:

* The matrix form accepts exactly the integer points that reproduce tail drop
  (262,584 points over 100 small instances, no mismatch).
* The planned dynamics equal `BufferSimulator` on 300 random plans.
* HiGHS reproduces the enumeration optimum on 50 small instances.
* Equal weights accept more drops than the lexicographic optimum in 16 of 60
  random instances, while the sufficient weight reproduces the lexicographic
  optimal set in all 60.
* The three-step horizon resolves ties that $H = 1$ cannot.

## 4. Correction of an earlier document

`docs/next-stage-milp.md` (Stage I) suggested that a drop weight
$w_d > H w_q$ would prevent voluntary drops without binaries. Notebook 19
disproves this: a voluntary drop can replace a later tail drop one for one,
with the same number of drops and lower occupancy, so no weight prevents it.
The section has been rewritten and the correction is stated there.

## 5. Open methodological decisions

These must be settled before notebook 20 is run (details in
`docs/milp-formulation.md`, section 11):

1. **Forecast input:** integer counts or continuous means, or quantiles or
   scenarios to reflect burstiness.
2. **Objective details:** pre-emptive or weighted solve, the tolerances of
   the lexicographic stages, and a possible fairness criterion.
3. **Tie-breaking rule:** ties are frequent (three optimal plans in the first
   example) and affect reproducibility.
4. **Terminal condition** at $t+H$.
5. **Horizon:** $H = 1$ versus $H = 3$.
6. **Capacity model:** aggregate packets or resource blocks.
7. **Solve-time budget** per epoch and the fallback when a time limit is
   reached.
8. **Evaluation protocol** of notebook 21, frozen before any run, including
   when the test partition is opened.

Prerequisites outside the formulation:

* install and license CPLEX, and pin `docplex` and `cplex` in a new
  `requirements/stage2-extras.txt`;
* re-execute notebook 17 (then 18 and 19) in the WSL2 environment with
  PyTorch before using its forecasts.

## 6. Limitations

* Exhaustive validation covers small instances only; the general claim rests
  on the proof.
* HiGHS is not CPLEX: the DOcplex model, CPLEX's tolerances and its
  multiobjective implementation still have to pass the acceptance criteria
  of notebook 20.
* Realistic instances (capacity 4–61 packets per TTI, buffers 3–15 or 25–148
  packets in the notebook 18 design) have been built but not solved.
* The model plans against point forecasts, and its drops are *planned*
  drops. Realised losses can only be measured in closed loop (notebook 21).

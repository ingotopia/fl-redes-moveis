# Mathematical formulation of predictive buffer management

*Stage II, version 1 (23 November 2026). Implemented in `fl_downlink/milp.py`,
validated without CPLEX in `notebooks/19_milp_mathematical_formulation.ipynb`
and `tests/unit/test_milp_formulation.py`. No CPLEX solve has been run yet.*

> **Status (2 December 2026).** This document describes the *auxiliary* buffer
> sub-model with an aggregate per-TTI capacity. It is not the supervisor's
> Eq. (40). The full model, with OFDMA, MCS, channel gains, energy harvesting,
> the battery and finite buffers, is implemented for the offline case in
> `fl_downlink/ofdma_milp.py` ([eq40-implementation-report.md](eq40-implementation-report.md)).
> This sub-model is kept as a validated reference for the buffer rows.

At every transmission time interval (TTI) a base station decides how many
queued downlink packets each of its users receives. The decision uses the
forecasts of notebook 17 for the next $H$ TTIs, is optimised over that
horizon and only its first step is applied; the plan is recomputed at the
next TTI from the observed queues (rolling or receding horizon; Sethi &
Sorger, 1991). This document states the optimisation problem solved at one
decision epoch.

## 1. Scope

* One base station with three users, finite per-user buffers and an
  aggregate transmission capacity per TTI. The three stations of the project
  do not share resources, so each solves its own problem at each epoch.
* Initial horizon $H = 3$ TTIs (the forecast horizon of notebook 17); $H = 1$
  is the special case used for comparison.
* Packets are the unit of arrivals, service and buffer space. Channel quality,
  packet sizes and per-packet delays are not modelled; queue occupancy is the
  delay proxy (section 7).

## 2. Time convention

The model uses exactly the convention of the simulator
(`fl_downlink.buffers`) and of the rolling-horizon loop
(`fl_downlink.rolling_horizon`). At decision epoch $t$:

| Model symbol | Meaning | Source in the code |
|---|---|---|
| $q_{u,0} = Q_{u,t}$ | packets queued at the start of interval $t$; contains the arrivals $A_{u,t}$ | `DecisionContext.state.queue` |
| step $k \in \{0, \dots, H-1\}$ | interval $t + k$ | — |
| $F_{u,k} = \hat A_{u,t+k+1 \mid t}$ | forecast of the arrivals at the end of interval $t+k$, issued at origin $t$ with horizon $h = k+1$ | `ForecastBlock.counts[:, k]` or `.mean[:, k]`, target `target_ttis[k]` $= t+k+1$ |
| $s_{u,k}$ | packets of user $u$ transmitted in interval $t+k$ | decision; only $s_{u,0}$ is applied |
| $d_{u,k}$ | planned tail drops at the end of interval $t+k$ | simulator's $d_{u,t+k+1}$ |
| $q_{u,k+1}$ | planned queue at epoch $t+k+1$ | simulator's $Q_{u,t+k+1}$ |

After the decision, the simulator applies $s_{u,0}$ and the **realised**
arrivals $A_{u,t+1}$, which the controller never sees, and the next epoch
starts from the observed $Q_{u,t+1}$. Notebook 19 checks this mapping: with
forecasts equal to the arrivals, the planned queues and drops coincide with
the simulator's for 300 random plans.

## 3. Sets, parameters and variables

**Sets.** Users $u \in \mathcal U = \{1, 2, 3\}$; planning steps
$k \in \mathcal K = \{0, \dots, H-1\}$.

**Parameters.**

| Symbol | Domain | Meaning |
|---|---|---|
| $Q_u$ | $\mathbb Z_{\ge 0}$, $Q_u \le B_u$ | observed queue at epoch $t$ |
| $B_u$ | $\mathbb Z_{\ge 0}$ | buffer size (packets) |
| $C_k$ | $\mathbb Z_{\ge 0}$ | transmission capacity of interval $t+k$ (constant $C$ in the current design) |
| $c_u$ | $\mathbb Z_{\ge 0}$, optional | per-user link limit (`BufferConfig.per_user_cap`) |
| $F_{u,k}$ | $\mathbb R_{\ge 0}$ | forecast arrivals: integer counts (`forecast_count`) or continuous means (`forecast`) |

**Decision variables.**

| Variable | Domain | Meaning |
|---|---|---|
| $s_{u,k}$ | $\mathbb Z_{\ge 0}$ | service (packets transmitted) |
| $q_{u,k+1}$ | $[0, B_u]$ | planned queue after interval $t+k$ |
| $d_{u,k}$ | $\mathbb R_{\ge 0}$ | planned drops at the end of interval $t+k$ |
| $z_{u,k}$ | $\{0, 1\}$ | overflow indicator ($1$ when the buffer overflows) |

With $U = 3$ and $H = 3$ the model has 36 variables (9 general integers, 9
binaries, 18 continuous), 9 equality rows and 30 inequality rows. With integer
forecasts every feasible $q$ and $d$ is integral, so they can stay continuous.

## 4. Constraints

For all $u \in \mathcal U$ and $k \in \mathcal K$, with
$y_{u,k} = q_{u,k} - s_{u,k} + F_{u,k}$ (the occupancy before tail drop):

$$
\begin{aligned}
&(1)\quad s_{u,k} \le q_{u,k} && \text{only queued packets can be served}\\
&(2)\quad \textstyle\sum_{u} s_{u,k} \le C_k && \text{transmission capacity}\\
&(3)\quad s_{u,k} \le c_u && \text{optional link limit}\\
&(4)\quad q_{u,k+1} = q_{u,k} - s_{u,k} + F_{u,k} - d_{u,k} && \text{packet conservation}\\
&(5)\quad 0 \le q_{u,k+1} \le B_u, \quad d_{u,k} \ge 0 && \text{buffer limits}\\
&(6)\quad d_{u,k} \le F_{u,k}\, z_{u,k} && \text{drops only on overflow}\\
&(7)\quad d_{u,k} \le q_{u,k} - s_{u,k} + F_{u,k} - B_u\, z_{u,k} && \text{drops at most the excess}\\
&(8)\quad s_{u,k} \in \mathbb Z_{\ge 0}, \quad z_{u,k} \in \{0, 1\}
\end{aligned}
$$

with $q_{u,0} = Q_u$ as data. Constraint (1) is the reason why a packet cannot
be served before it arrives: arrivals of interval $t+k$ enter $q_{u,k+1}$ and
can only be served from interval $t+k+1$ on.

## 5. Exact representation of tail drop

The simulator drops exactly the overflow,
$d_{u,k} = \max(0, y_{u,k} - B_u)$, and never drops a packet that fits. The
maximum is represented with the binary $z_{u,k}$ and two "big-M" rows (6)–(7)
whose constants are tight: $F_{u,k}$ and $B_u$ (Vielma, 2015, reviews such
formulations and the importance of small constants).

**Proposition.** (a) Every point satisfying (1)–(8) has
$d_{u,k} = \max(0, y_{u,k} - B_u)$ for all $u, k$. (b) Conversely, every
service plan that satisfies (1)–(3) under the tail-drop dynamics, with
$q, d$ given by those dynamics and $z_{u,k} = 1$ exactly when
$y_{u,k} > B_u$, satisfies (1)–(8).

*Proof.* Two bounds hold at every feasible point: $y_{u,k} \ge F_{u,k} \ge 0$
because $s_{u,k} \le q_{u,k}$, and $y_{u,k} - B_u \le F_{u,k}$ because
$q_{u,k} \le B_u$ ($Q_u \le B_u$ for $k = 0$). (a) By (4) and (5),
$d_{u,k} = y_{u,k} - q_{u,k+1} \ge y_{u,k} - B_u$. If $z_{u,k} = 0$, (6) gives
$d_{u,k} \le 0$, so $d_{u,k} = 0$ and then $y_{u,k} \le B_u$: the drop is
$0 = \max(0, y_{u,k} - B_u)$. If $z_{u,k} = 1$, (7) gives
$d_{u,k} \le y_{u,k} - B_u$, hence $d_{u,k} = y_{u,k} - B_u \ge 0$, which again
equals the maximum. (b) If $y_{u,k} > B_u$, then $z_{u,k} = 1$ and
$d_{u,k} = y_{u,k} - B_u$ satisfy (6), by the second bound, and (7) with
equality. If $y_{u,k} \le B_u$, then $z_{u,k} = 0$ and $d_{u,k} = 0$ satisfy (6)
trivially and (7) because $y_{u,k} \ge 0$. Constraints (1)–(5) hold by
construction. $\square$

At $y_{u,k} = B_u$ both values of $z_{u,k}$ are feasible with $d_{u,k} = 0$;
this does not affect the objective. Notebook 19 also confirms the proposition
by exhaustive enumeration: for small instances, every integer point
$(s, d, z)$ in a box is feasible for the matrix form if and only if it
reproduces tail drop.

**Why the binaries are needed.** Without (6)–(7), constraints (4)–(5) only
impose $\max(0, y - B) \le d \le y$, and the optimiser may plan *voluntary*
drops. Example: $B = 2$, $Q = 0$, $C = (1, 1)$, $F = (2, 2)$. Tail drop admits
two packets in the first interval, serves one in the second and drops one of
the next two arrivals: drops 1, accumulated queue $2 + 2 = 4$. The relaxed
model instead drops one packet that fits in the first interval and ends with
drops 1 and queue $1 + 2 = 3$, which is lexicographically better and
physically impossible.

## 6. Objective: fewest drops, then least accumulated occupancy

The problem is the lexicographic minimisation

$$
\operatorname{lexmin}\Big(\; D = \sum_{u}\sum_{k} d_{u,k},\;\; S = \sum_{u}\sum_{k} q_{u,k+1} \Big)
$$

subject to (1)–(8): first the fewest planned drops, then, among plans with
that number, the least accumulated queue occupancy. Two equivalent ways of
solving it:

* **Pre-emptive (sequential).** Minimise $D$; add
  $D \le D^\ast$ (plus a tolerance) and minimise $S$. CPLEX's multiobjective
  algorithm proceeds this way, optimising objectives by decreasing priority and
  restricting each lower-priority objective to solutions optimal for the
  higher-priority ones, with absolute and relative tolerances per objective
  (IBM, CPLEX User's Manual, "Solving multiple objective problems"). DOcplex
  exposes it as `Model.minimize_static_lex(exprs)` and
  `Model.set_multi_objective(sense, exprs, priorities, ...)`, both requiring
  CPLEX 12.9 or later (DOcplex `docplex.mp.model` documentation). This is the
  method for continuous forecasts.
* **Weighted, with a sufficient weight.** Minimise $w_d D + w_q S$. With
  integer forecasts all drops are integers, so two plans with different $D$
  differ by at least one, while $S \in [0, H \sum_u B_u]$. Any
  $w_d > w_q\, H \sum_u B_u$ therefore orders plans by $D$ first and by $S$
  among equal $D$, and the weighted and lexicographic problems have the same
  optimal set; the code uses $w_d = w_q (H \sum_u B_u + 1)$
  (`fl_downlink.milp.sufficient_drop_weight`). For continuous forecasts no
  such bound exists in general, so the weighted form is not used. Sherali &
  Soyster (1983) analyse the relation between pre-emptive and weighted
  formulations of multi-objective programmes.

**Equal weights are not enough.** With $B = (1, 1)$, $Q = (1, 1)$,
$C = (1, 1)$ and $F = ((1, 0), (0, 0))$, the lexicographic optimum serves
user 1 first and loses nothing (drops 0, occupancy 3). With $w_d = w_q = 1$
the unique optimum serves user 2 first and lets user 1's arrival be dropped
(drops 1, occupancy 1, weighted value 2 < 3): a lost packet would be traded
for two packet-TTIs of queue.

**Why occupancy as the second criterion.** By Little's law (Little, 1961) the
time-average number of packets in a queue equals the arrival rate times the
mean time in the system; notebook 18 verifies a discrete, exact version of
this identity for the simulator ($\sum_t Q_t = \sum (\text{delay} + 1)$ over
transmitted packets plus the ages of queued ones). Minimising accumulated
occupancy therefore favours short queueing delays without tracking packets.

**Ties.** Several plans can be optimal (the first example of notebook 19 has
three). The reference solver breaks ties by serving more packets earlier and
then favouring lower user indices; this is a convention of the test code, not
part of the model. The rule for CPLEX is an open decision (section 10).

## 7. Rolling-horizon use and the value of $H = 3$

At epoch $t$ the controller (`fl_downlink.milp.MilpController`) builds the
instance from the `DecisionContext`, solves it, checks the plan against the
exact dynamics and returns $s_{\cdot,0}$; `run_rolling_horizon` then applies it
with the realised arrivals and moves to $t+1$. The forecasts used are those of
notebook 17 issued at origin $t$; their availability and the separation from
realised arrivals are enforced upstream (`ForecastProvider`).

Example of what the longer horizon adds: $B = (1, 2)$, $Q = (1, 1)$,
$C = (1, 1, 1)$, $F_1 = (0, 0, 0)$, $F_2 = (1, 1, 2)$. With $H = 1$, serving
user 1 or user 2 is equivalent (drops 0, occupancy 2): a tie that only a
tie-breaking rule can settle. With $H = 3$ only serving user 2 first avoids a
drop (drops 0, occupancy 7); serving user 1 first leaves user 2 unable to
absorb its burst of two packets at $t+3$ (best continuation: drops 1,
occupancy 6).

## 8. Interfaces implemented for the controller

| Object | Role |
|---|---|
| `PlanningInstance` | data of one problem: $Q$, $B$, $C_k$, $F$, optional $c_u$, origin, users |
| `instance_from_context(context, horizon, forecast)` | builds it from the rolling-horizon `DecisionContext` (`forecast="counts"` or `"mean"`); refuses configurations with a resource grid (section 9) |
| `rollout(instance, service)` | exact planned dynamics; raises `InfeasibleDecision` like the simulator |
| `build_linear_model(instance)` | solver-independent matrix form: bounds, integrality, $A_{ub}$, $A_{eq}$, row names, objective vectors for $D$ and $S$ |
| `Objective`, `sufficient_drop_weight` | lexicographic or weighted objective |
| `PlanSolver` (protocol), `MilpPlan` | what a solver must return: service, planned queues, drops, overflow, totals, status, solver name, time, MIP gap |
| `plan_from_solution`, `check_plan` | convert and verify a solver's solution against the exact dynamics |
| `MilpController` | rolling-horizon controller: plan, verify, apply the first step |
| `EnumerationSolver` | exact reference solver for small instances (tests only) |

A CPLEX solver for notebook 20 implements `PlanSolver`: it creates the
variables with `integer_var_dict`, `continuous_var_dict` and
`binary_var_dict`, adds constraints (1)–(7), sets the objective with
`minimize_static_lex` (or the weighted form), applies the solver settings
(threads, deterministic parallel mode, time limit) and returns a `MilpPlan`
through `plan_from_solution`. The public interfaces of `fl_downlink.buffers`,
`forecasting` and `rolling_horizon` are unchanged.

## 9. Extension to OFDMA resource-block assignment

In an OFDMA downlink the scheduler assigns time–frequency resource blocks
(RBs) to users every TTI, and the number of packets an RB carries depends on
the user's channel and modulation and coding scheme (Capozzi et al., 2013).
The aggregate capacity (2) is the special case of one shared pool. Two
extensions keep the rest of the model unchanged:

* **RB counts** (homogeneous RBs; this is the `ResourceGrid` option of the
  simulator). Integer variables $m_{u,k} \ge 0$ with
  $$\textstyle\sum_u m_{u,k} \le N_{\mathrm{RB}}, \qquad s_{u,k} \le r_{u,k}\, m_{u,k},$$
  where $r_{u,k}$ is the number of packets per RB. Because $s_{u,k}$ is an
  integer, $s_{u,k} \le r_{u,k} m_{u,k}$ is equivalent to
  $s_{u,k} \le \lfloor r_{u,k} m_{u,k} \rfloor$, the simulator's service limit.
* **Binary RB assignment** (frequency-selective rates). Binaries
  $x_{u,n,k} \in \{0, 1\}$ for each RB $n$ with
  $$\textstyle\sum_u x_{u,n,k} \le 1 \;\;\forall n, k, \qquad s_{u,k} \le \sum_n r_{u,n,k}\, x_{u,n,k}.$$
  If the rates do not depend on $n$, every permutation of RBs between users
  gives an equivalent solution; the count formulation then removes this
  symmetry and should be preferred.

The binary form adds $U \times N_{\mathrm{RB}} \times H$ binaries (225 for 25
RBs, three users and $H = 3$), which matters for the solver limits discussed
in [next-stage-milp.md](next-stage-milp.md). Rates $r_{u,n,k}$ for future TTIs
would themselves be forecasts, and allocation rules of a particular standard
(e.g. groups of RBs) become additional linear constraints on $x$. Neither
extension is implemented: `instance_from_context` raises
`NotImplementedError` for configurations with a resource grid.

## 10. Status

| Component | Implemented | Validated mathematically (without CPLEX) | Depends on CPLEX |
|---|---|---|---|
| Time convention and mapping to the simulator | yes (`rollout`, `instance_from_context`) | equality with `BufferSimulator` on 300 random plans; tests | — |
| Constraints (1)–(5), conservation, limits, capacity | yes | proof; random plans (integer and continuous forecasts); exhaustive enumeration | — |
| Exact tail drop (6)–(7) | yes | proposition with proof; exhaustive enumeration of integer points; relaxed counterexample | — |
| Lexicographic objective | yes (enumeration; weighted form for integer data) | sufficient weight proved and checked on 60 random instances; equal-weight counterexample | pre-emptive solve with `minimize_static_lex` (continuous forecasts) |
| Matrix form | yes (`LinearModel`) | an open-source MILP solver (HiGHS through SciPy) reproduces the enumeration optimum on 50 small instances | CPLEX model built with DOcplex |
| Controller interface | yes (`MilpController`, `PlanSolver`, `MilpPlan`) | closed-loop run with the enumeration solver on a toy problem | `DocplexSolver` (notebook 20) |
| Realistic instances (notebook 18 design: capacity 4–61 packets per TTI, buffers 3–15 or 25–148 packets) | data path only | — | all solving, timing and closed-loop evaluation (notebooks 20–21) |
| Resource-block extension | no (documented) | — | — |

## 11. Open methodological decisions

1. **Forecast input:** integer counts (all-integer model, exact weighted
   form) or continuous means (pre-emptive solve); possibly upper quantiles or
   scenarios to account for burstiness, which notebook 18 shows to drive
   losses at moderate load.
2. **Objective details:** pre-emptive versus weighted solve; tolerances of the
   lexicographic stages; whether to add a fairness criterion (e.g. the largest
   per-user drop total), given that notebook 18 shows the rules differing
   mainly in *who* loses packets.
3. **Tie-breaking** among optimal plans, so that closed-loop results are
   reproducible across solvers and runs.
4. **Terminal condition:** whether the queue left at $t+H$ needs a penalty
   beyond its inclusion in $S$.
5. **Horizon:** $H = 1$ versus $H = 3$ (and whether forecasts beyond
   $h = 3$ are worth producing).
6. **Capacity model:** aggregate packets per TTI (current) or resource blocks
   (section 9).
7. **Solve-time budget** per epoch and the behaviour when a time limit is hit
   (fall back to the incumbent or to a reference rule).
8. **Evaluation protocol:** scenarios, loads and buffers inherited from
   notebook 18, paired comparisons by seed, and when the test partition (TTIs
   4251–5000) is opened.

## References

*Peer-reviewed*

* Ben Taieb, S., Bontempi, G., Atiya, A. F., & Sorjamaa, A. (2012). A review
  and comparison of strategies for multi-step ahead time series forecasting
  based on the NN5 forecasting competition. *Expert Systems with
  Applications*, 39(8), 7067–7083. https://doi.org/10.1016/j.eswa.2012.01.039
* Bui, N., Cesana, M., Hosseini, S. A., Liao, Q., Malanchini, I., & Widmer, J.
  (2017). A survey of anticipatory mobile networking: Context-based
  classification, prediction methodologies, and optimization techniques.
  *IEEE Communications Surveys & Tutorials*, 19(3), 1790–1821.
  https://doi.org/10.1109/COMST.2017.2694140
* Capozzi, F., Piro, G., Grieco, L. A., Boggia, G., & Camarda, P. (2013).
  Downlink packet scheduling in LTE cellular networks: Key design issues and
  a survey. *IEEE Communications Surveys & Tutorials*, 15(2), 678–700.
  https://doi.org/10.1109/SURV.2012.060912.00100
* Little, J. D. C. (1961). A proof for the queuing formula: $L = \lambda W$.
  *Operations Research*, 9(3), 383–387. https://doi.org/10.1287/opre.9.3.383
* Sethi, S. P., & Sorger, G. (1991). A theory of rolling horizon decision
  making. *Annals of Operations Research*, 29(1), 387–415.
  https://doi.org/10.1007/BF02283607
* Sherali, H. D., & Soyster, A. L. (1983). Preemptive and nonpreemptive
  multi-objective programming: Relationship and counterexamples. *Journal of
  Optimization Theory and Applications*. https://doi.org/10.1007/BF00934527
* Vielma, J. P. (2015). Mixed integer linear programming formulation
  techniques. *SIAM Review*, 57(1), 3–57. https://doi.org/10.1137/130915303

The forecasting references of the project (Ben Taieb & Hyndman, 2014;
Liboschik et al., 2017; Tashman, 2000; and the federated-forecasting studies)
are listed in [methodology.md](methodology.md).

*Official documentation*

* IBM. DOcplex, `docplex.mp.model` — `set_multi_objective`,
  `minimize_static_lex`, `set_time_limit`, `integer_var_dict`,
  `continuous_var_dict`, `binary_var_dict`.
  https://ibmdecisionoptimization.github.io/docplex-doc/mp/docplex.mp.model.html
* IBM. CPLEX User's Manual, "Solving multiple objective problems" (CPLEX
  22.1). https://www.ibm.com/docs/zh/SSSA5P_22.1.0/ilog.odms.cplex.help/CPLEX/UsrMan/topics/multiobj/multiobj_solving.html
* IBM. CPLEX LP file format, "Multiobjective optimization in LP file format"
  (priorities, weights, AbsTol, RelTol).
  https://www.ibm.com/docs/en/SSSA5P_22.1.1/ilog.odms.cplex.help/CPLEX/FileFormats/topics/LP_MultiObj.html
* IBM. CPLEX parameters, "parallel mode switch" and "global thread count".
  https://www.ibm.com/docs/en/SSSA5P_22.1.1/ilog.odms.cplex.help/CPLEX/Parameters/topics/ParallelMode.html,
  https://www.ibm.com/docs/en/SSSA5P_22.1.1/ilog.odms.cplex.help/CPLEX/Parameters/topics/Threads.html

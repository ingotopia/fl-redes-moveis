# Stage II, Phase A: online Eq. (40), energy sufficiency and the value of knowing arrivals

This document describes the first phase of the revision the supervisor asked
for on 6 December 2026. It covers what was implemented, the methodological
choices, how to run it and what the development pilot shows. It is technical
documentation (British English); the report for the supervisor is written in
Portuguese at the end of Phase A, after the CPLEX run.

* **Status:** implemented and tested; development pilot with HiGHS done in
  the sandbox; registered run with CPLEX in WSL2 pending. Nothing is frozen,
  and no packet size, buffer rule or energy level is adopted yet.
* **Scope of Phase A:** no forecaster; Stage I training partition only
  (TTIs 201–3500); Eq. (40a)–(40p) unchanged; no Markov chain, QoS, fairness,
  priorities or hybrid agent.
* **Next step:** run notebook 20b with CPLEX in WSL2 (stages `s0,s1` first),
  then review. Notebooks 21 and 22 start only after that review.

## 1. What was implemented

| Item | Where | Notes |
|---|---|---|
| Online controller | `fl_downlink/eq40_online.py` | new module; plans each window with `ofdma_milp` unchanged |
| Phase A runner | `fl_downlink/eq40_online_experiments.py` | cases, energy certificate, policy set, offline reference, outputs, post-hoc verification |
| Configuration | `config/stage2/eq40_online_v1.json` | draft; pins `eq40_offline_v1.json` (version 1.0.0) by digest |
| Notebook | `notebooks/20b_online_value_of_information.ipynb` | staged execution; notebook 20 unchanged |
| CPLEX limit in ticks | `ofdma_milp.solve_cplex(det_time_limit_ticks=...)` | optional, default unchanged; recorded in the settings |
| Tests | `tests/unit/test_eq40_online.py` (53), `tests/unit/test_eq40_online_experiments.py` (15), `tests/integration/test_notebook_20b_stages.py` (2), one new adapter test | timing, leakage, execution rules, conservation, feasibility, optimality, proven optimality, reproducibility; the notebook computes every requested stage |

The older online modules (`rolling_horizon.py`, `buffers.py`,
`forecasting.py`, `milp.py`) are not used and not changed. They model an
abstract capacity and decide the service of TTI t after seeing the arrivals
of t, which is not the convention the supervisor fixed for this phase.

## 2. Timing convention (decision (d) of the audit, §5.3)

At the end of TTI t the controller observes $Q_t$ (queues after the
transmissions of t) and $b_t$ (battery after the consumption of t). It plans
TTIs t+1 … t+H with Eq. (40), using T = H and initial state $(Q_t, b_t)$, and
executes only TTI t+1. Inside TTI t+1:

1. the arrivals are admitted with tail drop, $d_{t+1} = \max(0, Q_t + A_{t+1} - F)$, before any transmission;
2. the harvest is stored, and whatever exceeds $B_{max}$ is discarded;
3. the executed allocation transmits;
4. $(Q_{t+1}, b_{t+1})$ is the new state and the controller replans.

Two consequences follow. A transmission during t+1 cannot recover packets
dropped at its start. With H = 1 the plan cannot depend on arrivals two or
more TTIs ahead: it can only change the occupancy of the queues, and through
it later drops.

## 3. Information sets

The simulator builds what each policy sees; a policy never receives the
realised data.

* **Arrivals:** `none` (the window's arrivals are zero), `perfect` (the true
  arrivals of the window, an oracle used only to measure the value of the
  information), or a forecaster with `forecast(history, horizon)`. A
  forecaster receives only the arrivals already realised in the run
  (`history` has one row per executed TTI) and must return non-negative
  integers. It is used in Phase B, after `fl_downlink.forecasting.to_counts`.
* **Channel and energy (D1):** `oracle` (true gains and harvest of the window,
  the same for every policy) or `causal` (the large-scale gain of each user on
  every resource block and the mean harvest of the process). With energy
  certified sufficient (section 6), the MCS choice does not depend on the
  gains, because Eq. (40) has no power cap.

## 4. Execution rule (D2b)

The first TTI of a plan is checked first. An invalid plan raises
`InfeasiblePlan`, because it is a defect of the policy. A plan is invalid if
it puts two assignments on one resource block (40b), assigns a disabled link,
or plans a negative, non-integer or over-capacity service (40c). Then:

* **`truncate` (main rule):** $s_{exec} = \min(s_{plan}, \text{admitted})$.
  The decision is the pair $(x, s)$ of Eq. (40); reality can only lower the
  service.
* **`fill` (sensitivity):** $s_{exec} = \min(\text{admitted}, \lfloor \text{bits}(x)/\ell \rfloor)$.
  The allocated blocks carry every admitted packet that fits, as a
  transmitter that fills its transport blocks would.
* **Energy correction (causal information only):** if the allocation does not
  fit the battery under the true gains, assignments are removed in decreasing
  order of true energy until it fits, and the service is cut to the remaining
  bits.
* **Release:** users left with no packet to send release their resource
  blocks ((40j)).

Every correction is counted per TTI. With oracle information and perfect
arrivals, no correction occurs (tested).

## 5. Policies and the decomposition of the gain

| Policy | Arrival information | Window | Role |
|---|---|---|---|
| A0-H3, A0-H1 | none | 3, 1 | the MILP without knowledge of future arrivals |
| B-H3, B-H1 | perfect | 3, 1 | the same MILP with the true arrivals of the window |
| LQF | none | 1 | each resource block to the longest remaining queue (highest MCS that fits the expected energy) |

All MILP policies receive the same solver budget, and all policies the same
channel and energy information.

**Decomposition.** Under the timing of section 2, B-H1 already knows the
arrivals of the TTI it plans, which A0 cannot see. A controller without
arrival information can therefore never serve a packet in the TTI in which it
arrives: it plans only for the packets already queued. The gain of B-H3 over
A0-H3 is split into:

* **next-TTI knowledge:** A0-H3 − B-H1. Its size depends on the timing
  convention: if the scheduler observed the arrivals before allocating, it
  would vanish by construction. A one-step forecast competes for it;
* **anticipation:** B-H1 − B-H3, the gain from arrivals two or three TTIs
  ahead. This is what multi-step forecasts add.

The pilot (section 10) shows that the first part dominates. This is why the
decomposition, and not only the total, is reported.

**Choices among equally good plans.** When no arrival is expected and the
resource blocks cannot serve every queued packet, Eq. (40) is indifferent
between users (every packet weighs the same in Φ). Energy use is not priced
either. These choices stay with the solver (HiGHS or CPLEX) and may differ
between them. LQF is the deterministic reference without arrival information.

## 6. Energy: is it non-limiting in every TTI? (H5 revision)

**Finding at the article's literal level.** The literal level has a peak
harvest of 112 mW, i.e. a mean of 56 µJ per TTI, and a battery of 208 µJ.
Sending one packet costs little (a median of at most 8.7 µJ in the windows
checked), but the radio capacity of far users is limited by energy. Giving
all 15 resource blocks at the top MCS to a far user costs a median of
0.7–8.4 mJ per TTI (seed 42, BS1–BS3, TTIs 1000 and 2000, 200 TTIs each).
Energy therefore changes the decisions at the literal level, contrary to what
the light load of notebook 20, block B.3, suggested.

**Certificate.** The function is `eq40_online_experiments.energy_certificate`.
The most expensive allocation a TTI admits uses the top MCS on every resource
block, for the user with the largest Eq. (3) energy on it (energy grows with
the SNR threshold). Starting from the initial battery, the battery is charged
with the true harvest (capped at $B_{max}$) and discharged by that
allocation. A TTI is *certified* when the energy available covers it; a
failing TTI resets the battery to empty, the worst case. In a certified TTI
no decision of any policy can be cut by (40k)–(40m). The certificate needs no
solver and no policy.

**Hypothesis adopted for Phase A (pending review).** Harvest and battery of
the literal level are multiplied *together* by κ = 1000 (a mean of 56 mJ per
TTI, a battery of 208 mJ, initial battery half full). The rows (40k)–(40m)
stay in the model; κ only makes them slack. Development check (seed 42,
three windows of 200 TTIs per station), certified fraction of TTIs:

| κ | 1 (literal) | 10 | 100 | 1000 | 10000 |
|---|---|---|---|---|---|
| per window | 0–87.5% | 0–99% | 91–100% | 100% (all 1,800 TTIs) | 100% |

Stage 1 of notebook 20b repeats the certificate for every case it runs and
lists any failing TTI (criterion O7). The calibrated level of notebook 20
(0.381 mW mean harvest) and κ < 1000 stay as exploratory references.

## 7. Traffic and buffer stress

The arrivals are the Stage I training series, unchanged, with no intensity
transformation in this version. With sufficient energy, 15 resource blocks of
933 bits carry at most ⌊13 995/ℓ⌋ whole packets per TTI for one user, and
splitting the blocks among users can only lower this. The mean offered loads
over the training partition (five seeds) are 4.82, 11.99 and 18.15 packets
per TTI at BS1, BS2 and BS3.

| ℓ (bits) | capacity (packets/TTI) | load BS1 | load BS2 | load BS3 |
|---|---|---|---|---|
| 776 | 18 | 0.27 | 0.67 | 1.01 |
| 1,109 | 12 | 0.40 | 1.00 | 1.51 |

The buffer rule is $F_j = \lceil D \lambda_j \rceil$, with D = 2 and D = 4
TTIs. The two packet sizes are candidates near the operational limit; neither
is adopted. A single packet size keeps the natural heterogeneity of the three
stations, so no homogeneous or heterogeneous scenario is constructed.

## 8. Diagnostics

* **Offline reference C (stage 3):** Eq. (40) offline over the first 24 TTIs
  of each case, with true data and the same initial state. Every online
  trajectory is feasible for that problem, so C bounds the objective of every
  policy over those TTIs. For the online B policies the bound is only
  approximate, because their last windows look up to two TTIs further.
* **First-decision regret (stage 4):** at each epoch along a policy's
  trajectory, two perfect-information problems are solved over the next three
  TTIs from the observed state, one unconstrained and one with the first TTI
  fixed to the executed decision. A positive drop regret is an *anticipation
  opportunity*: knowing the arrivals would have changed the decision and
  avoided drops within three TTIs. The diagnostic never feeds back into the
  decisions.
* **Integrity (criteria O1–O7):** `eq40_online_experiments.verify_outputs`
  rebuilds each case's realised data, checks that the digest matches, and
  re-checks every stored trajectory with `verify_solution`, together with
  the packet and energy balances.

## 9. Solver protocol and timing (H9)

* **CPLEX (registered runs):** 22.2.0.0, one thread, deterministic mode,
  random seed 2026, relative gap 0. The absolute gap is 0.999: the objective
  is an integer at every integer point, so a gap below 1 proves optimality.
  The deterministic limit is 14,000 ticks per solve, the same for every
  policy; it is about 10 s on the WSL2 machine (median 1,404 ticks/s in
  notebook 20) and is a ceiling, not an expected time. A solve without an
  incumbent executes no transmission and is counted (`fallbacks`).
  Interrupted solves are reported apart.
* **HiGHS (sandbox):** no limit, relative gap 0, so every solve is proven
  optimal. HiGHS has no deterministic limit.
* **Proven optimality:** a solve counts as proven optimal with status
  `optimal`, or with CPLEX's `optimal_tolerance` when the absolute gap is
  below 1 (`eq40_online.proven_optimal`). Every other status counts as
  interrupted, including a stop at a limit with an incumbent (CPLEX statuses
  131 and 132 of the deterministic limit are labelled `limit_feasible` and
  `limit_no_solution`). The regret of stage 4 is reported only when both of
  its solves are proven optimal.
* **Interrupted solves (rule of 7 December 2026, chosen by the user).** An
  interrupted solve is accepted when its bound proves the incumbent's planned
  drops minimal (`eq40_online.drops_proven`): bound > Ω × planned drops − 1.
  The backlog of a window is below Ω, so every solution with fewer drops has
  an objective of at most Ω × D − 1. The incumbent is executed, and the solve
  is counted and reported apart. Stage 0 lets stage 2 run if, for A0-H3 and
  B-H3, the median is at most 2 s, every interrupted solve has its drops
  proven and every solve has an incumbent. Over each stage with at least 100
  solves per policy, criterion O8 also requires interrupted solves to be at
  most 2% of each MILP policy's solves. The rule declared before the first
  run required zero interrupted solves. The first CPLEX stage 0
  (`20261207T042544Z-cplex`) proved 79 of 80 solves optimal, with medians of
  0.26 s (A0-H3), 0.046 s (B-H3) and 0.005 s (H = 1), at about 1,340
  ticks/s. One A0-H3 window stopped at 14,014.7 ticks (10.4 s, 152,816 nodes)
  with objective 102 and bound 101 and no planned drops; the limit stayed at
  14,000 ticks.
* **Stage 3** has its own limits: 420,000 ticks with CPLEX (about 300 s on
  the WSL2 machine, the offline level of notebook 20) and 120 s with HiGHS.
  It solves one long offline window per case.
* **Measured in the sandbox (HiGHS 1.x through SciPy 1.18.1, two cores):**
  - a three-TTI window at full scale (15 resource blocks, 3 users, 15 MCSs;
    2,067 variables) took 4–21 s to prove optimal at the literal energy level
    and about 1 s at κ = 1000;
  - one-TTI windows took about 0.02 s;
  - short limits are not a remedy: at 1 s, HiGHS incumbents were often
    suboptimal, some with avoidable drops.

  Stage 0 measures the CPLEX times before anything larger runs.
* Solve times of seconds do not show feasibility within a 1 ms TTI. Decision
  quality is evaluated in simulation, separately from timing.

## 10. Development pilot (HiGHS, sandbox)

Folder: `results/eq40_online/exploratory/sandbox-highs-pilot/` (see its
`README.md`). Stage I seed 42, one window per station starting at TTI 209,
100 TTIs, energy factor 1000, oracle channel and energy information, rule
`truncate`. These are development numbers from a single window: they show
mechanisms and orders of magnitude, not effect sizes.

**Integrity.** Notebook 20b re-checked all 79 stored runs against Eq. (40)
on rebuilt realised data (`verification.csv`); every check passed. The packet
balance closed exactly, and the largest energy residual was
2.8 × 10⁻¹⁵ J. All 5,980 online window solves and the 1,200 regret solves
were proven optimal (HiGHS, gap 0): 80 in stage 0, 4,800 in stage 2, 300
plus 1,200 regret solves in stage 4, and 800 in stage 5. There were no
fallbacks, no execution corrections and no energy-limited TTI.

**Solve times (stage 2, 1,200 windows per policy).** Median 0.22 s for
A0-H3 and 0.27 s for B-H3 (99th percentiles 2.9 s and 2.7 s, maxima 9.0 s
and 7.4 s); 0.014 s for the one-TTI windows. They grow with the load (BS3 at
1,109 bits: medians 0.8–1.6 s).

**Energy (stage 1, 12 cases × 100 TTIs).**

| κ | 1 (literal) | 10 | 100 | 1000 |
|---|---|---|---|---|
| certified TTIs, worst case (BS1 / BS2 / BS3) | 0 / 0 / 0% | 8 / 19 / 67% | 94 / 100 / 100% | 100 / 100 / 100% |
| LQF drops (sum of 12 cases; 13,632 arrivals) | 5,627 | 2,235 | 2,206 | 2,206 |
| LQF energy-limited TTIs | 83 | 2 | 0 | 0 |

At the literal level energy more than doubles the drops of a fixed causal
policy. From κ = 100 it no longer changes them, and at κ = 1000 the
certificate covers every TTI.

**Value of knowing arrivals (stage 2; drops in 100 TTIs).**

| BS | ℓ | D | F | load | arrivals | A0-H3 | A0-H1 | LQF | B-H1 | B-H3 | next-TTI | anticipation |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BS1 | 776 | 2 | 3, 4, 4 | 0.24 | 439 | 88 | 88 | 88 | 19 | 19 | 69 | 0 |
| BS1 | 776 | 4 | 6, 7, 8 | 0.24 | 439 | 7 | 7 | 7 | 0 | 0 | 7 | 0 |
| BS1 | 1,109 | 2 | 3, 4, 4 | 0.37 | 439 | 88 | 88 | 88 | 19 | 19 | 69 | 0 |
| BS1 | 1,109 | 4 | 6, 7, 8 | 0.37 | 439 | 7 | 7 | 7 | 0 | 0 | 7 | 0 |
| BS2 | 776 | 2 | 7, 8, 10 | 0.73 | 1,318 | 310 | 310 | 310 | 43 | 34 | 267 | 9 |
| BS2 | 776 | 4 | 13, 16, 20 | 0.73 | 1,318 | 37 | 37 | 40 | 6 | 0 | 31 | 6 |
| BS2 | 1,109 | 2 | 7, 8, 10 | 1.10 | 1,318 | 321 | 326 | 321 | 198 | 181 | 123 | 17 |
| BS2 | 1,109 | 4 | 13, 16, 20 | 1.10 | 1,318 | 179 | 185 | 210 | 172 | 156 | 7 | 16 |
| BS3 | 776 | 2 | 10, 13, 15 | 0.92 | 1,651 | 192 | 195 | 192 | 22 | 5 | 170 | 17 |
| BS3 | 776 | 4 | 20, 25, 29 | 0.92 | 1,651 | 8 | 9 | 6 | 0 | 0 | 8 | 0 |
| BS3 | 1,109 | 2 | 10, 13, 15 | 1.38 | 1,651 | 443 | 450 | 475 | 432 | 427 | 11 | 5 |
| BS3 | 1,109 | 4 | 20, 25, 29 | 1.38 | 1,651 | 414 | 417 | 462 | 419 | 393 | −5 | 26 |

The load is the window's mean arrivals per TTI over ⌊13 995/ℓ⌋.
Next-TTI = A0-H3 − B-H1; anticipation = B-H1 − B-H3.

What the pilot shows:

1. **Knowing the arrivals helps, but mostly through the next TTI.** Over the
   12 cases A0-H3 drops 2,094 packets and B-H3 1,234; the difference splits
   into 764 from next-TTI knowledge and 96 from anticipation. The first part
   is large at loads below about 1 with D = 2 (69–267 drops in 100 TTIs).
   There, every policy without arrival information serves a packet at least
   one TTI after it arrives, which takes about one TTI of arrivals off the
   buffer's headroom. The three such policies drop exactly the same here
   (88, 310, 192).
2. **Anticipation is smaller but present wherever buffers fill.** It ranges
   from 5 to 26 drops in 100 TTIs at BS2 and BS3 (1–16% of the drops of
   A0-H3), and it exceeds the next-TTI part at high load with D = 4 (BS2 at
   1,109 bits: 16 against 7; BS3: 26 against −5).
3. **The extremes are visible.** BS1, and every case at D = 4 with a load
   below 1, loses at most 37 packets in 100 TTIs. BS3 at 1,109 bits (load
   1.38) loses 393–427 even with perfect knowledge of the window, where the
   total gain is 16–21.
4. **Differences of a few packets are within the noise of choices among
   equally good plans:** at BS3, 1,109 bits, D = 4, B-H1 drops 5 more than
   A0-H3. One window per case cannot resolve them; the CPLEX run and more
   windows can.
5. **LQF is not better than A0.** Summed over the cases, LQF drops 2,206 and
   A0-H3 2,094; LQF is worse at high load (BS3 at 1,109 bits: 462–475 against
   414–443).

**Anticipation opportunities (stage 4; 1,109 bits, D = 4).** These are
epochs in which a decision taken without arrival information leads to
avoidable drops within three TTIs:

| | BS1 | BS2 | BS3 |
|---|---|---|---|
| A0-H3: epochs (of 100) / regret drops | 6 / 7 | 29 / 79 | 62 / 217 |
| LQF: epochs (of 100) / regret drops | 6 / 7 | 45 / 88 | 75 / 130 |

The regret windows overlap, so regret drops are not additive along a
trajectory. The regret also mixes both parts of the gain, because the
perfect-information window includes the next TTI.

**Sensitivity (stage 5; BS2 and BS3, 1,109 bits, D = 4).** Under `fill`,
A0-H3 and B-H3 drop exactly what they drop under `truncate` (179 and 156;
414 and 393). With causal channel and energy information, A0-H3 drops 180
and 410 and B-H3 drops 156 and 393. Neither choice changes the comparison.

**Offline reference (stage 3, 24 TTIs, HiGHS with 120 s per solve).** C was
proven optimal in the 8 BS1 and BS2 cases (0.9–50 s each). In all 8, B-H3
dropped as many packets over the first 24 TTIs as C (0 or 2). All 4 BS3
solves stopped at the limit. Three ended with poor incumbents (233–288
drops in 24 TTIs, where the online policies dropped 0–100); the fourth
(776 bits, D = 4) ended with an unproven incumbent without drops. The sandbox
therefore gives no reference for BS3; the CPLEX run will try again.

## 11. Running it in WSL2

From the project folder, with the `.venv` environment that has CPLEX:

```bash
cd ~/fl-redes-moveis-etapa2
source .venv/bin/activate
python -m pytest tests/unit/test_eq40_online.py tests/unit/test_eq40_online_experiments.py tests/unit/test_cplex_adapter.py -q
```

Then open `notebooks/20b_online_value_of_information.ipynb` (kernel
`.venv (fl-redes-moveis)`) and run all cells. The first code cell holds three
settings:

* `STAGES_TO_RUN = "s0,s1"` on the first run (a few minutes). Read the stage 0
  table and its decision rule. Then set `"s2"`, and afterwards `"s3,s4,s5"`.
* `RUN_ID_TO_CONTINUE`: empty on the first run. Later runs need the id that
  the first run printed, so that every stage goes into the same folder.
* `REUSE_FOLDER`: empty to compute. To read a stored execution, give its
  folder, for example `results/eq40_online/exploratory/sandbox-highs-pilot`.
* `SMOKE_TEST`: when true, every selected stage runs on one tiny case (four
  TTIs) and writes to a separate folder ending in `-smoke`. It checks the
  whole pipeline with the real solver in a few minutes and produces no
  result. Run it once, with `STAGES_TO_RUN = "s0,s1,s2,s3,s4,s5"`, before the
  real stages.

An unknown stage id stops the notebook, and so does a selected stage that
writes no output. So does a kernel that imported an older version of the
modules (`eq40_online_experiments.stale_modules`): restart the kernel after
updating the code, because Python does not re-read a module already
imported. The first delivery (7 December 2026) lacked both checks:
it compared `"s0"` with the folder name `"s0_timing"`, so in WSL2 every stage
was skipped silently and no solve ran. `tests/integration/test_notebook_20b_stages.py`
now runs the notebook's computing branch in smoke mode with HiGHS, so the
same failure cannot pass the test suite again.

The environment variables `EQ40_ONLINE_STAGES`, `EQ40_ONLINE_RUN_ID`,
`EQ40_ONLINE_REUSE` and `EQ40_SOLVER` override these settings when the notebook
is run from a terminal. Each stage writes its outputs after every case, so an
interrupted stage keeps the cases already done. Rerunning that stage,
however, recomputes it from the start.

## 12. Limitations and open points

* The pilot uses one Stage I seed and one window per station. The CPLEX run
  extends this only after stage 0.
* The next-TTI part of the gain depends on the timing convention (section 5).
  Whether the no-prediction reference of Phase B should be A0, or a naive
  forecast such as persistence or the historical mean, is for the supervisor
  to decide.
* Choices among equally good plans stay with the solver (section 5).
* κ = 1000 is a hypothesis that makes energy irrelevant by construction.
  Bringing energy back is a later step.
* Only the training partition is read. No parameter is chosen from results
  favourable to any forecaster, and no forecaster runs in Phase A.

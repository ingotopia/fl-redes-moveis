# Offline Eq. (40) implementation report

This report answers item 9 of the supervisor's decision document of
2 December 2026: which equations were implemented, which tests were run,
what they showed, which constraints still need attention and which
methodological decisions remain open. It follows the compliance audit
(`docs/stage2-compliance-audit.md`), whose traceability matrix (section 4.2)
was updated with this work.

* **Date:** 2 December 2026.
* **Scope:** the **offline** problem of Document A, Eq. (40a)–(40p), with
  perfect knowledge of arrivals, channel gains and harvested energy
  (decision 4). No online model, no experiment, no agent.
* **Status:** implemented and verified with HiGHS and exhaustive enumeration,
  and run with CPLEX in WSL2. There, the full edition was verified, CPLEX
  matched enumeration, and it solved the scale fixture up to T = 12
  (section 7.1). That first CPLEX validation exposed a false positive of the
  independent verifier, not of the model. With the corrected verifier, the
  re-run in WSL2 passed every check on all 30 instances (section 7.2).

## 1. Summary

| Question | Answer |
|---|---|
| Which equations were implemented? | All of Eq. (40a)–(40p), literally, with Document A's indices, symbols and SI units, in `fl_downlink/ofdma_milp.py`. Also the supporting Eqs. (1)–(3), (10)–(12), (20)–(21), (28), (35) and (38). The base article's harvesting chain (Eqs. (6)–(7)) is not implemented. Document A (Section 3.4) places it outside the MILP, and H_i enters Eq. (40) as an exogenous sequence (decision of 2 December 2026). |
| Which tests were run? | 185 new tests in three files. In the sandbox, 173 ran and passed, and the 12 that need the `cplex` module were skipped. In WSL2 every test passed, the CPLEX tests included: 378 on 2 December 2026, with no warning; that count included the 5 tests of the harvest sampler removed afterwards. The sandbox suite now gives 354 passed, 20 skipped (8 need PyTorch, 12 need CPLEX). Also `scripts/validate_eq40.py`, with HiGHS in the sandbox and with CPLEX in WSL2. |
| What was obtained? | Correctness evidence only. HiGHS matched exhaustive enumeration on 70 random tiny instances, and every solution passed an independent verifier. The weight Ω gave the same (D, Φ) as a two-stage lexicographic solve on every instance. Packet decisions replayed identically in `BufferSimulator`. In WSL2, CPLEX 22.2.0.0 (full edition) matched enumeration on the 30 instances of part A and solved the scale fixture to optimality up to T = 12 (27,504 variables) in 2.7–11.5 s. Solver timings on the labelled synthetic fixture are sizing evidence, not results (sections 4.4 and 7.1). |
| Which constraints still have problems? | None is implemented incorrectly. Section 6 lists properties of the published formulation that affect how results must be read: redundant rows, energy not being priced, free non-storage of harvest, and the interaction of Ω with the MIP-gap tolerance. One numerical hazard, energies far below the solver tolerances when written in joules, was found and fixed (section 5.3). The first CPLEX validation exposed a false positive of the verifier, which compared rounded integers with an unrounded battery; it was fixed (section 7.1). |
| Which decisions remain open? | D1 (online channel and energy information), a new D2b (how a plan made with forecasts is executed when the realised arrivals differ), D3 (scenario parameters the article does not give), D4 (integer rule for forecasts) and D5 (solver budget, tolerances and tie-breaking). See section 8. |

## 2. Files

| File | Content |
|---|---|
| `fl_downlink/ofdma_milp.py` (new) | `Eq40Instance` (SI units, validation, Eqs. (2)–(3), disabled links, Ω); `build_eq40_model` (one labelled row per scalar constraint); `verify_solution` (independent formula-level check); `brute_force_optimum` (exhaustive enumeration); `solve_highs`, `solve_highs_lexicographic`, `solve_cplex`, `cplex_payload`; `derive_states`; `trajectory`; `replay_with_buffer_simulator` |
| `fl_downlink/cplex_runtime.py` (new) | Which CPLEX Python uses: module path and versions, a size probe above the Community Edition limits, classification of error 1016, discovery of the COS installation, library hashes |
| `fl_downlink/ofdma_parameters.py` (new) | Base-article parameters with their units as printed and their sources, the unit analysis, the list of missing parameters, and two labelled fixtures (tiny, for enumeration; scale, for solver sizing) |
| `scripts/check_cplex_runtime.py` (new) | Report and verdict: `full_edition`, `community_edition` or not installed |
| `scripts/validate_eq40.py` (new) | Part A, correctness with three solvers; part B, sizing on the scale fixture. Writes `results/eq40_validation/validation-<timestamp>.json` |
| `tests/unit/test_ofdma_milp.py`, `test_cplex_adapter.py`, `test_ofdma_parameters.py`, `_fake_cplex.py` (new) | Tests (section 4); `_fake_cplex.py` is a stand-in for the subset of the CPLEX API that the adapter uses, solving with HiGHS |
| `pytest.ini`, `tests/conftest.py` | marker `requires_cplex`; such tests are skipped when the module is absent |
| `requirements/stage2-extras.txt` (new) | `cplex` and `docplex`, installed as extras (the frozen `pyproject.toml` is untouched) |
| `notebooks/20_milp_buffer_management.ipynb` | Markdown structure re-scoped to the offline Eq. (40) with CPLEX; still no code and no outputs |
| `docs/stage2-compliance-audit.md`, this report, `README.md`, `docs/notebooks.md`, `docs/next-stage-milp.md`, `fl_downlink/__init__.py` | documentation |

Unchanged: `fl_downlink/milp.py`, which remains the auxiliary aggregate-capacity
model; Stage I; `pyproject.toml`; `pytorchexample/`; historical results,
checkpoints and hashes.

## 3. Equations implemented

Every row of the matrix carries a label with Document A's 1-based indices,
for example `40c[i=2,j=1]`. Two-sided constraints become two rows:
`40f.lower`/`40f.upper` and `40k.lower`/`40k.upper`. (40m) and (40n) are
variable bounds; (40o) and (40p) are variable domains. Per TTI the model has
N·J·M₊ + 4J + 2 variables and N + 9J + 3 rows. At the base article's
dimensions (N = 15, J = 10, M₊ = 15) this gives:

| T | Variables (binary / general integer / continuous) | Rows | Non-zeros |
|---|---|---|---|
| 3 | 6,876 (6,780 / 90 / 6) | 324 | 27,557 |
| 6 | 13,752 (13,560 / 180 / 12) | 648 | 55,177 |
| 12 | 27,504 (27,120 / 360 / 24) | 1,296 | 110,414 |

Every size is above the 1,000-variable limit of the Community Edition, so the
formulation was not reduced to fit it. The equation-by-equation mapping, with
the test names, is the updated matrix in section 4.2 of the audit.

Choices that are not in Document A but are needed to implement it:

* **Disabled links.** A zero gain fixes the four `x[i,n,j,·]` at 0. Eq. (2) is
  never evaluated for it, so nothing is divided by zero (Document A,
  Section 2.5). Negative or non-finite gains are rejected as invalid data.
* **MCS ordering.** Rates and thresholds must be positive and strictly
  increasing (Eq. (1)). This catches tables in the wrong order. Thresholds
  must be linear; a value in dB is not detected automatically, which is why
  the parameter registry records the unit reading (section 5).
* **Energy unit of the matrix**, explained in section 5.3.

## 4. Tests executed and what they showed

### 4.1 Unit tests

Command: `python -m pytest -q` (sandbox: Python 3.13, NumPy 2.5.3,
SciPy 1.18.1, 2 CPUs).

| File | Tests | What they check |
|---|---|---|
| `test_ofdma_milp.py` | 145, all passed | Units and derived quantities: Eqs. (2) and (3), including Document A's 2 W × 0.01 s = 0.02 J; τr in bits; Ω; dB to linear; 23 invalid inputs. One structural test per row family (40b)–(40l) and one for the domains (40m)–(40p), with coefficients, senses and right-hand sides checked by hand. One mutation test per constraint: a feasible point is perturbed so that the constraint fails, and both the matrix and the independent verifier must report exactly the expected families. Behaviour, solved with HiGHS: subcarrier exclusivity, a user with no enabled link, MCS choice under scarce energy, no subcarrier without packets, empty battery, energy causality, Document A's battery example, energy (Eq. (35)) and packet (Eq. (12)) balances, lexicographic priority. Agreement with enumeration on 40 random instances, with the BufferSimulator replay on 15, JSON records, the microjoule regression tests, the near-integer regression tests of section 7.1, and the round trip of instance records |
| `test_cplex_adapter.py` | 30: 18 passed and 12 skipped here; all 30 passed in WSL2 | The data handed to CPLEX reproduces the matrix exactly, with senses following the equations. Two-sided rows are refused. Error 1016 and licence errors are classified. COS installations are discovered, also from PATH whatever their name, and library hashes are matched. The licence environment is recorded without secrets. The adapter's round trip, the error-1016 path and the size-probe verdicts are exercised with the stand-in. Skipped without CPLEX: that the module is the full runtime, agreement with HiGHS and enumeration on 10 instances, and the sizes and settings recorded by CPLEX |
| `test_ofdma_parameters.py` | 10, all passed | Base-article table and units, the unit of r must be chosen explicitly, the list of pending parameters, the absence of a Markov generator, labelled fixtures |

Mutation tests require that each perturbation is reported as exactly the
expected set of families. Where a constraint is implied by others, it cannot
fail alone, and the expected set says so. (40d) fails together with the bound
of (40n), because (40d) follows from (40e) and Q ≥ 0. The lower side of (40f)
fails together with (40h), because it follows from (40h) whenever Q ≥ 0.
(40f.upper) and (40g) are the same inequality.

### 4.2 Independent cross-checks

* **Three solution paths agree.** Exhaustive enumeration does not use the
  matrix; it enumerates every subcarrier assignment and every
  (d, z, s) allowed by (40c)–(40j) and (40n). The verifier evaluates the
  equations from the arrays. HiGHS solves the matrix. On 40 random instances
  in pytest (seeds 0–39) and 30 in the validation script (seeds 1000–1029),
  the HiGHS optimum equals the enumerated optimum. Both solutions pass the verifier. The enumerated
  solution also passes the matrix check. The two-stage lexicographic solve
  (min D, then min Φ) gives the same (D, Φ) as (40a) with Ω.
* **Which constraints bind.** On the 40 random instances, removing one row
  family and re-solving changes the optimum in this many instances:

  | (40b) | (40c) | (40d) | (40e) | (40f) lower | (40f) upper | (40g) | (40h) | (40i) | (40j) | (40k) lower | (40k) upper | (40l) |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | 7 | 20 | 0 | 20 | 0 | 0 | 0 | 9 | 5 | 0 | 0 | 3 | 8 |

  Every family that can change the optimum does so on this set, so the
  agreement with enumeration is not vacuous. The zeros are explained in
  section 6. Drops occur at the optimum in 31 of the 40 instances, and energy
  binds in 8.
* **The tests detect wrong code.** Six faults were injected one at a time
  into the builder, and each made tests fail:

  | Injected fault | Failing tests |
  |---|---|
  | Q₀ missing from the right-hand side of (40i) | 32 |
  | H_i missing from (40k.upper) | 14 |
  | energies halved in (40l) | 62 |
  | (40j) removed | 4 |
  | B_max bound not converted to the energy unit | 66 |
  | Ω replaced by 1 | 34 |

### 4.3 Time convention against the existing simulator (decision 3)

`BufferSimulator` stores the queue *after admission* and admits the arrivals
of epoch t + 1 at the end of epoch t. Eq. (40) stores the queue *after
transmission* and admits A_i at the start of TTI i. Starting the simulator
from Q₀ with one leading zero-service step that admits A₁, epoch i is TTI i:

* `queue_before[i] = Q[i−1] + A[i] − d[i]` (Eq. (10));
* `served[i] = s[i]` and `queue_before[i] − served[i] = Q[i]`;
* the simulator's drop at epoch i − 1 equals d[i].

`replay_with_buffer_simulator` checks all three. It was consistent on the
HiGHS solutions of 15 random instances in pytest and 30 in the script. A wrong
drop is detected. For the online loop of decision D2 this mapping has one
practical consequence. The state handed to the planner at the end of TTI t
must be Q_t = `queue_before − served` of epoch t. The simulator's state after
the step already contains A_{t+1}, so reading it would leak the realised
arrivals into a plan that should use Â_{t+1|t}.

### 4.4 Solver sizing on the synthetic fixture (not results)

`synthetic_scale_fixture` uses the article's N, J, MCS table, σ², gain range,
H_max and B_max. Its other values are placeholders, labelled as such in every
record: τ = 1 ms, r read as kbit/s per resource block, ℓ = 400 bits,
log-uniform gains, i.i.d. uniform harvest, b₀ = 0, F = 10, Q₀ = 0 and Poisson
arrivals. HiGHS (SciPy 1.18.1) in the sandbox (2 CPUs, 7.8 GiB) gave:

| Load (packets/user/TTI) | T | Energy scale | Status | Gap | Time |
|---|---|---|---|---|---|
| 2 | 3 | 1, 0.05, 0.01 | optimal | 0 | 0.2–2.1 s |
| 2 | 6 | 1, 0.05, 0.01 | optimal | 0 | 0.6–2.7 s |
| 3 | 3 | 1, 0.05, 0.01 | optimal | 0 | 2.0–28.3 s |
| 3 | 6 | 0.01 | time limit (60 s) | 28.4% | 60 s |
| 4 | 3 | 1, 0.01 | time limit (60 s) | 7.1% | 60 s |
| 4 | 6 | 0.01 | time limit (60 s) | 22.9% | 60 s |

Peak memory stayed below 300 MB. The only conclusion drawn is about the
solver budget: offline instances at the article's dimensions become hard as
soon as the load approaches the radio capacity, so the CPLEX time limits and
gaps must be measured (section 7) before T and the number of instances of
notebook 20 are fixed.

## 5. Units and parameters (decision 2)

### 5.1 Base article (Carvalho et al., 2017)

`fl_downlink/ofdma_parameters.py` records the published values with their
units as printed. These are N = 15, J = 10, M = 16 (15 positive-rate levels),
T from 3 to 12, cell radius 467 m, minimum distance 70 m and σ² = 4.74·10⁻¹⁶ W.
Gains lie between 10⁻¹⁰ and 10⁻⁸, H_max is 112 mW and B_max 208 mW. Each
setting has 3,000 instances, solved with CPLEX. The article generates its
harvest profiles with a 7-state Markov chain. Document A (Section 3.4) states
that this chain is not part of the proposed MILP: a harvest sequence, however
generated, is a parameter of the offline instance. The project does not
implement the chain, and H_i is an exogenous input of Eq. (40)
(decision of 2 December 2026). The extension's own parameters (ℓ, F_j, Q₀, A) come from Document A,
which defines them without values.

* **Rates.** The article prints "r in bps". Every printed rate equals
  ⌊168 × LTE CQI efficiency⌋ (3GPP TS 36.213, Table 7.2.3-1), and a test checks
  this for all 15 levels. 168 is the number of resource elements of one
  resource-block pair in a 1 ms subframe, so the values are bits per resource
  block per millisecond (kbit/s per resource block). The code refuses to pick
  a reading: `article_mcs` needs an explicit `rate_unit`.
* **SNR thresholds.** No unit is printed. Read as linear ratios, they span
  −5.2 to 20.4 dB, the usual LTE CQI range; read as dB, 109.6 would be
  implausible. Document A requires linear values in Eq. (2). The reading is
  marked *inferred*.
* **Energies.** H_max and B_max are printed in mW, that is, as energy per TTI
  divided by τ. In joules they are P × 10⁻³ × τ, so τ is required, and it is
  not given.
* **Energy budget (derived from published values, not an experiment).** At
  the top MCS and the smallest printed gain, one allocation needs
  σ²γ/α = 0.52 mW, and all 15 subcarriers together need 7.8 mW, against an
  article harvest of up to 112 mW. With the published magnitudes, the energy
  rows can bind only in TTIs whose harvest is below about 8 mW, or for gains
  below the printed range. The generation of the H_i sequences should take
  this into account.

### 5.2 Missing parameters (D3)

Only the physical and experimental parameters that an instance needs remain
pending. None has a default anywhere in the code, and they are to be
discussed with the supervisor before the definitive experiments:

* the TTI duration τ;
* the units of the MCS table: r, and the linear reading of γ;
* how the channel gains α are generated (path loss, shadowing, fading,
  variation per subcarrier);
* how the exogenous harvest sequences H_i are generated or obtained;
* the packet size ℓ and the buffer capacities F_j;
* the initial conditions b₀ and Q₀;
* the source of the arrivals A.

**Update (notebook 20).** Draft values for every item above are now proposed,
with sources, units and sensitivity levels, in `config/stage2/eq40_offline_v1.json`
(version 1.0.0, pending supervisor review) and justified in
`docs/stage2-experimental-parameters.md`. They are used only by the
exploratory runs of notebook 20 until the protocol is frozen.

Removed from the list (decision of 2 December 2026): the transition matrix and the
initial distribution of the article's Markov chain, and the reproduction of
its seven states, because the chain is not part of Eq. (40). The maximum
transmit power was also removed, because Eq. (40) does not use it.

### 5.3 Energy unit of the matrix (hazard found and fixed)

With the article's magnitudes, one allocation costs between 10⁻¹¹ and
10⁻⁷ J, while solver feasibility tolerances are absolute: 10⁻⁶ in CPLEX and
10⁻⁷ in HiGHS. Written in joules, the model let HiGHS serve two packets with
1.2·10⁻⁷ J from a battery holding 10⁻⁷ J. It ended at −2·10⁻⁸ J and reported
"optimal" with objective 0 instead of 1. The verifier accepted the solution,
because its tolerance had an absolute floor of 10⁻⁷.

* **Fix.** Rows (40k)–(40l) and the bounds (40m) are now written in an energy
  unit of u joules, u = 10^(⌊log₁₀ max(B_max, max H)⌋ − 2), which is 1 µJ at
  the article's magnitudes. Solutions are always reported in joules. This is
  a change of unit, (40k)–(40m) multiplied by 1/u, not a reformulation. The
  verifier's energy tolerance now has a floor of u instead of 1 J.
* **Evidence.** Two regression tests (T = 1 and T = 3) and a test that the
  verifier rejects the overdraft.

## 6. Constraints that still need attention

None is implemented wrongly. These are properties of the published
formulation that change how results must be read; none was reformulated.

| Item | Finding | Consequence |
|---|---|---|
| Redundant rows | (40d) follows from (40e) with Q ≥ 0. The lower side of (40f) follows from (40h) with Q ≥ 0. (40g) is the upper side of (40f). The lower side of (40k) follows from (40m) and b ≥ 0. None ever changed the optimum. | Kept literally for traceability; presolve removes them. |
| (40j) | It never changed the optimal value. It only forbids subcarriers for users who send nothing. | Necessary for the semantics, not for the value. |
| Energy is not priced | (40a) does not depend on E. Once (40c) holds, extra subcarriers or more expensive MCSs cost nothing in the objective. The verifier reports such releasable allocations. | Energy figures from a solution are those of one optimal plan, not the minimum energy. A tie-break (for example a second stage minimising Σ E) would be a new criterion, to be decided (D5). |
| Free non-storage of harvest | Document A, Section 8.5, allows ω_i above the overflow. Battery trajectories are therefore not unique; the verifier reports harvest refused although the battery had room. | Report "harvest not stored" as a decision of one optimal plan, not as a physical loss, or fix a tie-break (D5). |
| Solver tolerances and the verifier | Found in the WSL2 run: integers within the integrality tolerance, with the slack absorbed by the battery, made the verifier report a false (40l) violation. | Fixed (section 7.1). Rows are checked on raw values, and the integer plan with an allowance for the energy hidden by integrality slack, at most 10⁻⁵ of an allocation's energy. |
| Ω and the MIP gap | With CPLEX's default relative gap of 10⁻⁴, the solver may stop while Φ is above its optimum by up to 10⁻⁴ × (Ω·D + Φ). D is still optimal while that slack is below Ω. | For exact lexicographic optima use `mip_rel_gap = 0` with `mip_abs_gap = 0.999` (the objective is integral), or the two-stage solve. Record the setting (D5). |
| Difficulty | Subcarriers and MCSs make many plans equivalent. HiGHS stopped at 7–28% gaps after 60 s on loaded fixtures (section 4.4). | Fix the CPLEX budget per instance from measured runs, and report gaps and statuses with every result. |

## 7. CPLEX: ready, and what must still run in WSL2

Ready:

* the adapter `solve_cplex`, which uses the `cplex` Python API. It sets time
  limit, relative and absolute gaps, threads, deterministic parallel mode,
  seed, working memory, node files and working directory. It records the
  requested and effective settings, the CPLEX version, status code and text,
  objective, best bound, relative gap, wall, CPU and deterministic time,
  nodes, the sizes reported by CPLEX, peak memory, the log and, optionally,
  an LP file. If the model is above 1,000 variables or rows and is solved, it
  records `edition = full`; error 1016 is recorded as
  `status = community_edition_limit`;
* `scripts/check_cplex_runtime.py`. It finds the COS installation, from the
  `CPLEX_STUDIO_DIR*` variables, from PATH entries of the form
  `<COS>/cplex/bin/<platform>` whatever the directory name, or from the default
  paths. It reports the module path and versions (module, pip distribution,
  runtime, docplex), whether libraries inside the `cplex` package are
  byte-identical to the installation, and the hints the runtime can use to find
  the installation (`which cpxchecklic`, PATH and LD_LIBRARY_PATH entries).
  A full runtime that depends on PATH can fall back to the Community Edition in
  a process started without that PATH, for example a Jupyter kernel. Criterion
  B1 of notebook 20 therefore repeats the check inside the notebook. It then solves a 1,500-variable, 1,499-row probe and prints
  `full_edition` or `community_edition`. The CPLEX API does not expose the
  licence holder, because academic and commercial licences run the same
  binary. A `full_edition` verdict together with a library match to the
  academic installation is the evidence;
* the 12 `requires_cplex` tests and part A of `scripts/validate_eq40.py`
  (CPLEX against HiGHS and enumeration).

### 7.1 Run in WSL2 (2 December 2026)

**Machine and software.** WSL2 on Linux 6.18 with 12 CPUs and 7.6 GiB of RAM;
Python 3.11.18, NumPy 2.4.6 and SciPy 1.17.1.

**Which CPLEX Python uses** (`scripts/check_cplex_runtime.py`, saved as
`results/eq40_validation/cplex_runtime.json`):

| Item | Recorded |
|---|---|
| COS installation | `/home/ingo/opt/ibm/ILOG/CPLEX_Studio2220` (academic CPLEX Optimization Studio 22.2.0) |
| `cplex` module | in the project's virtual environment; module version 22.2.0.0, pip distribution 22.2.0.1 |
| Runtime (`Cplex.get_version`) | 22.2.0.0 |
| docplex | 2.32.264 |
| Library match | `libcplex2220.so` inside the package is byte-identical (SHA-256 `eb0ed4720d42dd9d…`) to `cplex/bin/x86-64_linux/libcplex2220.so` of the COS installation |
| How the runtime finds the licence | `cpxchecklic` in the virtual environment's `bin` (placed there by `docplex config --upgrade`); no PATH, LD_LIBRARY_PATH or `CPLEX*` variable is involved |
| Size probe | 1,500 variables and 1,499 constraints solved, objective 750 as expected, in 0.10 s |
| Verdict | **full edition**: the academic runtime. The API does not report the licence holder; the library match identifies the academic installation. |

The package was upgraded before this delivery. A Jupyter kernel needs the
environment's `bin` on its PATH to find `cpxchecklic`; criterion B1 of
notebook 20 repeats the check inside the notebook.

**Tests.** All 374 tests of the suite at that point passed, the 12
`requires_cplex` tests included. These cover the full-edition probe, CPLEX =
HiGHS = enumeration on 10 instances, and the sizes and settings that CPLEX
reports. One deprecation warning came from a Stage I test; it is fixed in
this delivery (audit P2-6).

**Validation, part A** (30 synthetic tiny instances, seeds 1000–1029; CPLEX
with relative gap 0, one thread, seed 1):

* CPLEX matched enumeration on 30 of 30;
* HiGHS matched enumeration, and every enumeration and HiGHS solution
  passed the verifier;
* the two-stage lexicographic check and the `BufferSimulator` replay held on
  30 of 30;
* one CPLEX solution in 30 failed the verifier, so the run reported
  `VALIDATION FAILED`. A second run on 5 of the instances passed.

**Cause: a false positive of the verifier.** Solvers accept an integer within
their integrality tolerance (10⁻⁵ in CPLEX), and the continuous battery
absorbs that slack in (40l). The verifier rounded the integers before
evaluating (40l) with the unrounded battery, so it saw an energy mismatch of
up to 10⁻⁵ times one allocation's energy. HiGHS returns exact integers here
(largest deviation 0), which is why the HiGHS runs never showed it.

* **Reproduction.** A point consistent with a solver (a free binary at
  9·10⁻⁶, (40l) exact with the raw values) passes the matrix check and was
  rejected by the verifier, with a mismatch of 5·10⁻⁷ J.
* **Fix.**
  - Rows are now evaluated on the raw values, as the solver sees them.
  - The integer plan is replayed separately, with its battery recomputed from
    the rounded x. An allowance equal to the energy that the integrality
    tolerance can hide (10⁻⁵ times the energy of the enabled allocations, per
    TTI, cumulated) is permitted, and its actual size is reported as
    `integrality_energy_gap_j`.
  - Default tolerances follow CPLEX's: 10⁻⁶ feasibility, 10⁻⁵ integrality.
* **Evidence.** Three regression tests. The microjoule overdraft of
  section 5.3 is still rejected.
* **Recording.** Part A now records the largest integrality deviation of every
  solver, and the full instance and solution of any failure, so that it can
  be reproduced elsewhere. The confirmation is in section 7.2.

**Validation, part B: sizing on the synthetic fixture** (load 3, seed 0; not
results). CPLEX ran with 12 threads in deterministic mode. The first run used
the default gap and a 300 s limit; the second used relative gap 0, absolute
gap 0.999 and a 600 s limit.

| T | Variables | Rows | Energy scale | Status | Gap | Time | Peak memory |
|---|---|---|---|---|---|---|---|
| 3 | 6,876 | 324 | 1 / 0.05 | optimal / optimal | 0 / 0 | 2.7 / 2.9 s | 307 / 324 MB |
| 6 | 13,752 | 648 | 1 / 0.05 | optimal / optimal | 0 / 0 | 6.6 / 8.8 s | 457 / 504 MB |
| 12 | 27,504 | 1,296 | 1 / 0.05 | optimal / optimal | 0 / 0 | 11.5 / 11.5 s | 792 / 792 MB |

Every part B solution passed the verifier in its stricter, earlier form, and
CPLEX reported the closed-form sizes. At this load the full model is solved
to proven optimality within seconds on this machine. Heavier loads (section
4.4) remain to be measured before notebook 20 fixes its time limit.

### 7.2 Re-run with the corrected verifier (2 December 2026)

* **Tests.** 378 passed with no warning, the 12 `requires_cplex` tests
  included.
* **Part A** (same 30 instances and CPLEX settings,
  `results/eq40_validation/validation-20261202-182303.json`). Every check
  passed on 30 of 30: CPLEX against enumeration, HiGHS against enumeration,
  the verifier for the enumeration, HiGHS and CPLEX solutions, the matrix
  check, the lexicographic check and the `BufferSimulator` replay. Result:
  `VALIDATION PASSED`.
* **Integrality deviations.** The largest is 0 for HiGHS on every instance,
  and 5.74·10⁻⁷ for CPLEX on seed 1029. CPLEX ran deterministically (one
  thread, seed 1), so this is the solution of the first run.
* **Evidence on the cause.** On instance 1029, a binary off by 5.74·10⁻⁷
  would make the earlier verifier see a (40l) mismatch of 5.5·10⁻⁹ to
  2·10⁻⁸ J. Its limit there was at most 7.3·10⁻⁹ J, so it would have flagged
  at least 5 of the 6 possible allocations. This assumes NumPy draws the same
  instance on both machines.
* **Why this is not a proof.** The first run did not record which instance
  failed, only that one did, among seeds 1005–1029. The deviation at 1029 is
  consistent with that failure, but the variable that deviated was not
  recorded.

Installing the program is not evidence that Python uses it (decision 5).
Only the probe's verdict is, and it is recorded in section 7.1.

## 8. Pending methodological decisions

| Id | Decision | Status |
|---|---|---|
| D1 | Online information on channel gains and harvested energy for the TTIs of each window | Pending. The offline model uses perfect knowledge. Nothing in the code supplies future α or H to an online plan. |
| D2 | Planning window | **Resolved.** At the end of TTI t, Eq. (40) over TTIs t + 1, …, t + H from (Q_t, b_t), with Â_{t+h\|t}, h = 1, …, H, executing only the decision of TTI t + 1. Each window is an `Eq40Instance` with Q₀ = Q_t, b₀ = b_t and A = the forecasts, so the module needs no change. |
| D2b | Executing a plan made with forecasts when the realised A_{t+1} differs from Â_{t+1\|t} (new) | Pending. The planned s_{t+1} can exceed the admitted queue, and the simulator rejects such a service. Possible rules include serving min(s, Q̃) with the planned subcarriers, or re-solving TTI t + 1 with the realised arrivals. Only notebook 21 is affected. |
| D3 | Scenario parameters | Partly resolved. The base article was consulted and its values recorded. The article's Markov chain is excluded (decision of 2 December 2026), so H_i is exogenous. The remaining parameters are listed in section 5.2, to be discussed with the supervisor; the unit of r and the inferred linear γ need confirmation. |
| D4 | Integer rule for forecast arrivals | Pending (online only). |
| D5 | Solver budget and tie-breaking | Pending: time limit per instance, gap setting (section 6), threads, and whether energy or ω get a tie-break. The integrality tolerance can also be lowered from CPLEX's 10⁻⁵ if exact integer plans are preferred to the allowance of section 7.1. |
| D6 | CPLEX licence | **Resolved and verified** in WSL2: full edition, runtime 22.2.0.0 from the academic installation (section 7.1). |

## 9. Not done, by decision

No experiment was run and no result is claimed. No online model was built
(D1). The selection agent is not implemented, and no QoS, fairness or packet
priorities were added (decision 7). `fl_downlink/milp.py`, Stage I,
`pyproject.toml`, `pytorchexample/`, historical results, checkpoints and
hashes are unchanged.

## References

Carvalho, J. A. de; Saraiva, J. V.; Lima, F. R. M.; Maciel, T. F.;
Cavalcanti, F. R. P. *Resource allocation for OFDMA systems and energy
harvesting communications in multi-user offline scenarios*. XXXV Simpósio
Brasileiro de Telecomunicações e Processamento de Sinais (SBrT), 2017,
pp. 323–327. https://biblioteca.sbrt.org.br/articlefile/868.pdf

3GPP. TS 36.213, *Evolved Universal Terrestrial Radio Access (E-UTRA);
Physical layer procedures*, Table 7.2.3-1 (4-bit CQI table).

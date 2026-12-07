# Stage II compliance audit

This audit compares the repository with the supervisor's mathematical
formulation (Document A, Eq. (40)) and with the scientific decisions of the
Stage II brief. It was written before any correction: no file of the
repository was changed by it, apart from this report and the read-only
script `scripts/audit_stage2_compliance.py` that reproduces its numbers.

* **Date:** 2 December 2026.
* **State audited:** commit `79afa61` on branch `refactor/stage1-completion`,
  plus the uncommitted WSL2 working copy described in section 2.3.
* **Verdict:** **NON-COMPLIANT** with the approved optimisation scope.
  Stage I integrity and the federated forecasting layer comply. The buffer
  block of the existing MILP is correct and reusable. OFDMA, MCS, channel
  gains, power, energy harvesting and the battery are not implemented, and
  neither is Eq. (40) as a whole.
* **Update (2 December 2026, after the audit):** Eq. (40a)–(40p) is now
  implemented for the offline case in `fl_downlink/ofdma_milp.py`. It is
  verified against exhaustive enumeration and HiGHS, and a CPLEX adapter and
  a licence check are ready. **Verdict after the update: PARTIALLY
  COMPLIANT.** The offline formulation complies. Still pending: the CPLEX run
  in WSL2, the online model (blocked by D1), notebooks 21–22 and the
  experiments. Sections 1, 2.1, 3, 4.2, 4.3, 5.3, 5.4, 6.1, 7, 8, 10 and 11
  carry the update, marked **Update**; the rest is the audit as written.
  Details: `docs/eq40-implementation-report.md`. CPLEX was then run in WSL2.
  The full edition is verified: runtime 22.2.0.0, identical to the library of
  the academic COS 22.2.0 installation (report §7.1).
* **Update 2 (2 December 2026, notebook 20 protocol):** the scenario
  parameters of D3 are proposed in a versioned configuration,
  `config/stage2/eq40_offline_v1.json` (version 1.0.0, draft pending the
  supervisor's review). Literature-grounded choices are kept apart from our
  hypotheses (`docs/stage2-experimental-parameters.md`). Notebook 20 is
  executable: consistency tests and exploratory runs on the training
  partition, with the publication candidates locked until the protocol is
  frozen. D3 moves from BLOCKED to **PROPOSED, PENDING REVIEW**.
* **Update 3 (3 December 2026, CPLEX run of notebook 20):** the exploratory
  run with CPLEX 22.2.0.0 at the full level
  (`results/eq40_offline/exploratory/20261203T214646Z-cplex/`) passes all 14
  acceptance criteria, B1 and B2 included. Wherever CPLEX and the HiGHS
  cross-check both prove optimality, they agree exactly. 38 of the 96 solves
  stopped at the 60 s / 300 s limits, so the handling of stopped solves (H9)
  has to be decided before the publication candidates are run.
* **Update 4 (7 December 2026, Phase A of the revision of 6 December):**
  the online controller of decision (d) is implemented in
  `fl_downlink/eq40_online.py`, a new module that reuses Eq. (40) unchanged
  for every window; the older online modules are untouched. Proposals now on
  the table: D1 (oracle channel and energy information for the
  value-of-information diagnosis, causal variant as sensitivity) and D2b
  (execution rule `truncate`, `fill` as sensitivity). Energy (H5 revision):
  at the base article's literal level, energy does limit the radio capacity
  of far users, so the online study scales harvest and battery together by
  1000, a hypothesis backed by a per-TTI certificate. `solve_cplex` gained an
  optional deterministic limit in ticks (default unchanged). Notebook 20b and
  `config/stage2/eq40_online_v1.json` (draft) hold the Phase A protocol;
  details in `docs/stage2-online-phase-a.md`.

Status labels: **COMPLIANT** (*conforme*: implemented and validated by
executed tests); **PARTIAL** (*parcial*: implemented incompletely);
**DIVERGENT** (*divergente*: incompatible implementation); **PENDING**
(*pendente*: not implemented); **BLOCKED** (*bloqueado*: depends on a decision
or an unavailable resource). Equation numbers are those of Document A.

## 1. Executive summary

| Question | Answer |
|---|---|
| Does the project follow the scientific decisions? | Partly. Federated learning is used only to forecast packet arrivals: MLP and Ridge use FedAvg, and INGARCH, the per-user historical mean and persistence serve as comparators. H = 3 and H = 1 are supported, no fairness, QoS, channel or energy forecasting was added, and Stage I is intact. Decision 3.1 is not followed: the MILP uses an aggregate per-TTI packet capacity instead of OFDMA allocation with MCS selection, energy harvesting and a finite battery. |
| Does the implemented MILP correspond to Eq. (40)? | No. `fl_downlink/milp.py` reproduces the buffer block of Eq. (40), namely (40d)–(40i), the integrality of s and the binary z. The indexing is shifted but proven equivalent (sections 4.1 and 5.2). It also uses the exact Ω of Eq. (38). It replaces (40b)–(40c) by an aggregate capacity row, omits (40j)–(40m) and (40p), and has no variables x, b or ω. **Update:** the new module `fl_downlink/ofdma_milp.py` implements Eq. (40a)–(40p) literally for the offline case; `milp.py` stays as the auxiliary model. |
| Is the hybrid architecture correctly delimited? | Yes, in the documents that exist. `docs/methodology.md` §8 and `docs/next-stage-milp.md` §7 state that no selection agent exists and no benefit was measured, and they separate participation in training from use of the global model. **Update:** Document B was provided after the audit, and the text agrees with it (section 7). |
| Do the notebooks follow the defined responsibilities? | Notebooks 17 and 18 do. Notebook 19 formulates only the reduced, aggregate-capacity model. Notebooks 20 and 21 are Markdown skeletons whose scope does not match the prescribed sequence: 20 should be offline Eq. (40), 21 online Eq. (40) and 22 the evaluation. Notebook 22 does not exist. **Update:** notebook 20 is re-scoped to the offline Eq. (40), still as a structure; 21 and 22 are unchanged. |
| Can implementation proceed safely? | Yes, along the P0 and P1 items of section 11, starting with a literal implementation of Eq. (40) validated without CPLEX. Three items are blocked by decisions: the online information policy for channel and energy, the alignment of the rolling window and the numerical scenario parameters. One is blocked by a resource: the CPLEX Community Edition cannot hold offline instances of realistic length (section 8). **Update:** P0-1, P0-3 and P1-4 are done. D2 is settled, and D6 is verified in WSL2 (full edition). |

## 2. Sources, scope and method

### 2.1 Reference documents

| Document | Status | Use |
|---|---|---|
| A: `proposta_redes_moveis.pdf`, *Alocação OFDMA com coleta de energia e buffers de dados finitos* (16 pages) | provided; read in full | normative reference, Eqs. (1)–(40p) |
| B: `arquitetura_hibrida_mlp_fl.pdf` (2 pages) | **Update:** provided on 2 December 2026; read in full | section 7 |
| C: `docs/refactoring-report.md` | in the repository | Stage I history |
| D: repository | commit `79afa61` and the WSL2 working copy | code, tests, notebooks, results, provenance |
| Carvalho et al. (2017), the base article cited by A | **Update:** available at https://biblioteca.sbrt.org.br/articlefile/868.pdf; consulted | parameters recorded with their printed units in `fl_downlink/ofdma_parameters.py` (report, section 5) |

### 2.2 Method

The code was read and every equation of Eq. (40) was mapped to functions and
line numbers. The following were executed: the full test suite,
`scripts/verify_provenance.py`, `scripts/audit_flower_runs.py` and
`scripts/audit_stage2_compliance.py` (new, read-only; about 20 s). No item is
classified as compliant without an executed test, and no CPLEX run is
simulated.

### 2.3 Environments

| | Audit sandbox | Reference environment (WSL2, run by the user on 2 December 2026) |
|---|---|---|
| Python | 3.13.18 | 3.11.18 |
| NumPy, SciPy, pandas | 2.5.3, 1.18.1, 3.0.5 | 2.4.6, 1.17.1, 3.1.1 |
| PyTorch, Flower | not installed | 2.10.0+cpu, 1.40.0 |
| DOcplex, CPLEX | not installed | not yet installed (pip `cplex` 22.2.0.1 Community Edition planned); OPL 22.2.0.0 reported installed, edition not confirmed |

The WSL2 working copy differs from `79afa61` in two ways. Notebooks 17–19 and
their exports were re-executed with PyTorch. The dash in the notebook titles
was also changed, in Markdown only: the code and outputs of the historical
notebooks are unchanged, and the provenance check reports 20/20.

## 3. Compliance matrix

| Requirement | Status (audit → **update**) | Evidence | Problem found | Recommended action |
|---|---|---|---|---|
| OFDMA (subcarrier exclusivity, inactive resources) | PENDING → **COMPLIANT (offline)** | **Update:** `ofdma_milp.build_eq40_model`, rows `40b` and `40j`; links with zero gain fixed at 0; tests in section 4.2 | at audit: (40b) and (40j) absent; the aggregate row stays in the auxiliary `milp.py` | done (P0-1) |
| MCS selection | PENDING → **COMPLIANT (offline)** | **Update:** x[i,n,j,m] over M₊; rates and thresholds checked against Eq. (1); `test_mcs_choice_follows_the_energy_available` | the article's r_m and γ_m are recorded, but the unit of r is pending | D3 |
| Channel gains | PENDING → **COMPLIANT as offline input**; generator BLOCKED | **Update:** α[i,n,j] is validated; a zero gain disables the link, never divided | the channel model is not published | D3. **Update 2:** TR 36.814 macro + Rayleigh proposed (`stage2_scenario.sample_gains`), pending review |
| Power and energy cost | PENDING → **COMPLIANT** | **Update:** `Eq40Instance.required_power_w` (Eq. (2)) and `energy_j` (Eq. (3)); Document A's 2 W × 0.01 s = 0.02 J is tested | written in joules, energies were below solver tolerances; fixed with an energy unit (report §5.3) | done |
| Energy harvesting | PENDING → **COMPLIANT (offline input)** | **Update:** H_i is an exogenous input of Eq. (40). The base article's Markov chain is out of scope: Document A (§3.4) places it outside the MILP, and the project does not implement it (decision of 2 December 2026). | how the H_i sequences are generated | D3. **Update 2:** i.i.d. uniform and constant profiles, no Markov chain (`stage2_scenario.sample_harvest`); harvest scale calibrated (hypothesis H5), pending review |
| Battery | PENDING → **COMPLIANT (offline)** | **Update:** rows `40k.lower`, `40k.upper` and `40l`, bounds (40m); mutation and behaviour tests | ω may exceed the overflow (Document A §8.5), so battery trajectories are not unique | report §6; D5 |
| Buffers | COMPLIANT (sub-model) → **COMPLIANT** | **Update:** rows `40d`–`40g` in Document A's indexing; replay in `BufferSimulator` | none | keep |
| Tail drop | COMPLIANT (sub-model) → **COMPLIANT** | **Update:** rows `40h` and `40i`; mutation tests, including a voluntary drop | none | keep |
| Objective | PARTIAL → **COMPLIANT (offline)** | **Update:** (40a) with Ω = 1 + T Σ_j F_j; the two-stage lexicographic solve gives the same (D, Φ) on 70/70 instances | with the default relative MIP gap, Φ may stop above its optimum | D5: relative gap 0 with absolute gap 0.999 |
| Offline scenario | PENDING / BLOCKED → **IMPLEMENTED; exploratory CPLEX run done** | **Update:** `solve_cplex`, `scripts/check_cplex_runtime.py`, `scripts/validate_eq40.py`; notebook 20 re-scoped | no experiment yet; scenario parameters open | run in WSL2 (report §7); D3. **Update 2:** exploratory runs in notebook 20 (`results/eq40_offline/exploratory/`); candidates after the freeze. **Update 3:** CPLEX run `20261203T214646Z-cplex` stored; H9 open |
| Online H = 1 / H = 3 | PARTIAL / BLOCKED (unchanged) | `rolling_horizon.run_rolling_horizon`; `milp.MilpController` with the reduced model | **Update:** D2 resolved (window t + 1, …, t + H); D1 and the execution rule D2b open | notebook 21 after D1 and D2b |
| Hybrid architecture | COMPLIANT as delimited → **COMPLIANT, checked against Document B** | **Update:** section 7 | none | keep; no agent (decision 7) |
| Federated forecasting (decision 3.2) | COMPLIANT | notebook 17; `fl_downlink/forecasting.py`; tests | the INGARCH integer rule differs from the historical Poisson median; documented and quantified in section 6.2 | P2-1 |
| Stage I integrity | COMPLIANT | provenance 3/3 digests, 3,226/3,226 artefacts, 20/20 notebooks; Flower audit 110/110, 40/40, 40/40, 20/20 | none | keep |
| Time convention | COMPLIANT → **COMPLIANT, adapter in the code** | **Update:** `ofdma_milp.replay_with_buffer_simulator`; `test_time_convention_matches_the_buffer_simulator` (15 instances) and `test_buffer_replay_flags_a_wrong_drop` | none | done (P1-4) |

## 4. Equation-by-equation audit

### 4.1 Index mapping

Document A, for user j and TTI i (section 5.4 of A): the TTI starts with
Q_{i−1,j}; arrivals A_{i,j} are admitted with tail drop d_{i,j}; the
admitted queue is Q̃_{i,j} = Q_{i−1,j} + A_{i,j} − d_{i,j} (Eq. (10));
transmission leaves Q_{i,j} = Q̃_{i,j} − s_{i,j} (Eq. (11)).

Repository (`buffers.py` lines 3–12 and `milp.py` lines 3–24): the state
Q[u, t] observed at epoch t is the queue at the start of interval t *after*
admission of A[u, t]; the service s[u, t] is applied to it, and the next
arrival A[u, t + 1] is admitted with tail drop d[u, t + 1].

So Q^repo_t = Q̃_t, Q^A_t = Q^repo_t − s_t and d^repo_{t+1} = d^A_{t+1}.
Under this mapping the rows of `milp.build_linear_model` are Document A's
constraints. In `milp.py`, F denotes the forecast arrivals and B the buffer
capacity; in Document A, F_j is the buffer capacity.

| Row in `milp.py` | Lines | Document A |
|---|---|---|
| `service_within_queue`: s[k] ≤ q[k] | 504–508 | (40d) |
| `balance`: q[k+1] = q[k] − s[k] + F[k] − d[k] | 499–503 | (40e); both state Q̃_{i+1} = Q_i + A_{i+1} − d_{i+1} |
| bounds 0 ≤ q[k+1] ≤ B | 495 | (40f); with the balance row also (40g) |
| `drop_only_on_overflow`: d ≤ F z | 512–514 | (40h) |
| `drop_at_most_excess`: d ≤ q − s + F − B z | 515–520 | (40i), since Q_{i−1} + A − F_j + F_j(1 − z) = Q_{i−1} + A − F_j z with Q_{i−1} = q − s |

The new implementation (P0-1) should adopt Document A's symbols and indexing
to remove this notation clash.

### 4.2 Traceability matrix for Eq. (40)

**Update.** Current state, after the offline implementation in
`fl_downlink/ofdma_milp.py`. Tests are in `tests/unit/test_ofdma_milp.py` and
were executed (section 8). In addition to the tests named in each row, every
row is covered by `test_highs_matches_exhaustive_enumeration` (40 random
instances). In WSL2 it will also be covered by
`test_cplex_agrees_with_highs_and_enumeration` in
`tests/unit/test_cplex_adapter.py`, which has not run yet. "Mutation `[40x]`"
is the parametrised `test_each_constraint_detects_its_own_violation`.

| Eq. | Expected component | Implementation | Status | Executed tests |
|---|---|---|---|---|
| (40a) | Ω Σ d + Σ Q | objective of `build_eq40_model` (Ω on d, 1 on Q); `Eq40Instance.drop_weight` = Eq. (38) | COMPLIANT | `test_objective_is_eq40a`, `test_drop_weight_is_eq38`, `test_omega_gives_the_lexicographic_optimum`; two-stage check on 40 instances |
| (40b) | Σ_{j,m} x ≤ 1 | rows `40b[i,n]` | COMPLIANT | `test_row_40b_subcarrier_exclusivity`, mutation `[40b]`, `test_one_subcarrier_serves_one_user_per_tti` |
| (40c) | ℓ s ≤ τ Σ_{n,m} r_m x | rows `40c[i,j]`, in bits | COMPLIANT | `test_row_40c_radio_capacity_in_bits`, mutation `[40c]`, `test_capacity_per_assignment_is_tau_times_rate_in_bits` |
| (40d) | s ≤ Q_{i−1} + A − d | rows `40d` | COMPLIANT (redundant: implied by (40e) and Q ≥ 0) | `test_row_40d_service_bounded_by_admitted_packets`, mutation `[40d]` |
| (40e) | Q_i = Q_{i−1} + A − d − s | rows `40e` | COMPLIANT | `test_row_40e_queue_balance`, mutation `[40e]`, `test_energy_balance_eq35_and_packet_conservation_hold` |
| (40f) | 0 ≤ Q_{i−1} + A − d ≤ F | rows `40f.lower`, `40f.upper` | COMPLIANT (lower side redundant) | `test_row_40f_admission_window_both_sides`, mutations `[40f.lower]` and `[40f.upper]` |
| (40g) | d ≥ Q_{i−1} + A − F | rows `40g` (the inequality of `40f.upper`) | COMPLIANT | `test_row_40g_drop_covers_the_excess`, mutation `[40g]` |
| (40h) | d ≤ A z | rows `40h` | COMPLIANT | `test_row_40h_drop_only_with_indicator`, mutation `[40h]`, `test_empty_battery_blocks_transmission_and_overflow_is_dropped` |
| (40i) | d ≤ Q_{i−1} + A − F + F(1 − z) | rows `40i` | COMPLIANT | `test_row_40i_drop_at_most_the_excess`, mutation `[40i]` (voluntary drop) |
| (40j) | Σ_{n,m} x ≤ N s | rows `40j` | COMPLIANT | `test_row_40j_no_subcarrier_without_service`, mutation `[40j]`, `test_no_subcarrier_and_no_energy_without_packets` |
| (40k) | 0 ≤ b_{i−1} + H_i − ω_i ≤ B_max | rows `40k.lower`, `40k.upper`, in the energy unit u | COMPLIANT (lower side redundant) | `test_row_40k_storage_window_both_sides`, mutation `[40k.lower]`, `test_40k_upper_storage_limit_applies_before_transmission`, `test_doc_a_battery_example_does_not_force_consumption` |
| (40l) | b_i = b_{i−1} + H_i − ω_i − E_i(x) | rows `40l` with e = τσ²γ_m/α | COMPLIANT | `test_row_40l_battery_balance_uses_eq3_energies`, mutation `[40l]`, `test_future_energy_cannot_be_spent_earlier`, `test_microjoule_energy_cannot_be_borrowed_within_solver_tolerance` |
| (40m) | 0 ≤ ω_i ≤ H_i, 0 ≤ b_i ≤ B_max | bounds | COMPLIANT | `test_domains_40m_to_40p`, `test_40m_harvest_discard_cannot_exceed_the_harvest`, `test_40m_energy_causality_no_borrowing_from_the_future`, `test_verifier_rejects_a_microjoule_energy_overdraft` |
| (40n) | 0 ≤ Q ≤ F; Q, s, d ∈ ℤ≥0 | bounds and integrality | COMPLIANT | `test_domains_40m_to_40p`, `test_40n_40o_integrality_is_checked` (s, d, Q), `test_40n_queue_above_buffer_capacity_is_a_bound_violation` |
| (40o) | x and z binary | integrality; x fixed at 0 on disabled links | COMPLIANT | `test_domains_40m_to_40p`, `test_40n_40o_integrality_is_checked` (x, z), `test_allocation_on_a_disabled_link_is_rejected` |
| (40p) | b, ω ∈ ℝ≥0 | continuous columns | COMPLIANT | `test_domains_40m_to_40p` |

As audited (auxiliary model `fl_downlink/milp.py`, kept for the record):

| Eq. | Expected component | Code | Status | Tests |
|---|---|---|---|---|
| (40a) | Ω Σ d + Σ Q, i.e. lexicographic (D, Φ) | `milp.Objective` 199–225; `milp.sufficient_drop_weight` 228–239 returns 1 + H Σ B; objective vectors 497 | PARTIAL | `test_sufficient_drop_weight_reproduces_the_lexicographic_optimum`, `test_equal_weights_trade_a_drop_for_less_queue`, `test_hand_example_has_three_lexicographic_optima`; audit: Ω identical in 200/200 instances, same optimal set for S and Φ in 700/700 (section 4.4) |
| (40b) | Σ_{j,m} x_{i,n,j,m} ≤ 1 | none | PENDING | none |
| (40c) | ℓ s_{i,j} ≤ C_{i,j}(x) = τ Σ_{n,m} r_m x | aggregate Σ_u s ≤ C[k] (488, 498, 521) and s ≤ c[u] (`service_upper_bound`, 131–132) | DIVERGENT | the aggregate row is tested, but it is not this constraint |
| (40d) | s ≤ Q_{i−1} + A − d | `service_within_queue` 504–508 | COMPLIANT (sub-model) | `test_tail_drop_linearisation_is_exact_on_every_integer_point`, `test_rollout_checks_service_against_planned_queues` |
| (40e) | Q_i = Q_{i−1} + A − d − s | `balance` 499–503 | COMPLIANT (sub-model) | `test_rollout_matches_the_simulator_on_random_integer_instances`, `test_rollout_conserves_packets_and_respects_limits` |
| (40f) | 0 ≤ Q_{i−1} + A − d ≤ F | bounds of q[k+1] (495; lower bound 0) | COMPLIANT (sub-model) | exhaustive linearisation test |
| (40g) | d ≥ Q_{i−1} + A − F | implied by (40f) and the balance row | COMPLIANT (sub-model) | exhaustive linearisation test |
| (40h) | d ≤ A z | `drop_only_on_overflow` 512–514 | COMPLIANT (sub-model) | exhaustive linearisation test; `test_relaxed_formulation_admits_a_voluntary_drop` |
| (40i) | d ≤ Q_{i−1} + A − F + F(1 − z) | `drop_at_most_excess` 515–520 | COMPLIANT (sub-model) | as (40h) |
| (40j) | Σ_{n,m} x ≤ N s | none | PENDING | none |
| (40k) | 0 ≤ b_{i−1} + H_i − ω_i ≤ B_max | none | PENDING | none |
| (40l) | b_i = b_{i−1} + H_i − ω_i − E_i(x) | none | PENDING | none |
| (40m) | 0 ≤ ω_i ≤ H_i, 0 ≤ b_i ≤ B_max | none | PENDING | none |
| (40n) | 0 ≤ Q ≤ F; Q, s, d ∈ ℤ≥0 | s integer (494); q and d continuous, integral whenever the forecasts are integers | PARTIAL | holds at every enumerated point with integer data; violated by design with `forecast="mean"` |
| (40o) | x and z binary | z binary (510–511); x absent | PARTIAL | none for x |
| (40p) | b, ω ∈ ℝ≥0 | none | PENDING | none |

The grouped rows of the brief follow directly. (40g)–(40i), exact drop:
COMPLIANT in the sub-model. (40k)–(40m), energy and battery: PENDING.
(40n)–(40p), variable domains: PARTIAL for the buffer variables, PENDING for
x, b and ω.

### 4.3 Supporting equations of Document A

| Eqs. | Content | Status (**update**) | Evidence |
|---|---|---|---|
| (1)–(5) | MCS ordering, required power, energy per configuration, allocation variable, allocated power | **COMPLIANT** | Eq. (1) validated by `Eq40Instance`; (2)–(3) `required_power_w`, `energy_j`; (4) x; (5) power of each allocation in `trajectory` |
| (6)–(7) | Markov harvesting profile of the base article | **OUT OF SCOPE** (decision of 2 December 2026) | Document A (§3.4): the chain is not a variable of the MILP, and a harvest sequence, however generated, is a parameter of the offline instance. Not implemented: H_i is exogenous. A sampler written earlier was removed. |
| (8a)–(8f) | base-article ILP | PENDING (useful as a calibration test, not a deliverable) | none |
| (10)–(12) | admission, conservation, cumulative balance | COMPLIANT | at audit: `buffers.conservation_residual`; **update:** packet-balance residual of `verify_solution` |
| (13)–(14) | Φ on queues after transmission; mean backlog | **COMPLIANT in Eq. (40)**; PARTIAL in the simulator metrics | Q is the queue after transmission in (40a); `buffers.summarise` still uses queues after admission |
| (15)–(17) | Little's law and the counting identity Σ Q̃ = Φ + \|P\| | COMPLIANT | `buffers.queue_time_identity_residual`; delay offset as noted at audit |
| (20)–(21) | C_{i,j}(x), E_i(x) | **COMPLIANT** | rows `40c` and `40l`; `verify_solution` recomputes both from the arrays |
| (22)–(25) | exclusivity, capacity, service bound, deactivation | **COMPLIANT** | rows `40b`, `40c`, `40d`, `40j` |
| (26)–(29) | buffer dynamics and exact tail drop | **COMPLIANT** | rows `40e`–`40i`; Eq. (28) checked as `replay.tail_drop` |
| (30)–(35) | energy accounting | **COMPLIANT** | rows `40k`–`40l`; Eq. (35) residual in `verify_solution` |
| (36)–(39) | lexicographic objective and Ω | **COMPLIANT** | Ω and the two-stage solve agree on 70/70 instances; a CPLEX run is pending |

### 4.4 Formal equivalence of the objective

For the current planning window (decisions s_t, …, s_{t+H−1}), the backlog
term of `milp.py` sums the queues after admission:

S = Σ_{k=1}^{H} Σ_j Q̃_{t+k,j} = Σ_{k=0}^{H−1} Σ_j Q_{t+k,j} + Σ_{k=1}^{H} Σ_j A_{t+k,j} − D.

For a fixed D, S and Φ over TTIs t, …, t + H − 1 differ by a constant, so the
lexicographic orders (D, S) and (D, Φ) coincide. The audit script confirms
identical optimal sets in 700 of 700 random instances (500 with H = 1, 200
with H = 3). Both S and Φ lie in [0, H Σ_j F_j], so Ω = 1 + H Σ_j F_j
(Eq. (38) with T = H) is a sufficient weight for either. The function
`sufficient_drop_weight` returns this value in 200 of 200 instances. What
differs from (40a) is the drop window (section 5.3).

## 5. Time convention

### 5.1 States

| Quantity | Document A (section 5.4) | Repository | Mapping |
|---|---|---|---|
| Queue before arrivals | Q_{i−1} | Q_{t−1} − s_{t−1}, not stored as a state | Q^A_{i−1} = Q^repo_{i−1} − s_{i−1} |
| Queue after admission | Q̃_i, Eq. (10) | Q_t, the state at epoch t, which contains A_t | Q^repo_i = Q̃_i |
| Queue after transmission | Q_i, Eq. (11) | Q_t − s_t | Q^A_i = Q^repo_i − s_i |
| State used for the decision | arrivals precede transmission, so the admitted queue | Q_t | same |
| When the arrivals of the current TTI are known | at the start of TTI i, before transmission | A_t is in Q_t at epoch t | same |
| Drop of TTI i | d_i = max(0, Q_{i−1} + A_i − F) | d[t+1] = max(0, Q_t − s_t + A_{t+1} − B), at the end of interval t | d^repo_{t+1} = d^A_{t+1} |
| Forecasts | not used offline | issued at t for A_{t+1}, …, A_{t+H} | window: decision D2 |

Both conventions follow the same physical order: arrivals, then admission
with tail drop, then transmission, then the end-of-TTI state. They sample the
state at different instants.

### 5.2 Reference case of the brief

The case is Q_{i−1} = 9, F = 10, A_i = 3 and s_i = 2.

* **Document A:** d = 2, Q̃ = 10, Q = 8.
* **Simulator, aligned mapping:** an admission step with zero service, then
  the service step, gives dropped 2, queue after admission 10 and queue after
  transmission 8. These are identical to Document A.
* **Simulator, naive mapping:** `step(service=[2], arrivals_next=[3])` from a
  state of 9 gives dropped 0 and queue 10. One simulator step pairs the
  service of TTI i − 1 with the arrivals of TTI i, so this is an indexing
  artefact, not a physical difference.
* **Randomised check:** 10,000 trajectories of 10 TTIs and 3 users (100,000
  TTIs), with buffers of 1–15 packets, arrivals of 0–8 and random feasible
  services. d_i, Q̃_i and Q_i show 0 mismatches.

No historical series was shifted. The one-step forecast issued at t targets
A_{t+1}, the arrival of the next TTI, under both conventions. Action P1-4: add
the adapter and these checks to the test suite, and do not change the
simulator.

### 5.3 Planning window of the rolling model (decision D2)

The offline problem has no choice: Eq. (40) runs over TTIs 1, …, T from Q_0
and b_0, with drops d_1, …, d_T and Φ = Σ_{i=1}^{T} Σ_j Q_{i,j}. For the
online model, the TTIs and forecasts that enter each window must be decided:

| Option | Decisions | Drops counted | Forecasts used |
|---|---|---|---|
| (a) current `milp.py` | s_t, …, s_{t+H−1} | d_{t+1}, …, d_{t+H} | Â_{t+1}, …, Â_{t+H} (h = 1, …, H) |
| (b) literal Eq. (40) over TTIs t, …, t + H − 1 | s_t, …, s_{t+H−1} | d_{t+1}, …, d_{t+H−1}; d_t is already sunk | h = 1, …, H − 1; with H = 1, none |
| (c) literal Eq. (40) over TTIs t, …, t + H | s_t, …, s_{t+H} | d_{t+1}, …, d_{t+H} | h = 1, …, H |

The choice matters. On random small instances (3 users, enumeration), the
optimal first decisions of (a) and (b) differ in 238 of 500 instances with
H = 1. With H = 3 they differ in 44 of 200 instances and have no decision in
common in 35 of 200.

**Update: resolved.** The supervisor's decision of 2 December 2026 is a
fourth option, (d). At the end of TTI t the controller solves Eq. (40) over
TTIs t + 1, …, t + H from the post-transmission state (Q_t, b_t), with the
forecasts Â_{t+h|t}, h = 1, …, H. It executes only the decision of TTI t + 1
and solves again at the end of TTI t + 1; with H = 1 it plans t + 1 only.
Each window is an offline instance with Q₀ = Q_t, b₀ = b_t and A = the
forecasts, so `ofdma_milp` can be reused unchanged. This has two
consequences:

* the planner must read Q_t = `queue_before − served` of the simulator's
  epoch t, because the simulator's state after the step already contains
  A_{t+1}, the realised arrivals the plan must not see;
* the first decision is made before A_{t+1} is observed, so a rule is needed
  for when the realised arrivals differ from the forecast (D2b, section 10).

### 5.4 Information available online (decision D1)

At TTI t the controller knows the queues, b_{t−1}, the arrivals A_t (they
precede transmission) and the forecasts issued at t. Document A's offline
benchmark assumes that α, H and A are known over the whole horizon (section
3.5 of A). That assumption cannot be transferred to the online controller.
Three questions are undecided:

* whether α_{t,n,j} and H_t of the current TTI are known;
* how future α and H enter the window;
* how the counterfactual causality test is extended to them.

No online model with channel or energy exists, so no such hypothesis is
embedded in the code today.

**Update:** the offline model uses perfect knowledge of A, α and H
(decision 4). No code supplies future α or H to an online plan, and D1
remains open.

## 6. Notebooks 17–22

### 6.1 State of each notebook

| Prescribed notebook | Repository | Content verified | Execution | Status |
|---|---|---|---|---|
| 17: three-step recursive forecasts | `17_multi_step_forecasting.ipynb` | H = 3 recursion; checkpoints selected by cutoff; eight temporal and leakage checks; MAE and RMSE by horizon; INGARCH, historical mean and persistence; continuous and integer columns kept apart | WSL2 with PyTorch: 740,520 h = 1 comparisons with 0 mismatches; largest difference from the sandbox run 1.9 × 10⁻⁶ in continuous forecasts; integer forecasts identical | COMPLIANT |
| 18: buffer simulation | `18_buffer_simulation.ipynb` | conservation, limits, tail drop, FIFO, four reference rules, timing, separation of forecasts and realised arrivals | WSL2: 1,920 runs in 88 s; all recorded checks passed | COMPLIANT as a buffer plant; PARTIAL as the evaluation environment for Eq. (40), which needs OFDMA, MCS, energy and battery |
| 19: formulation | `19_milp_mathematical_formulation.ipynb` | reduced model: sets, parameters, variables, conservation, exact tail drop, lexicographic objective, enumeration, HiGHS cross-check. No OFDMA, MCS, channel, power, energy or battery; §11 describes a resource-block extension in text only. Section numbering skips 13 | WSL2: all assertions passed | DIVERGENT as the main formulation; valid as an auxiliary sub-model once labelled as such. **Update:** the full formulation now lives in `fl_downlink/ofdma_milp.py` and its tests. Relabelling notebook 19 (P0-2) is left to the WSL2 working copy, because the sandbox copy predates its re-execution |
| 20: offline Eq. (40) with CPLEX | `20_milp_buffer_management.ipynb` | **Update:** Markdown structure re-scoped to the offline Eq. (40) with CPLEX; acceptance criteria B1–B7 declared before any run. **Update 3:** executable; Part A consistency tests, Part B exploratory runs on the training partition, Part C locked until the protocol is frozen | **Update 3:** WSL2, CPLEX 22.2.0.0, full level: 96 solves (58 optimal, 38 stopped at the limit); all 14 acceptance criteria pass | PARTIAL: exploratory runs done; publication candidates wait for the supervisor's review (H1–H9) |
| 21: online rolling Eq. (40) | `21_predictive_buffer_evaluation.ipynb` is an evaluation skeleton | Markdown only | none | PENDING; renumber |
| 22: comparative evaluation | absent | none | none | PENDING |

### 6.2 INGARCH integer forecasts

The code distinguishes the two integer rules:

* the Poisson median is used only for the h = 1 consistency check
  (`forecasting.ingarch_forecasts`, lines 262–270; `forecasting.h1_consistency`
  from line 585);
* every exported integer forecast is max(0, rint(mean)) (`forecasting.to_counts`,
  285–286).

`docs/methodology.md` (lines 142–145) documents this. Measured on the exports
of notebook 17, the rules disagree on 16.8–17.2 % of INGARCH integer forecasts
at h = 1, and rint is 0.17 packets higher on average. The integer MAE with
rint is 0.0095–0.0123 higher than it would be with the Poisson median of the
same mean. At h = 2–3 the gap is 0.011–0.020, but that comparison is only
indicative: the predictive distribution is then a Poisson mixture.

INGARCH remains the most accurate integer forecaster at every horizon in
notebook 17, so the ranking does not change. Comparisons with Stage I INGARCH
figures must still name the rule (P2-1). The historical protocol was not
altered.

## 7. Hybrid architecture

At audit: the repository describes the supervisor's proposal of local and
federated MLPs in `docs/methodology.md` §8 and `docs/next-stage-milp.md` §7.
Both documents separate decision A (participation in training) from
decision B (use of the global model for prediction), and state that no
selection agent was implemented and no benefit measured. The experiments use
predefined participation; the participation audit accepts an intended
subset. No code claims or implements the agent.

**Update: Document B.** `arquitetura_hibrida_mlp_fl.pdf` (2 pages) was
provided after the audit.

* **Proposal.** Each base station uses the learning strategy that suits it.
  It keeps a good local MLP, or joins federated learning when its history is
  short or poorly varied.
* **The agent.** It observes indicators, never raw data: the amount and
  variety of examples, the recent forecast error, the similarity of traffic
  profiles, and the communication and training cost. From these it chooses
  which stations join a FedAvg round.
* **Choice of predictor.** The local and federated models are compared on
  recent observations held out from training, and each station forecasts
  with the one it chooses.
* **Two decisions.** Participating in training and using the global model
  are distinct. In the document's example, BS1 and BS2 collaborate; BS1 keeps
  its local MLP, BS2 uses the federated one and BS3 stays local.
* **What is simulated.** The document states that the architecture need not
  be simulated: it belongs to the proposed-solution section of the article,
  and the results may keep the federated case.
* **Other points.** The agent may start with simple rules. The MLP learns
  without the generator's equation, and INGARCH stays as the benchmark. The
  buffer is named as the next step, with loss reduction still to be tested.

**Conformity.** The repository text matches Document B: the two decisions are
separate, no agent is implemented, and no benefit is claimed. The experiments
use predefined federated participation, the slice the supervisor authorised
(decision 7).

Document B lists occupancy, deadlines and resources among the considerations
of a future buffer manager. Following decision 7, no deadline, QoS, fairness
or priority constraint was added, and Eq. (40) has none.

## 8. Reproducibility, environment and solver

* **Stage I.** `verify_provenance.py` reports 3/3 protocol digests, 3,226/3,226
  artefacts and 20/20 historical notebooks, in the sandbox and in WSL2.
  `audit_flower_runs.py` (sandbox, this audit) reports Experiment 13 110/110,
  14b 40/40, 15b 40/40 and 16 20/20 valid. No training was started and no
  historical file changed.
* **Tests.** 189 tests are collected and none needs CPLEX. In the sandbox, 181
  passed and 8 were skipped because they need PyTorch. In WSL2 all 189
  passed, twice, with one deprecation warning from test code. There are no
  CPLEX tests yet; when they exist they need their own marker, so that the
  Stage I suite keeps running without CPLEX.
  **Update:** 185 tests were added for Eq. (40) in `test_ofdma_milp.py`,
  `test_cplex_adapter.py` and `test_ofdma_parameters.py`. In the sandbox the
  suite gives 354 passed and 20 skipped: 8 tests need PyTorch and 12 need
  CPLEX. The CPLEX tests carry the `requires_cplex` marker. In WSL2 every
  test passed, the CPLEX tests included (report §7.1).
* **CPLEX.** Neither environment had CPLEX at the time of the audit. The
  Community Edition allows at most 1,000 variables and 1,000 constraints
  (IBM, n.d.). A direct implementation of Eq. (40) has T(N·J·M₊ + 4J + 2)
  variables (x; s, Q, d, z; b, ω) and at most T(N + 9J + 3) rows, counting
  every two-sided constraint as two rows:

| T | N | J | M₊ | Variables | Rows (at most) | Fits the Community Edition |
|---|---|---|---|---|---|---|
| 3 | 8 | 3 | 4 | 330 | 114 | yes |
| 3 | 16 | 3 | 4 | 618 | 138 | yes |
| 3 | 16 | 3 | 8 | 1,194 | 138 | no |
| 10 | 8 | 3 | 4 | 1,100 | 380 | no |
| 50 | 8 | 3 | 4 | 5,500 | 1,900 | no |
| 100 | 16 | 3 | 8 | 39,800 | 4,600 | no |

  Online windows with H ≤ 3 fit for small N·M₊. Offline horizons of tens of
  TTIs do not, which BLOCKS the offline benchmark at realistic lengths
  without the full edition (D6).
  **Update:** academic COS 22.2.0 is installed in WSL2 (D6). Installation
  alone proves nothing, so Python's use of the full runtime must still be
  verified with `scripts/check_cplex_runtime.py`. At the base article's
  dimensions (N = 15, J = 10, M₊ = 15), Eq. (40) has 6,876 variables for
  T = 3 and 27,504 for T = 12. **Update, verified:** the check reported
  `full_edition`. The `libcplex2220.so` of the Python package is
  byte-identical to the academic installation's, and CPLEX solved the scale
  fixture with T = 12 to optimality in 11.5 s (report §7.1).
* **Solver settings.** Threads, deterministic mode, time limit, MIP-gap
  tolerance and the fallback are not defined in code yet. They are planned as
  criteria A5–A6 of notebook 20 (P1-1, D5).
  **Update:** `ofdma_milp.solve_cplex` exposes these settings and records both
  the requested and the effective values. Choosing the values is D5.

## 9. Critical divergences

| Category | Finding |
|---|---|
| Mathematical errors | None found in the implemented code: exhaustive enumeration, the HiGHS cross-check and the proofs of `docs/milp-formulation.md` all agree. |
| Implementation errors | None found. The aggregate-capacity model is a scope divergence, not a bug. |
| Indexing | The state is sampled after admission; this is proven equivalent (section 5). The naive mapping of the reference case gives a different number. The rolling drop window is shifted (D2). F and B mean different things in the code and in Document A. |
| Methodological inconsistencies | The main MILP uses an aggregate capacity, which violates decision 3.1. Notebook 19 and the docs present it as *the* formulation. `docs/milp-formulation.md` §11 still lists as open four decisions that the brief or Eq. (40) has settled: the fairness criterion, the capacity model, the horizon and the terminal condition. `forecast="mean"` breaks the integrality of (40n). The simulator metrics use queues after admission, while Φ uses queues after transmission. |
| Missing tests | OFDMA, MCS, power, energy and battery; the reference timing case; CPLEX status, bound and MIP gap. |
| Not implemented | Eq. (40) as a whole; the channel and harvesting generators; an energy-aware plant; the offline, online and evaluation notebooks. |

## 10. Pending decisions

Only decisions that still need a methodological definition are listed.

| Id | Decision | Options and evidence |
|---|---|---|
| D1 | Online information on channel gains and harvested energy, for the current and future TTIs | (i) current TTI known, future by persistence; (ii) current TTI known, future by the expected value of the generator; (iii) future known, reported only as an oracle, never as online. None is implemented. **Update:** offline uses perfect knowledge (decision 4). Online is still open, and no code supplies future α or H. **Update 4:** `eq40_online` offers `oracle` (true α and H of the window, the same for every policy; used for the value-of-information diagnosis) and `causal` (large-scale gain on every resource block, mean harvest); with energy certified sufficient, the MCS choice does not depend on α. Proposed, pending review. |
| D2 | Planning window of the rolling model | **Resolved** (2 December 2026): option (d) of section 5.3, planning at the end of TTI t for TTIs t + 1, …, t + H and executing the first decision only |
| D2b | Executing a plan made with forecasts when the realised A_{t+1} differs from Â_{t+1\|t} (**update**, new) | The planned s_{t+1} can exceed the admitted queue, and `BufferSimulator` rejects such a service. Options include serving min(s, Q̃) with the planned subcarriers, or re-solving TTI t + 1 with the realised arrivals. Only notebook 21 is affected. **Update 4:** implemented in `eq40_online.execute_tti` as rule `truncate` (s = min(s_plan, admitted), planned subcarriers; users left without packets release theirs) and rule `fill` (the planned subcarriers carry every admitted packet that fits), with an energy correction for causal information. Proposed: `truncate` as the main rule, `fill` as sensitivity (notebook 20b, stage 5). |
| D3 | Numerical scenario | N; M₊ with r_m and γ_m; τ; σ²; ℓ; the channel model for α; the harvesting chain (S, P, H_max); B_max; b_0; F_j; J. Document A defines the symbols but not the values, and the base article was not available. **Update:** the base article was consulted. Its values and the missing parameters are in `fl_downlink/ofdma_parameters.py` and in report section 5; the unit of r and the linear reading of γ need confirmation. **Update (decision of 2 December 2026):** the Markov chain (S, P, initial distribution) is removed from the list. It is not part of Eq. (40) (Document A, §3.4), and H_i is exogenous. Still open, to be discussed with the supervisor: τ; the units of the MCS table; the generation of α and of the H_i sequences; ℓ and F_j; b₀ and Q₀; the source of A. |
| D4 | Integer rule for forecast arrivals, since Eq. (40) needs A ∈ ℤ≥0 | rint of the mean (current), the Poisson median at h = 1, or an upper quantile |
| D5 | Solver budget and tie-breaking | time limit per epoch, MIP-gap tolerance, fallback at the limit, deterministic choice among optimal plans. **Update:** for exact lexicographic optima use a relative gap of 0 with an absolute gap of 0.999, or the two-stage solve. Energy and ω are not priced by (40a), so any tie-break on them would be a new criterion (report §6). **Update 4:** online solves use a deterministic CPLEX limit (14,000 ticks, one thread, deterministic mode, absolute gap 0.999), the same for every policy; a solve without an incumbent executes no transmission and is counted. Choices among equally good plans (for example which user gets the last resource block when no arrival is expected) stay with the solver and are documented as such. **Update 4 (rule of 7 December 2026, chosen by the user after the first CPLEX stage 0):** a solve stopped by the limit is accepted when its bound proves the incumbent's planned drops minimal (bound > Ω × D − 1); such solves are counted apart and must stay at most 2% of each policy's solves (`solver_protocol.interrupted_solves`). |
| D6 | CPLEX licence (a resource) | **Resolved and verified:** academic COS 22.2.0 in WSL2; `scripts/check_cplex_runtime.py` reports the full edition (report §7.1). |

The brief and Eq. (40) settle four items of the old open list. The fairness
criterion is not used. The capacity model is Eq. (40) with OFDMA. The horizon is H = 3,
with H = 1 also evaluated. The terminal condition follows (40a): Q_T is part
of Φ and gets no extra penalty.

## 11. Correction plan

### P0: scientific correctness

* **P0-1. Implement Eq. (40) literally** in a new module, for example
  `fl_downlink/ofdma_milp.py`. **Update: done** for the offline case (report).
  - Use Document A's sets, parameters (Table 2), variables (Table 3) and
    constraints (40a)–(40p), with its indexing and symbols, in a
    solver-independent matrix form.
  - Validate it without CPLEX: brute-force enumeration of tiny instances (for
    example T = 2, N = 2, J = 2, M₊ = 2) against an independent rollout of
    Eqs. (10), (26), (28) and (30)–(34), and a cross-check of optima with
    HiGHS through SciPy.
  - Add one unit test per item of section 21 of the brief.
  - Keep `fl_downlink/milp.py` unchanged as the validated buffer sub-model.
* **P0-2. Re-label the reduced model** as an auxiliary buffer sub-model with
  aggregate capacity, not Eq. (40). This applies to notebook 19,
  `docs/milp-formulation.md`, `docs/next-stage-milp.md` and
  `docs/stage2-formulation-report.md`. Add the mapping of section 4.1 and
  remove the decisions closed by the brief from the open list.
  **Update: partly done.** The README, the package docstring,
  `docs/milp-formulation.md` and `docs/stage2-formulation-report.md` now carry
  the label. Notebook 19 is pending, to be done in the WSL2 working copy.
* **P0-3. Pre-compute the coefficients** of Eqs. (2)–(3) and (20)–(21) with
  units (W, J, s, bits). Convert γ_m from dB to linear scale, and disable
  configurations with a non-positive or missing gain instead of dividing by
  zero. Add unit tests. **Update: done.** The article's γ values are linear
  (report §5.1); `db_to_linear` is provided for dB sources; zero gains are
  disabled and invalid ones rejected.

### P1: execution and valid evaluation

* **P1-1. Re-scope the notebooks.**
  - 20: offline Eq. (40) with CPLEX, one base station and three users, with
    A, α and H known.
  - 21: online rolling Eq. (40) with H = 1 and H = 3.
  - 22: comparative evaluation; the current notebook 21 skeleton moves here.
  - Record the solver status, objective, best bound, MIP gap, solve time,
    model size, CPLEX version and settings. Never report a solution as
    optimal unless the solver status says so.
  - **Update:** notebook 20 is re-scoped and the records exist in
    `SolveRecord`; notebooks 21–22 are pending.
* **P1-2. Energy-aware plant.** Add a new simulator class and leave
  `BufferSimulator` untouched. It applies an allocation x after checking
  exclusivity, MCS feasibility, capacity, available packets, energy causality
  and battery limits, and updates Q and b by Eqs. (26) and (30)–(34).
  Infeasible decisions are rejected, never corrected.
* **P1-3. Scenario generators** for channel gains and for the Markov
  harvesting profile of Eqs. (6)–(7), seeded and recorded. Blocked by D3.
  **Update:** no Markov generator (decision of 2 December 2026; Document A §3.4):
  H_i is exogenous, and the sampler written earlier was removed. The
  generation of α and of the H_i sequences waits for D3.
* **P1-4. Timing adapter** and the checks of section 5.2 in the test suite.
  **Update: done** (`replay_with_buffer_simulator` and its tests).
* **P1-5. Install DOcplex and CPLEX in WSL2,** record their versions and
  decide D6. Mark the CPLEX tests so that they are skipped when CPLEX is
  absent. **Update: done.** D6 is decided and verified in WSL2, and the
  versions are recorded (report §7.1).
* **P1-6. Settle D1 and D2** before notebook 21 runs. **Update:** D2 settled;
  D1 and D2b open. Extend the
  counterfactual causality test to channel and energy once D1 is fixed.

### P2: reproducibility and documentation

* **P2-1.** State the INGARCH integer rule and its measured effect (section
  6.2) in notebook 17 and in the article. The historical protocol is not
  changed.
* **P2-2.** Commit the WSL2 re-execution of notebooks 17–19 separately from
  the change of title dashes. The largest change is 1.9 × 10⁻⁶ in continuous
  forecasts, and integer forecasts are identical. Set the git author
  identity in the clone: the repository-level configuration carries the
  name of the refactoring assistant.
* **P2-3.** Define the evaluation metrics on Document A's states: backlog Φ
  on queues after transmission, and delay either as the sojourn
  (c_p − a_p + 1)τ or with the offset of the current delay stated.
* **P2-4.** Cite Carvalho et al. (2017) and Document A in the docs. Add
  Document B when it is available. **Update: done** (report and section 7).
* **P2-5.** Add `requirements/stage2-extras.txt` with the DOcplex and CPLEX
  versions. **Update: done**; the exact versions are recorded by the runtime
  check.
* **P2-6.** **Update: done** (`merge` with `suffixes`). Replace `DataFrame.join(..., rsuffix=...)` in
  `tests/integration/test_buffer_simulation_exports.py` (line 68), which is
  deprecated in pandas 3.1.

### P3: optional

* **P3-1.** Number the sections of notebook 19 without the gap at 13.

## 12. Validation evidence

| Check | Where | Result |
|---|---|---|
| `pytest` | sandbox | 181 passed, 8 skipped (PyTorch), 17.54 s |
| `pytest` | WSL2, run by the user | 189 passed, 1 warning (twice: 21.87 s and 28.07 s) |
| `scripts/check_environment.py` | WSL2 | Environment OK, all reference versions |
| `scripts/verify_provenance.py` | sandbox and WSL2 | 3/3 digests; 3,226/3,226 artefacts; 20/20 notebooks |
| `scripts/audit_flower_runs.py` | sandbox | 110/110, 40/40, 40/40, 20/20 valid |
| Notebook 17 re-run | WSL2 | PyTorch backend; 0 mismatches at h = 1; continuous forecasts within 1.9 × 10⁻⁶; integer forecasts identical; metrics within 2.6 × 10⁻⁸ |
| Notebook 18 re-run | WSL2 | 1,920 runs; all recorded checks passed; one column within 9.5 × 10⁻⁷ (`forecast_h1`) |
| Notebook 19 re-run | WSL2 | all assertions passed; in the exported tables, only the solve times changed |
| `scripts/audit_stage2_compliance.py` | sandbox | reference case; 100,000 TTIs with 0 mismatches; Ω in 200/200; S and Φ in 700/700; window effect; Eq. (40) sizes; INGARCH rule |

**Not executed:** any CPLEX solve; any component of Eq. (40) beyond the
buffer block, since none exists; Flower training, which is not needed.

**Files produced:** this report and `scripts/audit_stage2_compliance.py`.

**Limitations:**

* Document B and the base article were not available.
* CPLEX was not available.
* The sandbox has no PyTorch, so the PyTorch-dependent results come from the
  user's WSL2 run.
* The random checks cover small instances.

To reproduce, from the project root:

```bash
python scripts/verify_provenance.py
python scripts/audit_flower_runs.py
python scripts/audit_stage2_compliance.py --json /tmp/audit_stage2.json
python -m pytest
```

## 13. Approval criteria (section 26 of the brief)

| Criterion | Status |
|---|---|
| The main formulation reproduces Eqs. (40a)–(40p) | not met |
| OFDMA, MCS, energy, battery and buffers integrated | not met (buffers only) |
| Packet and energy conservation validated | not met (packets only) |
| Exact tail drop | met in the sub-model; to be re-verified in Eq. (40) |
| Lexicographic priority preserved | met in the sub-model (Ω identical) |
| Offline scenario implemented and tested | not met |
| Online scenario uses causally available information | not met (arrivals: yes; channel and energy: D1) |
| H = 1 and H = 3 correctly implemented | not met (reduced model; D2) |
| Offline benchmark kept separate | not met (no offline benchmark yet) |
| Historical results intact | met |
| Hybrid architecture described without undue claims | met in the existing docs; Document B not checked |
| Fairness and QoS outside the optimisation | met |
| Comparisons under equivalent conditions | not yet applicable (no evaluation) |
| Verifiable evidence for every necessary test | not met |

**Conclusion: NON-COMPLIANT** for the Stage II optimisation scope. The safe
next step is P0-1: a literal, CPLEX-independent implementation of Eq. (40)
with exhaustive tests. P0-2 and P0-3 follow, while the supervisor decides
D1–D3 and D6.

## References

* Document A: *Alocação OFDMA com coleta de energia e buffers de dados
  finitos* (supervisor's formulation, 16 pages).
* J. A. de Carvalho, J. V. Saraiva, F. R. M. Lima, T. F. Maciel and F. R. P.
  Cavalcanti (2017). Resource allocation for OFDMA systems and energy
  harvesting communications in multi-user offline scenarios. *XXXV Simpósio
  Brasileiro de Telecomunicações e Processamento de Sinais (SBrT)*,
  pp. 323–327. Cited from Document A; not consulted.
* J. D. C. Little (1961). A proof for the queuing formula L = λW. *Operations
  Research*, 9(3), 383–387. https://doi.org/10.1287/opre.9.3.383
* IBM (n.d.). IBM ILOG CPLEX Optimization Studio, Community Edition: models
  with up to 1,000 variables and 1,000 constraints.
  https://www.ibm.com/be-en/marketplace/ibm-ilog-cplex (consulted 2 December
  2026).
* IBM Decision Optimization. CPLEX Python API reference (installation of the
  Community Edition runtimes; `docplex config --upgrade`).
  https://ibmdecisionoptimization.github.io/cplex-python-doc (consulted 2
  December 2026).

# Sandbox HiGHS pilot of Phase A (notebook 20b)

Development pilot, run on 7 December 2026 in the development sandbox (two
cores) with HiGHS through SciPy 1.18.1. It is **not a registered run**:
registered runs use CPLEX 22.2.0.0 in WSL2. Read it with notebook 20b by setting
`REUSE_FOLDER = "results/eq40_online/exploratory/sandbox-highs-pilot"` in its
first code cell.

* **Data:** Stage I seed 42, one window per station, starting at TTI 209
  (training partition), 100 executed TTIs (stage 0: the first 20).
* **Settings:** energy at the article-literal level × 1000 (initial battery
  half full), ℓ ∈ {776, 1109} bits, D ∈ {2, 4} TTIs, policies A0-H3, A0-H1,
  B-H3, B-H1 and LQF, execution rule `truncate`, oracle channel and energy
  information (stage 5 varies the last two).
* **Solver:** HiGHS, relative gap 0, no time limit for the online windows
  (every solve proven optimal); 120 s per solve for the offline reference of
  stage 3, whose BS3 solves stopped at that limit with poor incumbents
  (`offline.csv`, column `status`).
* **Configuration:** `config_used_by_pilot.json` is the exact file used
  (version 1.0.0, digest `bccd395f0f19…`, as recorded in every
  `manifest.json`). The current `config/stage2/eq40_online_v1.json`
  (version 1.0.2) differs from it in four ways, none of which changes the
  pilot's HiGHS runs, whose solves were all proven optimal:
  - the CPLEX absolute gap (0.0 then, 0.999 now) and its note;
  - the solver limits of stage 3 (`det_time_limit_ticks`,
    `highs_time_limit_s`; the pilot's stage 3 passed 120 s to HiGHS
    directly);
  - the rule for interrupted solves (`solver_protocol.interrupted_solves`);
  - the version and the change notes.
* **Stage 3:** written by a separate job, because the two pilot jobs ran on
  the sandbox's two cores in parallel; `solver_time_limit_s` records its limit.
* **Integrity:** `verification.csv` re-checks every stored run against
  Eq. (40) on realised data rebuilt from its case (notebook 20b).

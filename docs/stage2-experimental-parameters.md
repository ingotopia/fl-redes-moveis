# Stage II – Experimental parameters of the offline Eq. (40) study

This document sets out the experimental protocol of notebook 20. It covers:

- the parameters of the supervisor's full Eq. (40a)–(40p) (Document A), their sources and units;
- the tests that check them;
- the exploratory runs made with them.

It answers the request of 2 December 2026 ("parametrização e execução dos experimentos do notebook 20"). Section 13 was updated on 3 December 2026 with the CPLEX run in WSL2 (`20261203T214646Z-cplex`).

* **Configuration:** `config/stage2/eq40_offline_v1.json`, version 1.0.0, status *draft – pending supervisor review*, `protocol_frozen = false`. Every record of every run stores the SHA-256 digest of the configuration.
* **Code:**
  - `fl_downlink/stage2_scenario.py` – parameters, scenario builder, calibration, checks and dimensional report;
  - `fl_downlink/stage2_experiments.py` – solver protocol, metrics, runs and manifests.
* **Tests:** `tests/unit/test_stage2_scenario.py` (45 tests) and `tests/unit/test_stage2_experiments.py` (28 tests); the whole suite gives 427 passed and 20 skipped in the sandbox (8 need PyTorch, 12 need CPLEX), and 447 passed in WSL2.
* **Notebook:** `notebooks/20_milp_buffer_management.ipynb`:
  - Part A – mathematical and consistency tests;
  - Part B – exploratory runs;
  - Part C – publication candidates, locked until the protocol is frozen.
* **Unchanged:**
  - Eq. (40) and its implementation (`fl_downlink/ofdma_milp.py`);
  - Stage I and its results.
* **Not done, by decision:**
  - no Markov chain;
  - no fairness, QoS or priorities;
  - no hybrid agent;
  - no definitive experiments of notebook 21.

## 1. Summary

| Item | Outcome |
|---|---|
| MCS rates and TTI (priority) | Every printed r_m equals ⌊168 × efficiency⌋ of the LTE 4-bit CQI table (TS 36.213, Table 7.2.3-1). Among 100–200 resource elements, only 168 reproduces all 15 values, and only with truncation. The reading is therefore unique: r_m is the number of bits of one resource-block pair (12 subcarriers × 14 OFDM symbols) in one 1 ms TTI. Hence τ = 1 ms and N = 15 RBs, which is a 3 MHz LTE channel. The rates are not altered (section 4). |
| Noise | The printed σ² = 4.74·10⁻¹⁶ W is the noise of **one 15 kHz subcarrier** with NF = 9 dB. Rates per RB need the noise per RB, 12 σ² = 5.69·10⁻¹⁵ W (hypothesis H1). Only the ratio of harvested power to σ² enters the optimisation (section 5). |
| Channel | 3GPP TR 36.814 macro model on the article's cell (R = 467 m, d ≥ 70 m), with 8 dB shadowing, a 14 dBi base-station antenna and Rayleigh fading per RB and TTI. Before shadowing, 76% of users' large-scale gains fall inside the article's printed range [10⁻¹⁰, 10⁻⁸], and so does the median (section 6, H2). |
| Energy | There is no Markov chain. H_i is an exogenous sequence in J per TTI: i.i.d. uniform on [0, P_peak], or constant (H3). B_max keeps the article's ratio 208/112 to the peak harvest of one TTI, which assumes both printed powers convert with the same τ (H4). **Finding:** with the article's printed harvest (≤ 112 mW, i.e. up to 112 µJ per 1 ms TTI) the battery constraint almost never binds, because sending on all 15 RBs at the top MCS costs a median of only 8.4 µJ per TTI. The harvest scale is therefore calibrated: 0.381 mW mean, at which the energy-limited capacity is half the radio capacity. The printed scale is kept as an energy-rich reference (section 7, H5). |
| Traffic and buffers | The Stage I series keep their stations, users and seeds; only the training partition is used for exploration. ℓ = 584 bits, set so that BS2 offers the calibrated energy-limited capacity (H6). F_j = ⌈4 λ_j⌉ (H7). Q₀ = 0 (H8). b₀ = 0 follows the article (section 8). |
| CPLEX protocol | Runtime 22.2.0.0, academic full edition: one thread, deterministic mode, `randomseed` 2026, relative and absolute gaps 0, 60 s for tests and 300 s for longer offline instances. Each solve runs in its own process so that the recorded peak memory is its own. These are experimental proposals (section 11, H9). In the *full* run, 38 of the 96 solves stopped at the limit. |
| Consistency tests | P1–P7 cover the requested checks: transmissions possible, packet versus radio capacity, conservation, constraint activation, response to channel and harvest, reproducibility, and partition leakage. They are unit tests and Part A of notebook 20 (section 10). |
| Exploratory runs | Main execution: CPLEX 22.2.0.0 in WSL2, *full* level, 96 solves (58 optimal, 38 stopped at the time limit). All 14 acceptance criteria pass, B1 and B2 included. Cross-check: HiGHS in the sandbox, *quick* level; the 22 instances that both solvers proved optimal have identical optima. At the calibrated harvest energy stops service in more than half of the TTIs (almost all of them at BS1) and the RBs in about a third; at the article's printed scale no TTI is energy-limited. Six of the 54 instances checked contain a cell-edge user in energy outage. **Finding:** with one thread, zero gaps and 60 s / 300 s, CPLEX proves optimality for every T = 3 solve but for only 2 of the 18 at T ≥ 12. The stopped solves are close to the optimum (drops proven optimal in 23 of 38, otherwise at most 1–4 drops above), but the handling of stopped solves has to be settled before Part C (sections 11 and 13, H9). |

## 2. Classes of parameters

Every parameter in the configuration carries one of five classes:

| Class | Meaning |
|---|---|
| `literature` | printed in a cited source (base article, 3GPP specification, peer-reviewed work) |
| `derived` | computed from literature values by a documented equation, with no free choice |
| `data` | the project's Stage I data (arrival series, users, stations, seeds) |
| `hypothesis` | an experimental choice of this project, pending the supervisor's review |
| `protocol` | solver or experiment-management setting, not a physical parameter |

Equation numbers refer to Document A (Eq. (2)–(3) power and energy, (20) capacity, (38) Ω, (40a)–(40p) the MILP).

## 3. Parameter table

### 3.1 Radio

| Parameter | Symbol | Unit | Value | Class | Reference | Eq. | Generation | Sensitivity |
|---|---|---|---|---|---|---|---|---|
| Resource blocks | N | RB pairs | 15 | literature | Carvalho et al. (2017); TS 36.101 Table 5.6-1 | (40b), (40j) | – | no (fixed by the article) |
| MCS levels | M₊ | levels | 15 (+ zero level = no assignment) | literature | Carvalho et al. (2017); Document A §7 | (40b), (40c), (40l) | – | no |
| TTI | τ | s | 10⁻³ | derived | TS 36.211 §4.1, Table 6.2.3-1; TS 36.213 Table 7.2.3-1 | (3), (20), (40c), (40l) | – | no: τ cancels (section 9) |
| Rates | r_m | bits per RB per TTI (1000 r_m bit/s per RB) | 25, 39, 63, 101, 147, 197, 248, 321, 404, 458, 558, 655, 759, 859, 933 | literature | Carvalho et al. (2017); TS 36.213 | (20), (40c) | `article_mcs(rate_unit="kbit_per_s_per_resource_block")` | no: the reading is unique |
| SNR thresholds | γ_m | linear | 0.3 … 109.6 (−5.2 … 20.4 dB) | literature | Carvalho et al. (2017); Document A; Mehlführer et al. (2009) | (2), (3) | – | no |
| Noise | σ² | W per RB | 5.692·10⁻¹⁵ (−174 dBm/Hz, 180 kHz, NF 9 dB) | derived (H1) | Carvalho et al. (2017); TR 36.814 | (2), (3) | thermal noise formula | yes: literal 4.74·10⁻¹⁶ W |
| Channel gains | α_{i,n,j} | linear | TR 36.814 macro + Rayleigh | hypothesis (H2) | Carvalho et al. (2017); TR 36.814; Tse & Viswanath (2005); Wong et al. (1999) | (2), (3), (40l) | `sample_gains` (section 6) | yes: printed-range log-uniform; block fading over 10 TTIs |

### 3.2 Energy

| Parameter | Symbol | Unit | Value | Class | Reference | Eq. | Generation | Sensitivity |
|---|---|---|---|---|---|---|---|---|
| Harvest profile | H_i = P_i τ | J per TTI | i.i.d. uniform on [0, P_peak] (baseline); constant P_mean | hypothesis (H3) | Carvalho et al. (2017); Document A §3.4; Ozel et al. (2011); Ho & Zhang (2012); Lave & Kleissl (2010); Lave et al. (2012) | (40k)–(40m) | `sample_harvest` | yes: both profiles |
| Harvest scale | P_mean (P_peak = 2 P_mean) | W | calibrated 3.808·10⁻⁴; scarce ×0.25; rich ×4; article literal P_peak = 0.112 | hypothesis (H5) | Carvalho et al. (2017); Document A | (40k), (40l) | `calibrate_energy_scale` (section 7.4) | yes: four levels |
| Battery capacity | B_max | J | (208/112) × P_peak τ = 1.415·10⁻⁶ (calibrated); 2.08·10⁻⁴ (article literal) | hypothesis (H4) | Carvalho et al. (2017); Tutuncuoglu & Yener (2012) | (40k), (40m) | `battery_capacity_j` | yes: ×4 |
| Initial battery | b₀ | J | 0 | literature | Carvalho et al. (2017); Document A §8.5 | (40k), (40l) | – | yes: B_max/2 |

### 3.3 Traffic and buffers

| Parameter | Symbol | Unit | Value | Class | Reference | Eq. | Generation | Sensitivity |
|---|---|---|---|---|---|---|---|---|
| Users | J | users per station | 3 | data | Stage I | index set | `config.USERS_PER_STATION` | no |
| Arrivals | A_{i,j} | packets per TTI | Stage I series, TTIs 201–3500 | data | Stage I | (40d)–(40i) | `series.training_counts`, digests checked | no |
| Packet size | ℓ | bit | 584 | hypothesis (H6) | Document A; Stage I | (40c) | 0.5 N τ r_max / λ_BS2, whole bytes | yes: ×0.5, ×2 |
| Buffer capacity | F_j | packets | ⌈4 λ_j⌉: BS1 6/7/8, BS2 13/16/20, BS3 20/25/29 | hypothesis (H7) | Document A; Little (1961) | (40f), (40g), (40i), (40n), Ω | `buffer_capacities` | yes: D = 2, 8 |
| Initial queue | Q_{0,j} | packets | 0 | hypothesis (H8) | Document A §6.5 | (40c)–(40i) | – | yes: ⌊F_j/2⌋ |
| Drop weight | Ω | – | 1 + T Σ_j F_j | derived | Document A Eq. (38) | (40a) | `Eq40Instance.drop_weight` | no |

The configuration file holds the full justification of each entry, the components of the channel model with their own classes, and the frozen calibration results.

## 4. MCS rates and TTI duration

### 4.1 Evidence

The article (Section IV) prints the set D = {(γ, r)} "with r in bps" and gives τ only as "a factor to convert energy in/from power". The table compares each r_m with the LTE 4-bit CQI table (TS 36.213, Table 7.2.3-1, checked in ETSI TS 136 213 V15.13.0):

| CQI | Modulation | Code rate × 1024 | Efficiency (bit/RE) | 168 × efficiency | ⌊ ⌋ | Printed r_m |
|---|---|---|---|---|---|---|
| 1 | QPSK | 78 | 0.1523 | 25.59 | 25 | 25 |
| 2 | QPSK | 120 | 0.2344 | 39.38 | 39 | 39 |
| 3 | QPSK | 193 | 0.3770 | 63.34 | 63 | 63 |
| 4 | QPSK | 308 | 0.6016 | 101.07 | 101 | 101 |
| 5 | QPSK | 449 | 0.8770 | 147.34 | 147 | 147 |
| 6 | QPSK | 602 | 1.1758 | 197.53 | 197 | 197 |
| 7 | 16QAM | 378 | 1.4766 | 248.07 | 248 | 248 |
| 8 | 16QAM | 490 | 1.9141 | 321.57 | 321 | 321 |
| 9 | 16QAM | 616 | 2.4063 | 404.26 | 404 | 404 |
| 10 | 64QAM | 466 | 2.7305 | 458.72 | 458 | 458 |
| 11 | 64QAM | 567 | 3.3223 | 558.15 | 558 | 558 |
| 12 | 64QAM | 666 | 3.9023 | 655.59 | 655 | 655 |
| 13 | 64QAM | 772 | 4.5234 | 759.93 | 759 | 759 |
| 14 | 64QAM | 873 | 5.1152 | 859.35 | 859 | 859 |
| 15 | 64QAM | 948 | 5.5547 | 933.19 | 933 | 933 |

168 resource elements are one LTE resource-block pair with normal cyclic prefix:
- 12 subcarriers of 15 kHz;
- 7 OFDM symbols per 0.5 ms slot (TS 36.211, Table 6.2.3-1);
- 2 slots per 1 ms subframe, which is the LTE TTI (TS 36.211, Section 4.1).

### 4.2 Uniqueness test

`stage2_scenario.rate_reading_evidence` tries every integer K from 100 to 200 resource elements:
- **Truncation.** ⌊K × efficiency⌋ reproduces all 15 printed values only for K = 168.
- **Rounding.** No K works; with K = 168, rounding fails at CQIs 1, 6, 8, 10, 12 and 13 (for example 25.59 → 26).

The match is therefore neither a coincidence of scale nor a rounding artefact. It is the payload of an RB pair, without deducting the control region or reference signals, as in the article. The tests are `test_rates_are_bits_per_resource_block_pair_and_168_is_the_only_count_that_fits` and `test_rate_reading_fixes_tau_and_bits_per_assignment`; the existing `test_printed_rates_are_floor_of_168_times_the_lte_cqi_efficiency` also checks it.

### 4.3 Alternatives compared

| Reading | Bits carried by one assignment (RB, TTI) | Consequence | Verdict |
|---|---|---|---|
| r_m in bit/s as printed, τ = 1 ms | 0.025–0.933 | no packet of any realistic size fits a TTI, even with all 15 RBs (≤ 14 bits) | rejected |
| r_m in bits per RB per 1 ms TTI (= 1000 r_m bit/s per RB) | 25–933 | consistent with TS 36.211/36.213, N = 15 ↔ 3 MHz | **adopted** |
| 1000 r_m bit/s with τ ≠ 1 ms | 25 τ/1 ms – 933 τ/1 ms | contradicts the 168 elements, which span exactly 1 ms | rejected |

**Conversion adopted.** `rates_bps = 1000 r_m` and τ = 10⁻³ s, so τ r_m equals the printed value in bits. `Eq40Instance.bits_per_assignment` returns exactly the printed integers.

**Residual uncertainty.** The article does not say whether it meant to deduct overhead. Deducting it would change the values, and changing them would contradict the instruction not to alter the rates arbitrarily, so they are used as printed. "bps" is read as shorthand for bits per resource and interval.

## 5. SNR thresholds and noise

**γ_m are linear.**
- They are printed without a unit. As linear ratios they span −5.2 to 20.4 dB in steps of 1.2–2.7 dB.
- That is the range over which the 15 LTE CQIs reach 10% BLER in link-level simulation. Mehlführer et al. (2009, Fig. 5) show BLER curves about 2 dB apart between −10 and 20 dB.
- Read as dB, 109.6 dB would be meaningless. Document A requires linear values in Eq. (2).

**σ² is the noise of one subcarrier.**
- −174 dBm/Hz + 10 log₁₀(15 kHz) + 9 dB = −123.24 dBm = 4.743·10⁻¹⁶ W. This matches the printed 4.74·10⁻¹⁶ W to three digits.
- The 9 dB is the UE noise figure of TR 36.814, and the article calls σ² "the noise power at the receiver in the bandwidth of a subcarrier".
- Since r_m is the payload of a whole RB (180 kHz), the SNR γ_m must hold over 12 subcarriers. At constant power spectral density this needs 12 times the power.
- The configuration therefore uses σ² = 12 × 4.743·10⁻¹⁶ = 5.692·10⁻¹⁵ W (−112.45 dBm, **H1**). The literal value is kept as a sensitivity level.

**Only P_h/σ² matters.**
- Rows (40k)–(40m) are homogeneous in energy: multiplying every e, H_i and B_max by the same factor leaves the feasible set unchanged.
- e ∝ σ² (Eq. (3)), while H_i and B_max scale with the harvested power.
- Hence the solution depends on σ² and P_h only through their ratio. This is the "noise–harvest invariance" check of section 9.
- With the harvest scale calibrated against the transmission demand (section 7.4), the noise hypothesis does not change any optimal decision. It changes only the absolute energies reported in joules.

## 6. Channel gains

The article prints only "α ranging from 10⁻⁸ to 10⁻¹⁰" and the cell: R = 467 m, users uniform in the circle, minimum distance 70 m. The configuration uses

α_{i,n,j} = G_BS G_UE · 10^{−PL(d_j)/10} · 10^{S_j/10} · |h_{i,n,j}|²,

with the following components:

| Component | Value | Class | Source |
|---|---|---|---|
| user distance d_j | uniform in area on 70–467 m | literature | Carvalho et al. (2017) |
| path loss | PL = 128.1 + 37.6 log₁₀(d / km) dB | literature | TR 36.814, Table A.2.1.1-2 (macro) |
| shadowing S_j | N(0, 8²) dB per user, constant within a window | literature | TR 36.814 |
| antenna gains | G_BS = 14 dBi, G_UE = 0 dBi | literature | TR 36.814, Table A.2.1.1-2 |
| fast fading | \|h\|² ~ Exp(1), independent per RB, user and TTI | hypothesis | Tse & Viswanath (2005), Sections 2.3–2.4 |
| penetration loss | none (outdoor users) | hypothesis | – |
| redraw | geometry and shadowing per instance (window) | literature (practice) | Carvalho et al. (2017): users drawn per instance |

**Consistency with the printed range.**
- Without shadowing, 76% of the large-scale gains fall inside [10⁻¹⁰, 10⁻⁸], and the median does too (A.4 of notebook 20).
- Without the 14 dBi antenna gain the median would be 9.5·10⁻¹², outside the range. The antenna gain is therefore what reconciles TR 36.814 with the article.
- Shadowing and fading spread the gains beyond the printed range, as any physical channel does.

**Fading.**
- Independent fading across TTIs corresponds to high mobility. With T_c = 1/(4 D_s) and D_s = 2 f_c v / c (Tse & Viswanath, 2005, Section 2.3.1), the coherence time at 2 GHz is about 0.6 ms at 120 km/h but about 23 ms at 3 km/h, so pedestrian fading stays correlated over some twenty TTIs.
- Block fading over 10 TTIs is a sensitivity level (`fading_block_ttis`).
- Independent fading across RBs gives the frequency diversity that multiuser OFDMA allocation exploits (Wong et al., 1999); real coherence bandwidths span a few RBs.

**Sensitivity.** `printed_range_loguniform` draws α i.i.d. log-uniform on the printed range: the literal reading, without geometry.

## 7. Energy harvesting and battery

### 7.1 Three different quantities

| Quantity | Symbol | Unit | Meaning |
|---|---|---|---|
| harvested power | P_i | W | power delivered by the harvester during TTI i |
| energy received in a TTI | H_i = P_i τ | J | the exogenous input of Eq. (40), received at the start of TTI i |
| battery capacity | B_max | J | maximum energy stored after the harvest of a TTI ((40k), (40m)) |

### 7.2 What the article prints

- h_max = 112 mW and b_max = 208 mW, both in **power** units, while the formulation calls H and B_max energies. τ only converts between the two; for example, the article's causality constraint (5) is written with a 1/τ factor.
- The harvest follows a first-order Markov chain with S = 7 states, each "an interval of length 16 mW" (7 × 16 = 112). Within state k, H is uniform on [(k−1) h_max/S, k h_max/S]. The transition matrix is not printed.
- The battery starts with the first harvest only ("available power at TTI 1 resulting from the conversion … of the harvested energy H1").
- The source is photovoltaic (Document A, Section 3.1).

### 7.3 Profiles without a Markov chain (H3)

Document A takes H_i as an exogenous input; the chain is not used (decision of 2 December 2026). `sample_harvest` generates reproducible sequences without states or transition matrices:

- **`iid_uniform` (baseline).** P_i ~ U[0, P_peak], independent across TTIs. This keeps the article's within-state uniform draw over its whole support, with independent draws in place of the chain, which is equivalent to equiprobable states.
- **`constant`.** P_i = P_mean. This follows the physics of the article's photovoltaic source: irradiance changes over seconds to hours (Lave & Kleissl, 2010; Lave et al., 2012, with 1 s data), so over a window of at most 48 ms the harvested power is constant.

Both profiles have the same mean, so comparing them isolates the effect of variability. Offline energy-harvesting studies treat the harvest profile as a known input in the same way (Ozel et al., 2011; Ho & Zhang, 2012; reviews: Ulukus et al., 2015; Ku et al., 2016).

### 7.4 The energy scale (H5)

**Finding.** With Eq. (2), the RB noise and the channel of section 6, consider sending on all 15 RBs at MCS 15, each RB to the best of three users:
- it costs a median of **8.4 µJ** per TTI (90th percentile 65 µJ), and 0.7 µJ with the literal σ²;
- the article's harvest delivers up to **112 µJ** per TTI (mean 56 µJ under `iid_uniform`), using the τ = 1 ms conversion.

A literal reproduction therefore leaves the battery constraint almost never binding. The optimisation then reduces to a radio and buffer problem with a capacity of 13,995 bits per TTI.

The article's own Fig. 1 suggests that its energy constraint was active:
- its axis spans 20–120 kbps for T = 3–12;
- an energy-unconstrained optimum would reach 3 × 15 × 933 = 42 kbps at T = 3 and 168 kbps at T = 12, with rates read as printed.

The absolute energy scale of the article cannot be recovered from its printed values.

**Calibration (`calibrate_energy_scale`).**
1. Draw 4000 independent channel realisations (J = 3, N = 15, best user per RB; seed 20261203, independent of every experiment stream).
2. For each, compute the LP upper bound on the bits one TTI can carry with an energy budget E. It is a multiple-choice knapsack, solved greedily on the upper concave hull of (γ_m, r_m), which contains MCS 4, 5, 6, 8, 9, 11, 12, 13, 14 and 15.
3. Average over the realisations, and divide by the radio capacity N τ r_max = 13,995 bits.
4. The calibrated level is the mean harvested energy per TTI E* at which this fraction equals 0.5.

E* = 3.808·10⁻⁷ J, so P_mean = 0.381 mW and P_peak = 0.762 mW. The calibration uses no traffic and no forecasts.

| Harvest level | P_mean (mW) | P_peak (mW) | Mean H per TTI (µJ) | B_max (µJ) | Energy-limited capacity (% of radio) |
|---|---|---|---|---|---|
| scarce (×0.25) | 0.0952 | 0.190 | 0.0952 | 1.415 | 32 |
| **calibrated** | **0.381** | **0.762** | **0.381** | **1.415** | **50** |
| rich (×4) | 1.52 | 3.05 | 1.52 | 1.415 | 70 |
| article literal | 56 | 112 | 56 | 208 | 99 |

The calibrated, scarce and rich levels share the calibrated battery: the hardware does not change with the weather. The article-literal level uses its own printed b_max.

The calibrated level is far below the article's printed harvest. It corresponds to a harvester of tenths of a milliwatt, but the RF power needed in this noise-limited single cell is also small: about 0.2 mW (−7 dBm) per RB for a median user at MCS 9, and less when each RB goes to the best of three users. **The choice between the calibrated and the rich level as the main operating point is the main open energy hypothesis.**

### 7.5 Battery (H4) and initial energy

- **B_max.** The article prints b_max = 208 mW. We do **not** read this as a capacity in joules. The configuration keeps the article's dimensionless ratio B_max/(P_peak τ) = 208/112 = 1.857: the battery holds 1.86 TTIs of peak harvest. This relies on the hypothesis that both printed powers convert with the same τ. With the calibrated level, B_max = 1.415 µJ; with the literal level, 208 mW × 1 ms = 208 µJ. Sensitivity: B_max × 4.
- **b₀.** b₀ = 0 follows the article's initialisation. Document A notes that b₀ = 0 with ω = 0 recovers the article's causality. Sensitivity: b₀ = B_max/2.

## 8. Traffic and buffers

### 8.1 Arrivals

- The arrivals are the Stage I series: stations BS1–BS3, users 1–3 and seeds 7, 42, 123, 202 and 777, each with its own identity.
- `window_arrivals` regenerates the training series with the frozen generator (`series.training_counts`) and checks every series against the SHA-256 digest recorded in the Stage I fit cache.
- The training partition is identical in the stationary, gradual and abrupt scenarios (γ = 0). The scenario dimension therefore enters only with the validation windows of Part C.

**Partitions** (`check_window`):

| Partition | TTIs | Use | Access |
|---|---|---|---|
| exploration | 201–3500 | calibration of ℓ and F_j; Part B | always |
| candidates | 3501–4250 | Part C | only when `protocol_frozen = true` |
| test | 4251–5000 | final evaluation | never read by this study |

### 8.2 Loads, packet size and buffers

Mean arrivals per TTI (exploration range, averaged over the five seeds):

| Station | User 1 | User 2 | User 3 | Total | Offered bits per TTI (ℓ = 584) | Load / energy-limited capacity | Load / radio capacity |
|---|---|---|---|---|---|---|---|
| BS1 | 1.291 | 1.585 | 1.941 | 4.817 | 2813 | 0.40 | 0.20 |
| BS2 | 3.234 | 3.975 | 4.777 | 11.986 | 7000 | 1.00 | 0.50 |
| BS3 | 4.858 | 6.056 | 7.237 | 18.151 | 10600 | 1.51 | 0.76 |

**Packet size (H6).**
- Stage I counts packets but defines no size, and Document A leaves ℓ open.
- ℓ = 0.5 N τ r_max / λ_BS2 = 0.5 × 13,995 / 11.986 = 583.8, which gives **584 bits** (whole bytes).
- With one common ℓ the three stations span three nominal regimes.

**Radio check (P2).** One packet needs the following number of RBs at MCS 1…15:

24, 15, 10, 6, 4, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1.

- It therefore fits one RB from MCS 12 up.
- It needs all 15 RBs at MCS 2.
- It does not fit at MCS 1, since 15 × 25 = 375 bits.
- No combination of ℓ, r_m and τ makes transmission impossible. The ×2 sensitivity level (1168 bits) needs at least two RBs.

**Buffers (H7).**
- F_j = ⌈D λ_j⌉ with D = 4 TTIs: by Little's law (Little, 1961), a full buffer corresponds to about four TTIs of waiting.
- The resulting values are BS1 6/7/8, BS2 13/16/20 and BS3 20/25/29 packets.
- With these values, overloaded stations overflow within the experimental horizons; a buffer longer than the horizon could never drop.
- Sensitivity: D = 2 and 8.

**Initial queues (H8).** Q₀ = 0 for each window, the convention of Document A, Section 6.5. Sensitivity: ⌊F_j/2⌋.

## 9. Dimensional consistency report

`stage2_scenario.dimensional_report` runs fifteen checks. They are stored by notebook 20 as `dimensional_report.csv`, and all pass:

| Check | Expression | Result |
|---|---|---|
| rate reading | r_m = ⌊168 × efficiency_m⌋ | K = 168 only |
| bits per assignment | τ [s] × r_m [bit/s] = bit | equals the printed r_m |
| SNR thresholds | 10 log₁₀ γ_m | −5.2 … 20.4 dB |
| noise of one subcarrier | −174 dBm/Hz + 10 log₁₀(15 kHz) + 9 dB | 4.743·10⁻¹⁶ W (printed 4.74·10⁻¹⁶) |
| noise per RB | 12 σ²(15 kHz) | 5.692·10⁻¹⁵ W |
| energy per assignment | e = τ [s] σ² [W] γ / α = J | equals τ × Eq. (2) |
| harvest energy per TTI | H_i = P_i [W] τ [s] = J | within [0, P_peak τ] |
| battery ratio | B_max / (P_peak τ) | 208/112 |
| τ invariance | τ × 2.5 with energies = power × τ | identical e/H, B/H, bits |
| noise–harvest invariance | σ², H, B_max × 7 | identical e/B_max |
| packet fits the radio | ℓ ≤ τ r_max | 584 ≤ 933 bits |
| reference load | ℓ λ_BS2 / (0.5 N τ r_max) | 1.000 |
| gain range | median large-scale gain | inside [10⁻¹¹, 10⁻⁷] |
| energy unit of the matrix | B_max / u | in [100, 1000) |
| drop weight | Ω = 1 + T Σ F_j | > T Σ F_j |

**τ invariance.** When harvest and battery are given as power × τ, every energy row of Eq. (40) scales with τ, so the energy subsystem is unchanged. τ then enters only through τ r_m, the bits per assignment, which the rate reading fixes. The τ-conversion of the article's 112 and 208 mW therefore matters only through their ratio. This is why that ratio, not the absolute 208 mW, is kept.

## 10. Physical consistency tests

| Id | Check | Where | How |
|---|---|---|---|
| P1 | transmissions possible | `presolve_checks`; notebook A.7 | exact minimum energy of one packet per (TTI, user), by dynamic programming over bits, against B_max; users that can never be served are reported |
| P2 | radio capacity vs packet size | `presolve_checks`; A.7 | ℓ ≤ τ r_max and ≤ N τ r_max; RBs per packet per MCS |
| P3 | conservation of packets and energy | `run_metrics` (from `verify_solution`); B.6 | packet balance residual 0; energy balance (Eq. (35)) residual ≤ 10⁻⁶ B_max |
| P4 | buffer and battery constraints active | `run_metrics`, `binding_resource`; B.6 | drops (overflow), energy-limited TTIs, RB-limited TTIs and battery saturation each occur at least once |
| P5 | response to channel and harvest | `perturbed`; unit tests on random instances; A.9 | harvest × 2, gains × 2, battery × 2 or ℓ × 0.5 never increase the optimum; harvest × 0 increases it |
| P6 | reproducibility | `instance_digest`, nested horizons; A.10, B.5 | same spec → same digest on one machine (across machines a last-digit difference can change it, section 13); T-instance is a prefix of the 2T-instance; repeated solves agree |
| P7 | no leakage between partitions | `check_window`; A.11; unit tests | windows outside 201–3500 refused; validation needs the freeze; test always refused; calibration reads training only |

**Energy-limited** and **RB-limited** TTIs (`binding_resource`) are diagnostics of the returned plan:
- A TTI is RB-limited when packets remain queued and every RB is assigned.
- It is energy-limited when packets remain queued and some RBs are free, but the energy left in the battery cannot pay for one more packet of any waiting user on those RBs. The spare bits of the RBs the user already holds are counted.

Eq. (40) prices drops and backlog only. When energy does not bind, a returned plan may therefore use surplus subcarriers or MCS levels, counted in `releasable_subcarrier_pairs`, and its energy use and battery states are not determined by the optimisation. For this reason:
- the energy not stored and the battery columns are also given for the **canonical replay** of the chosen plan, which stores all the harvest that fits and gives the minimum energy not stored for that plan;
- no objective or tie-breaking rule is added.

## 11. Solver protocol (H9)

| Setting | CPLEX (main solver) | HiGHS (cross-check) |
|---|---|---|
| runtime | IBM ILOG CPLEX Optimization Studio 22.2.0, academic full edition (runtime 22.2.0.0) | SciPy `milp` |
| threads / mode | 1 thread, `parallel = 1` (deterministic) | default |
| seed | `randomseed = 2026`, recorded | – |
| gaps | `mipgap = 0`, `absmipgap = 0` | `mip_rel_gap = 0` |
| time limit | 60 s (tests, T ≤ 12), 300 s (offline, T = 24–48) | same |
| logs | CPLEX log per solve; status, objective, best bound, gap, wall/CPU/deterministic time, nodes, peak memory | status, objective, bound, gap, time, memory |

- **Isolation.** Each solve runs in a fresh process (`multiprocessing`, start method `spawn`), so the recorded peak memory belongs to that solve.
- **Absolute gap.** An absolute gap of 0.999 would prove the same optimum, because the objective is an integer. The protocol uses 0, as requested.
- **Status.** A solve that stops at the limit is reported with its status, bound and gap, and is never called optimal.
- **Nature of the values.** These are experimental proposals, not literature requirements. Limits and thread counts can be compared later.
- **Observed in the CPLEX run.** 38 of the 96 solves of the *full* run stopped at the limit; optimality was proven for every T = 3 solve and for 2 of the 18 at T ≥ 12 (section 13). In 23 of the stopped solves the drops are proven optimal and the backlog is at most 1–6 packets above the optimum; in the other 15 the optimal drops are at most 1–4 lower. On the WSL2 machine CPLEX counted a median of 1,404 deterministic ticks per second of solve time (652–2,214 across solves); the solves stopped at 60 s had used 61,259–132,823 ticks and those stopped at 300 s 323,655–474,278. Options that leave Eq. (40) unchanged, for the supervisor's choice before Part C:
  - longer limits for the offline instances;
  - more threads in CPLEX's deterministic parallel mode, which reproduces the same search for the same model, parameter settings and platform (IBM, *parallel mode switch*);
  - a deterministic time limit (`dettimelimit`), counted in ticks of work instead of seconds, so that a stopped solve ends at the same point of the same search in every execution on the same platform. The length of a tick varies by platform (IBM, *deterministic time limit*). The ticks of every CPLEX solve are already stored (`record.extra.deterministic_ticks` in the trajectory files);
  - stopped solves reported with their bound and gap as part of the result, as now.

## 12. Experimental design of notebook 20

| Part | Content | Partition |
|---|---|---|
| A | A.1 parameters · A.2 rate reading · A.3 dimensional report · A.4 channel · A.5 energy scale · A.6 traffic and buffers · A.7 transmission checks (P1, P2) · A.8 solver cross-checks on T = 3 instances (verification, `BufferSimulator`, lexicographic two-stage, sizes; HiGHS against CPLEX) · A.9 response tests (P5) · A.10 reproducibility (P6) · A.11 partitions (P7) | exploration |
| B | B.1 incremental horizons on the baseline, both harvest profiles: T = 3, 6, 12 (CPLEX) or 3, 6 (HiGHS) · B.2 T = 24, 48 (CPLEX, 300 s) · B.3 one-factor sensitivity at T = 6 (CPLEX) or 3 (HiGHS) · B.4 the five Stage I seeds · B.5 repeated solves (B6) | exploration |
| C | publication candidates: validation windows, three scenarios, five seeds, T = 12, 24, 48 | candidates – **locked** |

- Every block writes `runs.csv` (73 fields per run, `stage2_experiments.REQUIRED_ROW_FIELDS`), one trajectory file per run, CPLEX logs and a manifest under `results/eq40_offline/exploratory/<run_id>/<block>/`.
- The figures and their CSV tables are written under `<run_id>/figures/`.
- Each window starts at the same TTIs for every horizon, so a shorter instance is the prefix of a longer one.

## 13. Exploratory results

**Executions stored** under `results/eq40_offline/exploratory/`. Both are exploratory numbers on the training partition, not results.

| Execution | Environment | Solver and level | Blocks | Solves | Optimal | Stopped at the limit | Acceptance criteria |
|---|---|---|---|---|---|---|---|
| `20261203T214646Z-cplex` (main) | WSL2 | CPLEX 22.2.0.0, *full* | B.1 at T = 3, 6, 12 · B.2 at T = 24, 48 · B.3 and B.4 at T = 6 | 96 + 4 repeated | 58 | 38 | all 14 pass, B1 and B2 included |
| `sandbox-highs-quick` (cross-check) | development sandbox | HiGHS, *quick* | B.1 at T = 3, 6 · B.3 and B.4 at T = 3 · no B.2 | 78 + 4 repeated | 69 | 9 | B3–B7 and P1–P7 pass; B1 and B2 need CPLEX |

- The tables come from `runs_all.csv` of each execution. The CPLEX execution covers every block; the HiGHS one appears only in the cross-check.
- Each row sums over its instances. In B.1 a row covers two windows, so 2T TTIs; B.2, B.3 and B.4 use one window per station (start TTI 2185).

**B.1 – incremental horizons, CPLEX** (calibrated harvest, two windows per station):

| T | Harvest profile | Station | Offered | Served (%) | Drops | Backlog | Energy used / harvested (%) | Energy-limited TTIs | RB-limited TTIs | Optimal / runs | Mean time (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | i.i.d. uniform | BS1 | 35 | 37.1 | 3 | 44 | 70.1 | 6 | 0 | 2/2 | 0.1 |
| 3 | i.i.d. uniform | BS2 | 73 | 61.6 | 0 | 60 | 98.5 | 4 | 2 | 2/2 | 0.5 |
| 3 | i.i.d. uniform | BS3 | 101 | 55.4 | 0 | 102 | 99.9 | 2 | 4 | 2/2 | 0.9 |
| 3 | constant | BS1 | 35 | 48.6 | 0 | 39 | 97.7 | 6 | 0 | 2/2 | 0.1 |
| 3 | constant | BS2 | 73 | 74.0 | 0 | 46 | 99.8 | 3 | 3 | 2/2 | 0.3 |
| 3 | constant | BS3 | 101 | 55.4 | 0 | 102 | 97.8 | 4 | 2 | 2/2 | 0.3 |
| 6 | i.i.d. uniform | BS1 | 66 | 39.4 | 13 | 122 | 98.6 | 11 | 0 | 2/2 | 0.4 |
| 6 | i.i.d. uniform | BS2 | 149 | 66.4 | 3 | 187 | 99.8 | 7 | 4 | 2/2 | 20.3 |
| 6 | i.i.d. uniform | BS3 | 200 | 48.0 | 9 | 368 | 98.7 | 4 | 4 | 0/2 | 60.0 |
| 6 | constant | BS1 | 66 | 48.5 | 9 | 115 | 99.8 | 9 | 0 | 2/2 | 1.2 |
| 6 | constant | BS2 | 149 | 71.1 | 1 | 188 | 99.7 | 4 | 7 | 1/2 | 48.2 |
| 6 | constant | BS3 | 200 | 49.0 | 7 | 376 | 99.9 | 3 | 5 | 1/2 | 44.9 |
| 12 | i.i.d. uniform | BS1 | 136 | 48.5 | 37 | 290 | 95.1 | 22 | 0 | 1/2 | 34.3 |
| 12 | i.i.d. uniform | BS2 | 356 | 71.6 | 39 | 510 | 100.0 | 6 | 16 | 0/2 | 60.0 |
| 12 | i.i.d. uniform | BS3 | 431 | 47.6 | 109 | 974 | 99.2 | 9 | 13 | 0/2 | 60.0 |
| 12 | constant | BS1 | 136 | 52.2 | 33 | 264 | 99.6 | 24 | 0 | 1/2 | 37.1 |
| 12 | constant | BS2 | 356 | 72.8 | 34 | 452 | 99.8 | 9 | 15 | 0/2 | 60.0 |
| 12 | constant | BS3 | 431 | 47.6 | 107 | 979 | 99.6 | 10 | 12 | 0/2 | 60.0 |

**B.2 – longer horizons, CPLEX** (i.i.d. harvest, 300 s). Every solve stopped at the limit; the drops column gives the incumbent and, in brackets, the lower bound on the optimal drops:

| T | Station | Offered | Served (%) | Drops (bound) | Backlog | Energy used / harvested (%) | Energy-limited TTIs | RB-limited TTIs | Relative gap | Peak memory (MB) |
|---|---|---|---|---|---|---|---|---|---|---|
| 24 | BS1 | 142 | 63.4 | 32 (31) | 287 | 99.3 | 9 | 0 | 0.025 | 337 |
| 24 | BS2 | 298 | 73.8 | 44 (42) | 659 | 100.0 | 9 | 12 | 0.055 | 404 |
| 24 | BS3 | 424 | 35.8 | 209 (207) | 1273 | 99.7 | 10 | 4 | 0.010 | 456 |
| 48 | BS1 | 288 | 67.0 | 83 (81) | 599 | 99.9 | 24 | 0 | 0.023 | 515 |
| 48 | BS2 | 562 | 79.7 | 81 (77) | 1449 | 99.9 | 11 | 34 | 0.053 | 582 |
| 48 | BS3 | 839 | 39.1 | 449 (445) | 2621 | 100.0 | 24 | 10 | 0.010 | 637 |

**B.3 – one factor at a time, CPLEX** (T = 6, sums over the three stations). The baseline is the B.1 instance with i.i.d. harvest in the same window; it served 88 of 197 packets:

| Level | Served (%) | Drops | Backlog | Energy-limited TTIs | RB-limited TTIs | Saturated TTIs | Optimal / runs |
|---|---|---|---|---|---|---|---|
| baseline | 44.7 | 15 | 377 | 11 | 1 | 0 | 2/3 |
| harvest scarce (×0.25) | 19.3 | 31 | 507 | 15 | 0 | 0 | 2/3 |
| harvest rich (×4) | 74.1 | 2 | 193 | 6 | 8 | 7 | 3/3 |
| harvest article literal | 100.0 | 0 | 1 | 0 | 1 | 0 | 3/3 |
| channel printed range | 90.4 | 0 | 101 | 2 | 5 | 0 | 1/3 |
| noise literal | 92.9 | 0 | 71 | 2 | 5 | 0 | 2/3 |
| battery ×4 | 44.7 | 15 | 377 | 10 | 2 | 0 | 2/3 |
| buffer D = 2 | 47.2 | 55 | 237 | 12 | 3 | 0 | 1/3 |
| buffer D = 8 | 49.2 | 0 | 370 | 14 | 3 | 0 | 3/3 |
| packet ×0.5 | 74.1 | 2 | 189 | 11 | 1 | 0 | 3/3 |
| packet ×2 | 21.8 | 28 | 493 | 13 | 1 | 0 | 3/3 |
| initial battery B_max/2 | 52.3 | 8 | 323 | 9 | 4 | 0 | 1/3 |
| initial queue ⌊F/2⌋ | 49.7 | 54 | 643 | 12 | 2 | 0 | 1/3 |
| block fading, 10 TTIs | 46.2 | 13 | 371 | 12 | 1 | 0 | 2/3 |

Every stopped solve of this table has its drops proven optimal, so the drops column is exact; each stopped backlog is at most 6 packets above its optimum.

**B.4 – Stage I seeds, CPLEX** (T = 6, three stations). Each seed changes the arrivals and, through the spawn keys, the channel and harvest draws; seed 42 is the B.3 baseline:

| Seed | Offered | Served (%) | Drops | Backlog | Optimal / runs | Never-servable user |
|---|---|---|---|---|---|---|
| 7 | 212 | 46.7 | 21 | 375 | 0/3 | BS3, user 2 |
| 42 | 197 | 44.7 | 15 | 377 | 2/3 | – |
| 123 | 217 | 43.8 | 23 | 391 | 3/3 | – |
| 202 | 210 | 66.2 | 20 | 235 | 2/3 | – |
| 777 | 246 | 19.9 | 71 | 529 | 2/3 | BS2, user 1 |

**Cross-check with HiGHS** on the same instances (T = 3 and 6, i.i.d. profile, sums over the two windows):

| T | Station | Drops, CPLEX / HiGHS | Backlog, CPLEX / HiGHS | Optimal solves, CPLEX / HiGHS |
|---|---|---|---|---|
| 3 | BS1 | 3 / 3 | 44 / 44 | 2 / 2 |
| 3 | BS2 | 0 / 0 | 60 / 60 | 2 / 2 |
| 3 | BS3 | 0 / 0 | 102 / 102 | 2 / 2 |
| 6 | BS1 | 13 / 13 | 122 / 122 | 2 / 2 |
| 6 | BS2 | 3 / 3 | 187 / 188 | 2 / 1 |
| 6 | BS3 | 9 / 9 | 368 / 408 | 0 / 0 |

- **Same instances.** The offered packets are identical in every row, and 26 of the 30 instances shared by the two executions have identical SHA-256 instance digests. The other 4 (BS3, window 2517, T = 3 and 6, both profiles) differ in one value: the large-scale gain of user 3 is 1.5832173161083658·10⁻⁸ in the sandbox and 1.583217316108366·10⁻⁸ in WSL2, one unit apart in the last binary place. The dB values agree to the bit; the conversion `10 ** (gain_db / 10)` rounds differently under NumPy 2.5.3 (sandbox) and 2.4.6 (WSL2).
- **Same optima.** The 22 instances that both solvers proved optimal (both profiles) have identical objectives and served packets, including the two T = 3 instances whose digests differ.
- **CPLEX improves on HiGHS at T = 6.** It proves both optima of BS2 (backlog 187; HiGHS had stopped one of them at 60 s, with 188). At BS3 neither solver proves optimality, but CPLEX's incumbents serve 96 packets instead of 87, and their bounds place the optimal backlog between 363 and 368, against 408 for HiGHS.
- **Quantities that depend on the plan.** In instances that both runs solved to optimality, the counts of energy- and RB-limited TTIs differ (T = 3, BS2 and BS3: CPLEX 4 and 2 energy-limited TTIs, HiGHS 3 and 3), and so does the energy spent (T = 3, BS1, i.i.d.: 70.1% of the harvest with CPLEX, 92.1% with HiGHS). These describe the returned plan, not the instance (section 10).
- **Digests across machines.** A digest certifies bit-identical instances. A harmless difference in the last digit, as here, changes it, so a check across machines has to compare the instance values within a tolerance.

**Solves stopped at the time limit** (CPLEX):

| Horizon | Blocks | Solves | Proven optimal | Stopped | Stopped, drops proven optimal | Distance of the stopped solves to the optimum |
|---|---|---|---|---|---|---|
| T = 3 | B.1 | 12 | 12 | 0 | – | – |
| T = 6 | B.1, B.3, B.4 | 66 | 44 | 22 | 21 | backlog at most 1–6 packets above; one solve (B.4, seed 202, BS2) at most 1 drop above |
| T = 12 | B.1 | 12 | 2 | 10 | 2 | BS1: backlog at most 5–6 above; BS2 and BS3: at most 1–2 drops above |
| T = 24, 48 | B.2 (300 s) | 6 | 0 | 6 | 0 | at most 1–4 drops above (0.9–4.9%) |

- **How the bound is read.** The objective is an integer, and Ω exceeds any possible sum of queues (Eq. (38)); every record satisfies objective = Ω × drops + backlog. A best bound therefore fixes the drops before the backlog: the optimal drops lie between ⌊⌈bound⌉ / Ω⌋ and the incumbent's drops, and when these coincide the backlog lies between ⌈bound⌉ − Ω × drops and the incumbent's backlog.
- **Result.** In 23 of the 38 stopped solves the incumbent's drops are already proven optimal; only the backlog can still improve, by 1–6 packets (a median of 1.6%, at most 6.2% where the backlog is 10 or more). In the other 15, the optimal drops are at most 1–4 below the incumbent's (0.9–18.2%).
- **Repeatability.** B6 repeated two T = 3 instances, solved to optimality in about 0.1 s: identical status and objective. A wall-clock limit can stop the same search at different points, so a stopped solve can return another incumbent in another execution, as one HiGHS T = 6 instance did between two sandbox executions (one packet of backlog).
- **Part C.** It is configured with T = 12, 24 and 48 at 300 s; at these horizons CPLEX proved optimality for 2 of the 18 solves here. How stopped solves are handled has to be settled before the protocol is frozen (section 11, H9).

**What the runs show.**
1. **Packets are transmitted** in every instance (P1), and every packet decision replays exactly in `BufferSimulator` (B3). Both hold in both executions.
2. **Energy binds at the calibrated level, and the channel decides how much.**
   - In B.1, energy stops service in 56–57% of the TTIs and the RBs in 34–35%, for both harvest profiles. With i.i.d. harvest, energy does so in 39 of the 42 TTIs at BS1; at BS2 and BS3 in 17 and 15, where the RBs run out first in 22 and 21. These counts describe the returned plans.
   - The plans spend 98.6% of the energy harvested in B.1 (70.1–100% per row; the lowest row is one choice among optimal plans, see the cross-check).
   - The battery saturates only at the rich level (7 TTIs in B.3).
3. **Edge users.** In 6 of the 54 Part B instances checked in A.7 of the CPLEX run (6 of 36 with HiGHS), one user cannot send a single packet even with a full battery: user 3 of BS1 in window 2517 (T = 3 and 6, both profiles), user 2 of BS3 for seed 7 and user 1 of BS2 for seed 777. It is a cell-edge user with deep shadowing under the calibrated battery of 1.4 µJ: energy outage, produced by H2, H4 and H5 together. It is not an error, but it inflates drops (66 at BS2 for seed 777).
4. **Regimes.** The nominal load ratios 0.4/1.0/1.5 do not hold in the runs: BS1, nominally at 0.4, serves 37–52% of its packets in B.1. The calibration bound is optimistic, for three reasons:
   - it ignores packet granularity;
   - the best user of an RB may have no packet;
   - edge users are in outage.

   All three stations are congested at the calibrated level. The rich level gives the intended middle regime.
5. **Horizon.** Drops and backlog per TTI grow with T at every station in B.1, for both profiles: at BS3 with i.i.d. harvest, from 0 to 4.5 drops and from 17 to 41 packets of backlog per TTI between T = 3 and 12. In B.2, BS3 reaches 8.7 and 9.4 drops per TTI at T = 24 and 48. With i.i.d. harvest the served share rises with T at BS1 and BS2 (37.1 → 48.5%, 61.6 → 71.6%) and falls at BS3 (55.4 → 47.6%), whose load exceeds the energy-limited capacity. Values at T ≥ 12, and at T = 6 for BS3, include stopped solves. Notebook 21 has to compare policies at matched horizons.
6. **Sensitivity** (CPLEX, T = 6; HiGHS at T = 3 shows the same large effects).
   - The energy scale moves service from 19.3% (scarce harvest) to 100% (article-literal harvest). The printed-range channel and the literal noise give 90–93%: drops vanish and the backlog falls by 73–81%.
   - The packet size acts the same way: ×0.5 serves 74.1%, ×2 serves 21.8%.
   - The battery size changes neither drops nor backlog while the battery never fills.
   - The buffer size moves losses between drops and backlog (D = 2: 55 drops and a backlog of 237; D = 8: no drop and 370).
   - The initial conditions matter at short horizons (half-full buffers: 54 drops).
7. **Solvers.** Wherever both solvers prove optimality they agree exactly. CPLEX proves optimality for every T = 3 solve, two thirds of the T = 6 solves, 2 of the 12 at T = 12 and none at T = 24 or 48. The stopped solves are close to the optimum (table above) but not proven; handling them is the open part of H9.

## 14. Hypotheses for the supervisor's review

| Id | Hypothesis | Alternatives | What it affects |
|---|---|---|---|
| H1 | σ² over one RB (12 × printed) | literal σ² | absolute energies only (absorbed by H5) |
| H2 | TR 36.814 macro + 14 dBi + 8 dB shadowing + Rayleigh fading i.i.d. per RB and TTI; geometry per window | printed-range log-uniform; block fading; fixed geometry per station | energy per packet, outage of edge users |
| H3 | harvest i.i.d. uniform on [0, P_peak] (baseline) or constant | measured PV traces; other distributions | variability of energy arrivals |
| H4 | B_max = (208/112) P_peak τ | 208 mW read with another conversion; larger batteries | battery saturation |
| H5 | harvest scale calibrated at 50% energy-limited capacity (0.381 mW mean) | rich (×4); article literal (112 mW peak, energy never binds) | whether energy binds; regimes |
| H6 | ℓ = 584 bits (BS2 load = calibrated capacity) | a literature packet size; other reference station | load regimes |
| H7 | F_j = ⌈4 λ_j⌉ | D = 2, 8 or fixed sizes | when drops appear |
| H8 | Q₀ = 0 per window (b₀ = 0 follows the article) | warm start | short horizons |
| H9 | one thread, gaps 0, 60/300 s | longer limits; more threads in deterministic mode; deterministic time limit (`dettimelimit`); stopped solves reported with bound and gap | proof of optimality (38 of 96 CPLEX solves stopped at the limit, 16 of 18 at T ≥ 12), runtime, repeatability of stopped solves |

## 15. References

- 3GPP TS 36.101, *E-UTRA; UE radio transmission and reception*, Section 5.6, Table 5.6-1. https://www.3gpp.org/ftp/Specs/archive/36_series/36.101/
- 3GPP TS 36.211, *E-UTRA; Physical channels and modulation* (ETSI TS 136 211 V15.7.0, 2019), Section 4.1 and Table 6.2.3-1. https://www.etsi.org/deliver/etsi_TS/136200_136299/136211/15.07.00_60/ts_136211v150700p.pdf
- 3GPP TS 36.213, *E-UTRA; Physical layer procedures* (ETSI TS 136 213 V15.13.0, 2021), Section 7.2.3, Table 7.2.3-1. https://etsi.org/deliver/etsi_TS/136200_136299/136213/15.13.00_60/ts_136213v151300p.pdf
- 3GPP TR 36.814 V9.2.0 (2017-03), *Further advancements for E-UTRA physical layer aspects*, Annex A.2.1.1, Table A.2.1.1-2. https://www.3gpp.org/ftp/Specs/archive/36_series/36.814/36814-920.zip
- J. A. de Carvalho, J. V. Saraiva, F. R. M. Lima, T. F. Maciel and F. R. P. Cavalcanti, "Resource Allocation for OFDMA Systems and Energy Harvesting Communications in Multi-User Offline Scenarios", XXXV SBrT, 2017, pp. 323–327. https://biblioteca.sbrt.org.br/articlefile/868.pdf
- C. K. Ho and R. Zhang, "Optimal energy allocation for wireless communications with energy harvesting constraints", *IEEE Trans. Signal Process.* 60(9), 2012, pp. 4808–4818. doi:10.1109/TSP.2012.2199984
- IBM, *IBM ILOG CPLEX Optimization Studio 22.1, CPLEX parameters: deterministic time limit*. https://www.ibm.com/docs/en/SSSA5P_22.1.2/ilog.odms.cplex.help/CPLEX/Parameters/topics/DetTiLim.html
- IBM, *IBM ILOG CPLEX Optimization Studio 22.1, CPLEX parameters: parallel mode switch*. https://www.ibm.com/docs/en/SSSA5P_22.1.1/ilog.odms.cplex.help/CPLEX/Parameters/topics/ParallelMode.html
- J. C. Ikuno, M. Wrulich and M. Rupp, "System level simulation of LTE networks", IEEE VTC 2010-Spring. doi:10.1109/VETECS.2010.5494007
- M.-L. Ku, W. Li, Y. Chen and K. J. R. Liu, "Advances in energy harvesting communications: Past, present, and future challenges", *IEEE Commun. Surveys Tuts.* 18(2), 2016, pp. 1384–1412. doi:10.1109/COMST.2015.2497324
- M. Lave and J. Kleissl, "Solar variability of four sites across the state of Colorado", *Renewable Energy* 35(12), 2010, pp. 2867–2873. doi:10.1016/j.renene.2010.05.013
- M. Lave, J. Kleissl and E. Arias-Castro, "High-frequency irradiance fluctuations and geographic smoothing", *Solar Energy* 86(8), 2012, pp. 2190–2199. doi:10.1016/j.solener.2011.06.031
- J. D. C. Little, "A proof for the queuing formula: L = λW", *Operations Research* 9(3), 1961, pp. 383–387. doi:10.1287/opre.9.3.383
- C. Mehlführer, M. Wrulich, J. C. Ikuno, D. Bosanska and M. Rupp, "Simulating the Long Term Evolution physical layer", EUSIPCO 2009, pp. 1471–1478. https://new.eurasip.org/Proceedings/Eusipco/Eusipco2009/contents/papers/1569184698.pdf
- O. Ozel, K. Tutuncuoglu, J. Yang, S. Ulukus and A. Yener, "Transmission with energy harvesting nodes in fading wireless channels: Optimal policies", *IEEE J. Sel. Areas Commun.* 29(8), 2011, pp. 1732–1743. doi:10.1109/JSAC.2011.110921
- D. Tse and P. Viswanath, *Fundamentals of Wireless Communication*, Cambridge University Press, 2005. ISBN 978-0-521-84527-4
- K. Tutuncuoglu and A. Yener, "Optimum transmission policies for battery limited energy harvesting nodes", *IEEE Trans. Wireless Commun.* 11(3), 2012. https://arxiv.org/abs/1010.6280
- S. Ulukus et al., "Energy harvesting wireless communications: A review of recent advances", *IEEE J. Sel. Areas Commun.* 33(3), 2015, pp. 360–381. doi:10.1109/JSAC.2015.2391531
- C. Y. Wong, R. S. Cheng, K. B. Letaief and R. D. Murch, "Multiuser OFDM with adaptive subcarrier, bit, and power allocation", *IEEE J. Sel. Areas Commun.* 17(10), 1999, pp. 1747–1758. doi:10.1109/49.793310
- Document A (supervisor's formulation), `proposta_redes_moveis.pdf`, Sections 2–9, Tables 2–3, Eq. (40).

The base article's PDF could not be downloaded in the development sandbox. Its equations, constants and figure axes were read through a text extraction and checked against Document A. Eq. (1) of the article is p = σ²γ_m/α, as in Document A, with no root.

# Experiment 12 — Reliability of federated nonlinear traffic forecasts

Generator gamma: 0.90, fixed. Dataset seeds: [7, 42, 123, 202, 777].
Validation targets: 6,750 per seed; no test-set evaluation.
Flower: 30-round, shared FedAvg MLP/Ridge as previously audited.
Statistical comparators: user-specific fitted INGARCH; oracle is non-operational.

## Paired validation MAE differences
              model                      comparator  n_seeds  mean_delta_mae  sample_sd_delta  mean_reference_mae  relative_difference_pct  ci95_lower  ci95_upper  upper95_one_sided  flower_better_seeds
  Flower FedAvg Mlp ingarch_nonlinear_fitted_median        5         0.08477          0.01591             1.46729                  5.77735     0.06502     0.10452            0.09993                    0
  Flower FedAvg Mlp    ingarch_linear_fitted_median        5         0.07342          0.01575             1.47864                  4.96553     0.05386     0.09298            0.08844                    0
  Flower FedAvg Mlp  oracle_known_parameters_median        5         0.08717          0.01619             1.46489                  5.95065     0.06707     0.10727            0.10260                    0
Flower FedAvg Ridge ingarch_nonlinear_fitted_median        5         0.10382          0.00919             1.46729                  7.07579     0.09242     0.11523            0.11258                    0
Flower FedAvg Ridge    ingarch_linear_fitted_median        5         0.09247          0.00663             1.47864                  6.25401     0.08425     0.10070            0.09879                    0
Flower FedAvg Ridge  oracle_known_parameters_median        5         0.10622          0.00973             1.46489                  7.25121     0.09415     0.11830            0.11549                    0

## Preliminary MLP versus fitted nonlinear INGARCH
Mean difference: 0.08477 packets.
Two-sided 95% t interval: [0.06502, 0.10452].
One-sided 95% upper bound: 0.09993.
Flower had lower MAE in 0/5 seeds.

## Interpretation and limits
- The MLP did not match or outperform the fitted nonlinear INGARCH in these five synthetic seeds.
- A small difference in mean MAE does not by itself establish operational reliability.
- No practically justified, prospectively fixed non-inferiority margin is available.
- The illustrative margins are exploratory; no confirmatory non-inferiority claim is made.
- Five synthetic seeds provide a limited basis for uncertainty estimation.
- The comparator has user-specific fits; Flower has shared global parameters.
- The held-out test split was not used.
- Flower per-TTI predictions are not available; user-level and tail-error comparisons between Flower and INGARCH cannot yet be made.

## Recommended next decisions
1. Ask the supervisor to justify an acceptable excess MAE for the application, independently of these results.
2. If required, export final Flower checkpoint predictions under the exact validation protocol.
3. Preserve the test split for the final, pre-specified analysis.
4. Once this fixed-gamma baseline is documented, investigate fixed-gamma sensitivity and then gradual or abrupt parameter drift.
# Experiment 15A — Abrupt nonlinearity change; frozen models

Seeds: [7, 42, 123, 202, 777]; train gamma=0; abrupt gamma=1 from TTI 3876.
Control: matched stationary gamma=0 series; TTI >= 4251 not evaluated.
No Flower training, no INGARCH refits, and no adaptive learning in this phase.

## Post-change paired penalties, by seed-level inference
                     model  n_seeds  mean_post_change_penalty  ci95_lower  ci95_upper
  Flower FedAvg MLP_frozen        5                   0.04113    -0.01246     0.09471
Flower FedAvg RIDGE_frozen        5                   0.06501     0.01480     0.11521
     INGARCH_linear_frozen        5                   0.04889     0.00977     0.08801
  INGARCH_nonlinear_frozen        5                   0.04681     0.00961     0.08402
    oracle_known_intensity        5                  -0.01724    -0.05889     0.02440
               persistence        5                  -0.16166    -0.19394    -0.12938

## Response around the change (window 3 is split at the actual jump)
                                                 mean      std  count
period            model                                              
immediate_post_75 Flower FedAvg MLP_frozen    0.04622  0.06632      5
                  Flower FedAvg RIDGE_frozen  0.06726  0.07998      5
                  INGARCH_linear_frozen       0.05926  0.06851      5
                  INGARCH_nonlinear_frozen    0.05837  0.06612      5
                  oracle_known_intensity     -0.00089  0.04825      5
                  persistence                -0.12415  0.06510      5
later_post_300    Flower FedAvg MLP_frozen    0.03985  0.05273      5
                  Flower FedAvg RIDGE_frozen  0.06444  0.04906      5
                  INGARCH_linear_frozen       0.04630  0.03404      5
                  INGARCH_nonlinear_frozen    0.04393  0.03365      5
                  oracle_known_intensity     -0.02133  0.03690      5
                  persistence                -0.17104  0.02427      5
pre_change        Flower FedAvg MLP_frozen    0.00000  0.00000      5
                  Flower FedAvg RIDGE_frozen  0.00000  0.00000      5
                  INGARCH_linear_frozen       0.00000  0.00000      5
                  INGARCH_nonlinear_frozen    0.00000  0.00000      5
                  oracle_known_intensity      0.00000  0.00000      5
                  persistence                 0.00000  0.00000      5

## Caveats
- Pilot with one seed cannot support cross-seed intervals.
- True gamma/intensity are excluded from operational predictor inputs.
- Changing gamma also changes variance and potentially dependence.
- Post-change trajectories diverge even under matched RNG initialisation.
- Phase B, with actual Flower updates, is not part of this notebook.

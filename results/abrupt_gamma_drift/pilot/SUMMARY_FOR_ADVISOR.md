# Experiment 15A — Abrupt nonlinearity change; frozen models

Seeds: [42]; train gamma=0; abrupt gamma=1 from TTI 3876.
Control: matched stationary gamma=0 series; TTI >= 4251 not evaluated.
No Flower training, no INGARCH refits, and no adaptive learning in this phase.

## Post-change paired penalties, by seed-level inference
                     model  n_seeds  mean_post_change_penalty  ci95_lower  ci95_upper
  Flower FedAvg MLP_frozen        1                   0.07141         NaN         NaN
Flower FedAvg RIDGE_frozen        1                   0.08296         NaN         NaN
     INGARCH_linear_frozen        1                   0.05126         NaN         NaN
  INGARCH_nonlinear_frozen        1                   0.05185         NaN         NaN
    oracle_known_intensity        1                  -0.02933         NaN         NaN
               persistence        1                  -0.17274         NaN         NaN

## Response around the change (window 3 is split at the actual jump)
                                                 mean  std  count
period            model                                          
immediate_post_75 Flower FedAvg MLP_frozen    0.00444  NaN      1
                  Flower FedAvg RIDGE_frozen  0.02815  NaN      1
                  INGARCH_linear_frozen      -0.00593  NaN      1
                  INGARCH_nonlinear_frozen   -0.00593  NaN      1
                  oracle_known_intensity     -0.06222  NaN      1
                  persistence                -0.17926  NaN      1
later_post_300    Flower FedAvg MLP_frozen    0.08815  NaN      1
                  Flower FedAvg RIDGE_frozen  0.09667  NaN      1
                  INGARCH_linear_frozen       0.06556  NaN      1
                  INGARCH_nonlinear_frozen    0.06630  NaN      1
                  oracle_known_intensity     -0.02111  NaN      1
                  persistence                -0.17111  NaN      1
pre_change        Flower FedAvg MLP_frozen    0.00000  NaN      1
                  Flower FedAvg RIDGE_frozen  0.00000  NaN      1
                  INGARCH_linear_frozen       0.00000  NaN      1
                  INGARCH_nonlinear_frozen    0.00000  NaN      1
                  oracle_known_intensity      0.00000  NaN      1
                  persistence                 0.00000  NaN      1

## Caveats
- Pilot with one seed cannot support cross-seed intervals.
- True gamma/intensity are excluded from operational predictor inputs.
- Changing gamma also changes variance and potentially dependence.
- Post-change trajectories diverge even under matched RNG initialisation.
- Phase B, with actual Flower updates, is not part of this notebook.

# Experiment 16 — Stationary updated control

Mode: full, seeds: [7, 42, 123, 202, 777]

## Extra update benefit under abrupt change (TTIs 3951–4250)
model  n_seeds  mean_extra_benefit  ci95_lower  ci95_upper  seeds_positive  mean_gain_abrupt  mean_gain_stationary
  mlp        5            0.023778    0.005762    0.041794               5          0.026148              0.002370
ridge        5            0.003926   -0.003711    0.011563               3          0.003037             -0.000889

Extra benefit = G_abrupt − G_stationary;
G = MAE(frozen) − MAE(updated).
Positive values favour additional updating benefit in the abrupt trajectory.

## Important interpretation
The initial checkpoints and the first two Flower updates are identical by design.
The new control uses only stationary observations for its updates after windows 3 and 4.
Paired CI calculations use seeds, not TTIs, as independent replicates.
The test split was not used.

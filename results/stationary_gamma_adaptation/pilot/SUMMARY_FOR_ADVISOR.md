# Experiment 16 — Stationary updated control

Mode: pilot, seeds: [42]

## Extra update benefit under abrupt change (TTIs 3951–4250)
model  n_seeds  mean_extra_benefit  ci95_lower  ci95_upper  seeds_positive  mean_gain_abrupt  mean_gain_stationary
  mlp        1            0.048519         NaN         NaN               1          0.048148             -0.000370
ridge        1            0.011852         NaN         NaN               1          0.006296             -0.005556

Extra benefit = G_abrupt − G_stationary;
G = MAE(frozen) − MAE(updated).
Positive values favour additional updating benefit in the abrupt trajectory.

## Important interpretation
The initial checkpoints and the first two Flower updates are identical by design.
The new control uses only stationary observations for its updates after windows 3 and 4.
Paired CI calculations use seeds, not TTIs, as independent replicates.
The test split was not used.

# Experiment 14b — Gradual gamma drift with actual Flower adaptation

Seeds: 7, 42, 123, 202, 777; final evaluation window: 5.
Actual Flower FedAvg updates: 4 per seed and architecture, with 5 rounds each.
No future-window labels were used in an earlier model update. The original test partition remains reserved.

## Results by window
model  window  n_seeds  mae_adaptive  mae_frozen     gain  gain_sd  oracle_mae
  mlp       1        5       1.60504     1.60504  0.00000  0.00000     1.47170
  mlp       2        5       1.58400     1.57615 -0.00785  0.01817     1.46326
  mlp       3        5       1.59067     1.60370  0.01304  0.01707     1.46193
  mlp       4        5       1.60281     1.61837  0.01556  0.01144     1.46267
  mlp       5        5       1.56993     1.60963  0.03970  0.01991     1.44119
ridge       1        5       1.60222     1.60222  0.00000  0.00000     1.47170
ridge       2        5       1.58711     1.58459 -0.00252  0.01027     1.46326
ridge       3        5       1.60533     1.60415 -0.00119  0.00587     1.46193
ridge       4        5       1.61926     1.62059  0.00133  0.00341     1.46267
ridge       5        5       1.61748     1.62104  0.00356  0.00596     1.44119

## Independent-seed uncertainty (pilot descriptive only)
model  seeds  mean_gain  ci95_lower  ci95_upper  seeds_improved
  mlp      5    0.01511    -0.00077     0.03099               4
ridge      5    0.00030    -0.00416     0.00475               4

## Important limitations
- This experiment tests periodic retraining in simulation, not on-air network performance.
- Update budgets are fixed at five rounds, three local epochs; no claimed optimum.
- Real Flower ClientApp/ServerApp run under a separate staged project; no manual FedAvg.
- Comparing with an oracle is non-operational and does not validate privacy.
- Test data were not used.

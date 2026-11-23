# Experiment 14b — Gradual gamma drift with actual Flower adaptation

Seeds: 42; final evaluation window: 2.
Actual Flower FedAvg updates: 1 per seed and architecture, with 5 rounds each.
No future-window labels were used in an earlier model update. The original test partition remains reserved.

## Results by window
model  window  n_seeds  mae_adaptive  mae_frozen     gain  gain_sd  oracle_mae
  mlp       1        1       1.61407     1.61407  0.00000      NaN     1.49037
  mlp       2        1       1.57926     1.54519 -0.03407      NaN     1.47185
ridge       1        1       1.60593     1.60593  0.00000      NaN     1.49037
ridge       2        1       1.58519     1.56815 -0.01704      NaN     1.47185

## Independent-seed uncertainty (pilot descriptive only)
model  seeds  mean_gain  ci95_lower  ci95_upper  seeds_improved
  mlp      1   -0.03407         NaN         NaN               0
ridge      1   -0.01704         NaN         NaN               0

## Important limitations
- This experiment tests periodic retraining in simulation, not on-air network performance.
- Update budgets are fixed at five rounds, three local epochs; no claimed optimum.
- Real Flower ClientApp/ServerApp run under a separate staged project; no manual FedAvg.
- Comparing with an oracle is non-operational and does not validate privacy.
- Test data were not used.

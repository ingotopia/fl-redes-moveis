# Experiment 15B — Abrupt gamma change with real Flower adaptation

Mode: full; seed(s): [7, 42, 123, 202, 777];
Jump at target TTI 3876; next full post-jump window begins at 3951.
Predict first, update after each completed 150-TTI window; five FedAvg rounds per update.
## Event-time MAE gains (per independent seed)
model  n_seeds  mean_gain  ci95_lower  ci95_upper  seeds_improved
  mlp        5    0.02615     0.00912     0.04318               5
ridge        5    0.00304     0.00033     0.00575               5

## Within-seed period comparison
                         MAE_adaptive  MAE_frozen     gain
model period                                              
mlp   immediate_post_75       1.60415     1.61956  0.01541
      later_post_300          1.60222     1.62837  0.02615
      pre_change              1.59390     1.59644  0.00255
ridge immediate_post_75       1.61570     1.62104  0.00533
      later_post_300          1.63837     1.64141  0.00304
      pre_change              1.59099     1.58803 -0.00296
 
## Limitations
- Pilot intervals are undefined: only one independent seed.
- The MLP and Ridge use the same fixed update budget (5 rounds; 3 local epochs).
- No adapted stationary control was trained; benefits are within the abrupt scenario.
- No true gamma or intensity is provided to operational models. Test split is reserved.

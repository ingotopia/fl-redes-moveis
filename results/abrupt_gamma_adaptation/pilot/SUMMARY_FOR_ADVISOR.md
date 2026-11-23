# Experiment 15B — Abrupt gamma change with real Flower adaptation

Mode: pilot; seed(s): [42];
Jump at target TTI 3876; next full post-jump window begins at 3951.
Predict first, update after each completed 150-TTI window; five FedAvg rounds per update.
## Event-time MAE gains (per independent seed)
model  n_seeds  mean_gain  ci95_lower  ci95_upper  seeds_improved
  mlp        1    0.04815         NaN         NaN               1
ridge        1    0.00630         NaN         NaN               1

## Within-seed period comparison
                         MAE_adaptive  MAE_frozen     gain
model period                                              
mlp   immediate_post_75       1.55407     1.57037  0.01630
      later_post_300          1.63741     1.68556  0.04815
      pre_change              1.57215     1.57837  0.00622
ridge immediate_post_75       1.56148     1.56148  0.00000
      later_post_300          1.67593     1.68222  0.00630
      pre_change              1.56800     1.55822 -0.00978
 
## Limitations
- Pilot intervals are undefined: only one independent seed.
- The MLP and Ridge use the same fixed update budget (5 rounds; 3 local epochs).
- No adapted stationary control was trained; benefits are within the abrupt scenario.
- No true gamma or intensity is provided to operational models. Test split is reserved.

# Experiment 14 — Phase A: frozen Flower models under gradual γ drift

Seed(s): 42; scenario: training γ=0, validation gradual 0→1; test unused.
No new Flower training; original Flower checkpoint MAE audited against Experiment 13.

## Global MAE by model and scenario
                                          mean  std
mode       model                                   
gradual    Flower FedAvg MLP_frozen    1.59585  NaN
           Flower FedAvg RIDGE_frozen  1.59348  NaN
           INGARCH_linear_frozen       1.47763  NaN
           INGARCH_nonlinear_frozen    1.47985  NaN
           oracle_known_intensity      1.46548  NaN
           persistence                 1.73067  NaN
stationary Flower FedAvg MLP_frozen    1.58474  NaN
           Flower FedAvg RIDGE_frozen  1.56667  NaN
           INGARCH_linear_frozen       1.46533  NaN
           INGARCH_nonlinear_frozen    1.46459  NaN
           oracle_known_intensity      1.46696  NaN
           persistence                 1.79096  NaN

## Paired within-seed MAE drift penalties
                               mean      std  count
model                                              
Flower FedAvg MLP_frozen    0.01111  0.03097      5
Flower FedAvg RIDGE_frozen  0.02681  0.02478      5
INGARCH_linear_frozen       0.01230  0.02597      5
INGARCH_nonlinear_frozen    0.01526  0.02549      5
oracle_known_intensity     -0.00148  0.03377      5
persistence                -0.06030  0.06118      5

## Caveats
- Phase A tests generalisation of frozen models, not online adaptation.
- Oracle uses the latent true intensity and is non-operational.
- γ changes variance/autocorrelation; none of these experiments isolates pure non-linearity.
- One seed in pilot is insufficient for statistical confidence intervals.
- Test data remain reserved; validation-only findings are exploratory.

## Phase B (not implemented)
Extend the actual Flower ClientApp/ServerApp to support scheduled γ and periodic warm-started rounds,
with matched INGARCH refitting and strict information cutoffs. Do not substitute hand-coded FedAvg.

# Experiment 14 — Phase A: frozen Flower models under gradual γ drift

Seed(s): 7, 42, 123, 202, 777; scenario: training γ=0, validation gradual 0→1; test unused.
No new Flower training; original Flower checkpoint MAE audited against Experiment 13.

## Global MAE by model and scenario
                                          mean      std
mode       model                                       
gradual    Flower FedAvg MLP_frozen    1.60258  0.02852
           Flower FedAvg RIDGE_frozen  1.60652  0.03082
           INGARCH_linear_frozen       1.48196  0.02373
           INGARCH_nonlinear_frozen    1.48196  0.02334
           oracle_known_intensity      1.46015  0.02360
           persistence                 1.71019  0.02165
stationary Flower FedAvg MLP_frozen    1.59096  0.02926
           Flower FedAvg RIDGE_frozen  1.58018  0.03704
           INGARCH_linear_frozen       1.46637  0.03058
           INGARCH_nonlinear_frozen    1.46637  0.03054
           oracle_known_intensity      1.46637  0.03133
           persistence                 1.79274  0.02005

## Paired within-seed MAE drift penalties
                               mean      std  count
model                                              
Flower FedAvg MLP_frozen    0.01161  0.04502     25
Flower FedAvg RIDGE_frozen  0.02634  0.04562     25
INGARCH_linear_frozen       0.01559  0.04064     25
INGARCH_nonlinear_frozen    0.01559  0.04050     25
oracle_known_intensity     -0.00622  0.03233     25
persistence                -0.08255  0.06941     25

## Caveats
- Phase A tests generalisation of frozen models, not online adaptation.
- Oracle uses the latent true intensity and is non-operational.
- γ changes variance/autocorrelation; none of these experiments isolates pure non-linearity.
- One seed in pilot is insufficient for statistical confidence intervals.
- Test data remain reserved; validation-only findings are exploratory.

## Phase B (not implemented)
Extend the actual Flower ClientApp/ServerApp to support scheduled γ and periodic warm-started rounds,
with matched INGARCH refitting and strict information cutoffs. Do not substitute hand-coded FedAvg.

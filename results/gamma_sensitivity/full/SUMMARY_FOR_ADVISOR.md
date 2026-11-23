# Experiment 13 — Fixed-γ sensitivity

Status: FULL / five dataset seeds
Fixed gamma values: [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
Seeds: [7, 42, 123, 202, 777]
Three base stations; three users per station; 30 Flower rounds; three local epochs.
6,750 chronological validation targets per seed and gamma; test targets untouched.
Nonlinear INGARCH is fitted per user using training data, including fitted gamma.
Flower Ridge and MLP share global FedAvg models, not individual per-user models.
Source runs and reuse provenance are recorded in flower_run_registry.csv.

## Flower vs fitted nonlinear INGARCH (positive = Flower has higher MAE)
 gamma               model                      comparator  n_seeds  mean_delta_MAE  sample_sd_delta  mean_reference_MAE  relative_difference_pct  ci95_lower  ci95_upper  upper95_one_sided  flower_better_seeds
   0.0   Flower FedAvg Mlp ingarch_nonlinear_fitted_median        5        0.124593         0.011500            1.466370                 8.496666    0.110314    0.138872           0.135556                    0
   0.0 Flower FedAvg Ridge ingarch_nonlinear_fitted_median        5        0.113807         0.016308            1.466370                 7.761164    0.093558    0.134057           0.129356                    0
   0.1   Flower FedAvg Mlp ingarch_nonlinear_fitted_median        5        0.119822         0.006925            1.467437                 8.165408    0.111224    0.128420           0.126424                    0
   0.1 Flower FedAvg Ridge ingarch_nonlinear_fitted_median        5        0.110459         0.009559            1.467437                 7.527359    0.098590    0.122328           0.119573                    0
   0.2   Flower FedAvg Mlp ingarch_nonlinear_fitted_median        5        0.112089         0.008964            1.466104                 7.645359    0.100958    0.123219           0.120635                    0
   0.2 Flower FedAvg Ridge ingarch_nonlinear_fitted_median        5        0.108859         0.011982            1.466104                 7.425072    0.093981    0.123737           0.120283                    0
   0.3   Flower FedAvg Mlp ingarch_nonlinear_fitted_median        5        0.109778         0.010903            1.468889                 7.473525    0.096240    0.123316           0.120173                    0
   0.3 Flower FedAvg Ridge ingarch_nonlinear_fitted_median        5        0.106489         0.010398            1.468889                 7.249622    0.093579    0.119399           0.116402                    0
   0.4   Flower FedAvg Mlp ingarch_nonlinear_fitted_median        5        0.109422         0.011041            1.467200                 7.457894    0.095713    0.123132           0.119949                    0
   0.4 Flower FedAvg Ridge ingarch_nonlinear_fitted_median        5        0.105363         0.013011            1.467200                 7.181227    0.089208    0.121518           0.117767                    0
   0.5   Flower FedAvg Mlp ingarch_nonlinear_fitted_median        5        0.101363         0.011815            1.473185                 6.880531    0.086692    0.116034           0.112628                    0
   0.5 Flower FedAvg Ridge ingarch_nonlinear_fitted_median        5        0.106074         0.016820            1.473185                 7.200322    0.085189    0.126959           0.122110                    0
   0.6   Flower FedAvg Mlp ingarch_nonlinear_fitted_median        5        0.095348         0.011343            1.471111                 6.481370    0.081264    0.109432           0.106162                    0
   0.6 Flower FedAvg Ridge ingarch_nonlinear_fitted_median        5        0.104444         0.014173            1.471111                 7.099698    0.086846    0.122043           0.117957                    0
   0.7   Flower FedAvg Mlp ingarch_nonlinear_fitted_median        5        0.093600         0.016773            1.466459                 6.382721    0.072773    0.114427           0.109592                    0
   0.7 Flower FedAvg Ridge ingarch_nonlinear_fitted_median        5        0.102933         0.018404            1.466459                 7.019174    0.080082    0.125785           0.120479                    0
   0.8   Flower FedAvg Mlp ingarch_nonlinear_fitted_median        5        0.088207         0.018044            1.458844                 6.046389    0.065803    0.110612           0.105410                    0
   0.8 Flower FedAvg Ridge ingarch_nonlinear_fitted_median        5        0.101541         0.013393            1.458844                 6.960354    0.084911    0.118170           0.114309                    0
   0.9   Flower FedAvg Mlp ingarch_nonlinear_fitted_median        5        0.084770         0.015906            1.467289                 5.777347    0.065021    0.104520           0.099935                    0
   0.9 Flower FedAvg Ridge ingarch_nonlinear_fitted_median        5        0.103822         0.009187            1.467289                 7.075786    0.092416    0.115229           0.112581                    0
   1.0   Flower FedAvg Mlp ingarch_nonlinear_fitted_median        5        0.082904         0.006458            1.458430                 5.684450    0.074885    0.090923           0.089061                    0
   1.0 Flower FedAvg Ridge ingarch_nonlinear_fitted_median        5        0.108504         0.011099            1.458430                 7.439763    0.094723    0.122284           0.119085                    0

## Statistical observations
- Differences are paired by synthetic dataset seed at each fixed gamma.
- No formal non-inferiority claim is made: any acceptable error margin needs independent justification.
- Model error trends can be confounded with gamma-driven dispersion or autocorrelation shifts.
- Oracle knows hidden generator intensity and is not an operational competitor.
- No time-varying gamma is studied in this notebook.
- Final test data remain reserved.
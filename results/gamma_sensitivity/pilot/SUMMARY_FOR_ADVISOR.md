# Experiment 13 — Fixed-γ sensitivity

Status: PILOT / single seed, not for inference
Fixed gamma values: [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
Seeds: [42]
Three base stations; three users per station; 30 Flower rounds; three local epochs.
6,750 chronological validation targets per seed and gamma; test targets untouched.
Nonlinear INGARCH is fitted per user using training data, including fitted gamma.
Flower Ridge and MLP share global FedAvg models, not individual per-user models.
Source runs and reuse provenance are recorded in flower_run_registry.csv.

## Flower vs fitted nonlinear INGARCH (positive = Flower has higher MAE)
 gamma               model                      comparator  n_seeds  mean_delta_MAE  sample_sd_delta  mean_reference_MAE  relative_difference_pct  ci95_lower  ci95_upper  upper95_one_sided  flower_better_seeds
   0.0   Flower FedAvg Mlp ingarch_nonlinear_fitted_median        1        0.120148              NaN            1.464593                 8.203520         NaN         NaN                NaN                    0
   0.0 Flower FedAvg Ridge ingarch_nonlinear_fitted_median        1        0.102074              NaN            1.464593                 6.969452         NaN         NaN                NaN                    0
   0.1   Flower FedAvg Mlp ingarch_nonlinear_fitted_median        1        0.111407              NaN            1.477778                 7.538847         NaN         NaN                NaN                    0
   0.1 Flower FedAvg Ridge ingarch_nonlinear_fitted_median        1        0.099259              NaN            1.477778                 6.716792         NaN         NaN                NaN                    0
   0.2   Flower FedAvg Mlp ingarch_nonlinear_fitted_median        1        0.097185              NaN            1.473185                 6.596943         NaN         NaN                NaN                    0
   0.2 Flower FedAvg Ridge ingarch_nonlinear_fitted_median        1        0.094074              NaN            1.473185                 6.385760         NaN         NaN                NaN                    0
   0.3   Flower FedAvg Mlp ingarch_nonlinear_fitted_median        1        0.094519              NaN            1.470963                 6.425622         NaN         NaN                NaN                    0
   0.3 Flower FedAvg Ridge ingarch_nonlinear_fitted_median        1        0.092444              NaN            1.470963                 6.284621         NaN         NaN                NaN                    0
   0.4   Flower FedAvg Mlp ingarch_nonlinear_fitted_median        1        0.097481              NaN            1.471407                 6.625050         NaN         NaN                NaN                    0
   0.4 Flower FedAvg Ridge ingarch_nonlinear_fitted_median        1        0.096444              NaN            1.471407                 6.554571         NaN         NaN                NaN                    0
   0.5   Flower FedAvg Mlp ingarch_nonlinear_fitted_median        1        0.083259              NaN            1.493778                 5.573738         NaN         NaN                NaN                    0
   0.5 Flower FedAvg Ridge ingarch_nonlinear_fitted_median        1        0.083556              NaN            1.493778                 5.593573         NaN         NaN                NaN                    0
   0.6   Flower FedAvg Mlp ingarch_nonlinear_fitted_median        1        0.087852              NaN            1.483111                 5.923484         NaN         NaN                NaN                    0
   0.6 Flower FedAvg Ridge ingarch_nonlinear_fitted_median        1        0.093481              NaN            1.483111                 6.303067         NaN         NaN                NaN                    0
   0.7   Flower FedAvg Mlp ingarch_nonlinear_fitted_median        1        0.076741              NaN            1.472000                 5.213366         NaN         NaN                NaN                    0
   0.7 Flower FedAvg Ridge ingarch_nonlinear_fitted_median        1        0.080444              NaN            1.472000                 5.464976         NaN         NaN                NaN                    0
   0.8   Flower FedAvg Mlp ingarch_nonlinear_fitted_median        1        0.068296              NaN            1.470519                 4.644368         NaN         NaN                NaN                    0
   0.8 Flower FedAvg Ridge ingarch_nonlinear_fitted_median        1        0.090222              NaN            1.470519                 6.135402         NaN         NaN                NaN                    0
   0.9   Flower FedAvg Mlp ingarch_nonlinear_fitted_median        1        0.065481              NaN            1.474074                 4.442211         NaN         NaN                NaN                    0
   0.9 Flower FedAvg Ridge ingarch_nonlinear_fitted_median        1        0.096889              NaN            1.474074                 6.572864         NaN         NaN                NaN                    0
   1.0   Flower FedAvg Mlp ingarch_nonlinear_fitted_median        1        0.080000              NaN            1.457481                 5.488921         NaN         NaN                NaN                    0
   1.0 Flower FedAvg Ridge ingarch_nonlinear_fitted_median        1        0.097778              NaN            1.457481                 6.708681         NaN         NaN                NaN                    0

## Statistical observations
- Differences are paired by synthetic dataset seed at each fixed gamma.
- No formal non-inferiority claim is made: any acceptable error margin needs independent justification.
- Model error trends can be confounded with gamma-driven dispersion or autocorrelation shifts.
- Oracle knows hidden generator intensity and is not an operational competitor.
- No time-varying gamma is studied in this notebook.
- Final test data remain reserved.
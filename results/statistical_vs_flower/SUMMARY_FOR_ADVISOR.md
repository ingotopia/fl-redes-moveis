# Experiment 11 — Statistical predictors versus Flower

Datasets: synthetic; seeds: [7, 42, 123, 202, 777]; gamma of nonlinear generator: 0.9.
Each scenario/seed uses 6750 chronological validation targets.
All statistical fits use per-user training data only.
Flower metrics are imported from 30-round completed runs in Experiment 10.

## Nonlinear scenario summary (MAE and RMSE; 5 seed(s))
 scenario                           model      source  mae_mean  mae_sd  rmse_mean  rmse_sd  n_seeds
nonlinear  oracle_known_parameters_median statistical   1.46489 0.01894    2.00516  0.02370        5
nonlinear ingarch_nonlinear_fitted_median statistical   1.46729 0.01799    2.00721  0.02094        5
nonlinear  ingarch_nonlinear_fitted_round statistical   1.47230 0.01495    1.99813  0.01825        5
nonlinear    ingarch_linear_fitted_median statistical   1.47864 0.01711    2.02699  0.02312        5
nonlinear     ingarch_linear_fitted_round statistical   1.48521 0.02038    2.01842  0.02543        5
nonlinear               Flower FedAvg Mlp      Flower   1.55206 0.01035    2.08365  0.02903        5
nonlinear             Flower FedAvg Ridge      Flower   1.57111 0.01506    2.11987  0.02516        5
nonlinear                     persistence statistical   1.65861 0.01365    2.24221  0.02036        5
nonlinear                 historical_mean statistical   1.91108 0.04266    2.64529  0.05191        5

## Paired difference summary (Flower MAE minus comparator MAE)
              model                      comparator  mean_delta  sd_delta  seeds  n_ml_better
  Flower FedAvg Mlp    ingarch_linear_fitted_median     0.07342   0.01575      5            0
  Flower FedAvg Mlp ingarch_nonlinear_fitted_median     0.08477   0.01591      5            0
  Flower FedAvg Mlp  oracle_known_parameters_median     0.08717   0.01619      5            0
Flower FedAvg Ridge    ingarch_linear_fitted_median     0.09247   0.00663      5            0
Flower FedAvg Ridge ingarch_nonlinear_fitted_median     0.10382   0.00919      5            0
Flower FedAvg Ridge  oracle_known_parameters_median     0.10622   0.00973      5            0

## Important interpretation notes
- Oracle has the generator’s true latent intensity and is not operational.
- Linear and nonlinear INGARCH are fitted separately per user; FedAvg models are global.
- Integer Poisson conditional medians are the primary MAE comparison; rounded means are also exported.
- Nonlinear fitted model estimates gamma from training; gamma=0.90 is not fixed in the fit.
- Dataset seeds are synthetic draws, not real mobile-network deployments.
- Nonlinearity is confounded with changes in variance and autocorrelation.
- Test targets are reserved for a later final evaluation.
- Flower results are loaded from existing CSVs, not rerun or recomputed from saved checkpoints.
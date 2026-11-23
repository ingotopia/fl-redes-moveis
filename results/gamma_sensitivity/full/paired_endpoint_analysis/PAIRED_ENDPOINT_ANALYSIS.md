# Experiment 13 — Paired endpoint gap-change analysis

Exploratory validation analysis using five synthetic dataset seeds (7, 42, 123, 202, 777).
No retraining, no INGARCH re-fitting, and no test-set evaluation.

## Primary outcome
The contrast is D_s = [MLP minus fitted nonlinear INGARCH MAE at γ=1] minus [MLP minus fitted nonlinear INGARCH MAE at γ=0], calculated within each seed.
Mean gap at γ=0: 0.124593 packets.
Mean gap at γ=1: 0.082904 packets.
Mean paired change: -0.041689 packets 
Relative change in the gap: -33.46%.
Two-sided 95% t interval for the paired change: [-0.053878, -0.029500] packets.
Seeds with a reduction: 5/5.

## Secondary comparison with Ridge
Mean paired Ridge gap change: -0.005304 packets.
MLP minus Ridge mean gap-change contrast: -0.036385 packets.
Two-sided 95% t interval of the MLP–Ridge change contrast: [-0.048337, -0.024434].

## Limitations
- These endpoint comparisons were selected after inspecting the 11-γ curves; p-values are exploratory.
- The seed, not the validation observation, is the unit of replication (n=5).
- Pairing uses the same random seeds across different generated datasets, not the same observed series.
- A t interval assumes independent seed-level changes and is approximate at n=5.
- The optional sign-flip test assumes sign symmetry under the null.
- Variance, autocorrelation and dispersion also change with γ; causation cannot be assigned solely to nonlinearity.
- Each γ setting involves a separately trained model; no within-series γ adaptation was studied.
- No pre-specified operational non-inferiority margin or deployment claim is established.
- Final test data remain untouched.

## Files
- paired_endpoint_changes_by_seed.csv
- paired_endpoint_change_summary.csv
- model_endpoint_mae_changes.csv
- mlp_paired_endpoint_gaps.png

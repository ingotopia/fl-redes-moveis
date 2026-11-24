# Figures

Figures redrawn from stored results with the shared style of
`fl_downlink/plotting.py` (Okabe–Ito colours in a validated order, line styles
and markers as redundant encodings, STIX serif fonts, vector PDF plus 300-dpi
PNG). Each figure has a CSV with the plotted values. Regenerate them with:

```bash
python scripts/regenerate_figures.py           # all
python scripts/regenerate_figures.py 06 16     # selected experiments
```

| Folder | Figures | Source |
|---|---|---|
| `01/` | INGARCH counts and intensity; sample autocorrelation | generator re-run with `results/ingarch_validation/configuration.json`, checked against the stored hold-out |
| `05/` | Mean arrivals by station and user | generator (seed 42), training targets only |
| `06/` | MAE by round; bias by station after 30 rounds; MAE versus communication | `results/flower_notebook/` (latest 30-round run per model; bias recomputed from the stored checkpoints) |
| `07/` | FedAvg penalty and station bias by heterogeneity scenario | `results/heterogeneity/statistics/` |
| `10/` | Flower MAE by round (linear vs nonlinear); paired MLP − Ridge by seed | `results/flower_nonlinear/` |
| `11/` | MAE of all predictors, nonlinear scenario | `results/statistical_vs_flower/summary_all_models.csv` |
| `12/` | Gap to the nonlinear INGARCH with 95 % CI | `results/nonlinear_reliability/paired_reliability.csv` |
| `13/` | Gap to INGARCH as a function of γ | `results/gamma_sensitivity/full/paired_summary_by_gamma.csv` |
| `14/`, `14b/` | Frozen MAE by window (gradual); update gain by window | `results/gradual_gamma_drift/full/`, `results/gradual_gamma_adaptation/full/` |
| `15a/`, `15b/` | Frozen penalty by window (abrupt); update gain by window | `results/abrupt_gamma_drift/full/`, `results/abrupt_gamma_adaptation/full/` |
| `16/` | Gains abrupt vs stationary; extra benefit with 95 % CI | `results/stationary_gamma_adaptation/full/` (interval recomputed and checked against the stored summary) |
| `17/` | MAE and RMSE by horizon; forecasts around the abrupt change (seed 42, BS3 user 3); station bias at h = 1 and h = 3 | written by notebook 17 from `results/multi_step_forecasting/` |
| `18/` | Drop rate and delay versus load; per-user drop rate and delay by rule; queues and per-interval flows (seed 42, BS3); rolling-horizon interface check | written by notebook 18 from `results/buffer_simulation/` |
| `19/` | Information and timing at a decision epoch; tail drop and its linearisation | written by notebook 19 |

The figures embedded in the historical notebooks are kept as executed; these
files are the standardised versions for reports and the dissertation.

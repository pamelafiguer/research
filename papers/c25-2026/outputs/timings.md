# Timings — c25-2026-corregido

How long each process takes, and how long to expect. `expected` is the
median of the *fresh* measured runs when there is one, else the a-priori
estimate in `timings.yaml`; the two are never blended. A measurement
goes stale when the stage's key or code changes (`fresh` in the JSON), and
the expectation then falls back to the estimate until a run re-measures it.
`⚠` marks a last run outside its estimate range.

Updated: 2026-11-30T01:59:37+00:00. Full history in `timings.json`.

## full mode

| stage | expected | source | last | median | p90 | n | stale | unit | per unit | vs estimate |
|---|---|---|---|---|---|---|---|---|---|---|
| 01_data_qc | 5.37 | measured | 5.37 | 5.37 | 5.37 | 1 | 0 | — | — | ×0.67 |
| 02_population_rates | 3.1 | measured | 3.1 | 3.1 | 3.1 | 1 | 0 | — | — | ×1.03 |
| 03_descriptives | 1.35 | measured | 1.35 | 1.35 | 1.35 | 1 | 0 | — | — | ×0.68 |
| 04_features_split | 3.22 | measured | 3.22 | 3.22 | 3.22 | 1 | 0 | — | — | ×0.54 |
| 05_cluster_competition | 158.43 | measured | 158.43 | 158.43 | 158.43 | 1 | 0 | configuration | 2 | ×1.44 |
| 06_partition_validation | 753.1 | measured | 753.1 | 753.1 | 753.1 | 1 | 0 | replicate | 0.15 | ×1.16 |
| 07_temporal_stability | 25.75 | measured | 25.75 | 25.75 | 25.75 | 1 | 0 | — | — | ×1.29 |
| 08_recording_intensity | 8.98 | measured | 8.98 | 8.98 | 8.98 | 1 | 0 | — | — | ×1.12 |
| 09_explainability | 27.93 | measured | 27.93 | 27.93 | 27.93 | 1 | 0 | — | — | ×0.8 |
| 10_spatial | 9.75 | measured | 9.75 | 9.75 | 9.75 | 1 | 0 | — | — | ×1.62 |
| 11_equity | 1.86 | measured | 1.86 | 1.86 | 1.86 | 1 | 0 | — | — | ×0.62 |
| 12_forecast_models | 148.12 | measured | 148.12 | 148.12 | 148.12 | 1 | 0 | origin | 15 | ×2.12 |
| 13_forecast_uncertainty | 4.15 | measured | 4.15 | 4.15 | 4.15 | 1 | 0 | — | — | ×2.08 |
| 14_statistical_inference | 52.78 | measured | 52.78 | 52.78 | 52.78 | 1 | 0 | — | — | ×1.76 |
| 15_manuscript_audit | 1.08 | measured | 1.08 | 1.08 | 1.08 | 1 | 0 | — | — | ×1.08 |
| 16_figures | 87.72 | measured | 87.72 | 87.72 | 87.72 | 1 | 0 | figure | 1 | ×3.51 |
| 17_rq_synthesis | 1.64 | measured | 1.64 | 1.64 | 1.64 | 1 | 0 | — | — | ×0.82 |
| 18_trajectory_panel | 4.3 | measured | 4.3 | 4.3 | 4.3 | 1 | 0 | — | — | — |
| 19_similarity_divergence | 1.62 | measured | 1.62 | 1.62 | 1.62 | 1 | 0 | — | — | — |
| 20_divergence_reference | 4.11 | measured | 4.11 | 4.11 | 4.11 | 1 | 0 | — | — | — |
| 21_divergence_forecast | 185.69 | measured | 185.69 | 185.69 | 185.69 | 1 | 0 | — | — | — |
| 22_divergence_sensitivity | 17.66 | measured | 17.66 | 17.66 | 17.66 | 1 | 0 | — | — | — |
| 23_divergence_report | 42.99 | measured | 42.99 | 42.99 | 42.99 | 1 | 0 | — | — | — |
| 24_fs_hierarchy | 1.72 | measured | 1.72 | 1.72 | 1.72 | 1 | 0 | — | — | — |
| 25_fs_base_forecasts | 467.77 | measured | 467.77 | 467.77 | 467.77 | 1 | 0 | — | — | — |
| 26_fs_foundation | 59.29 | measured | 59.29 | 59.29 | 59.29 | 1 | 0 | — | — | — |
| 27_fs_evaluate | 271.9 | measured | 271.9 | 271.9 | 271.9 | 1 | 0 | — | — | — |
| 28_fs_adaptive_calibration | 5.73 | measured | 5.73 | 5.73 | 5.73 | 1 | 0 | — | — | — |
| 29_fs_prospective | 8.45 | measured | 8.45 | 8.45 | 8.45 | 1 | 0 | — | — | — |
| 30_fs_report | 28.69 | measured | 28.69 | 28.69 | 28.69 | 1 | 0 | — | — | — |

## current run

- mode: `full` — 30 of 30 stages closed, started 2026-11-30T01:19:37+00:00


# Timings — c17-2026

How long each process takes, and how long to expect. `expected` is the
median of the *fresh* measured runs when there is one, else the a-priori
estimate in `timings.yaml`; the two are never blended. A measurement
goes stale when the stage's key or code changes (`fresh` in the JSON), and
the expectation then falls back to the estimate until a run re-measures it.
`⚠` marks a last run outside its estimate range.

Updated: 2026-11-21T03:50:33+00:00. Full history in `timings.json`.

## full mode

| stage | expected | source | last | median | p90 | n | stale | unit | per unit | vs estimate |
|---|---|---|---|---|---|---|---|---|---|---|
| 01_data_qc | 3.5 | measured | 3.5 | 3.5 | 3.5 | 1 | 0 | — | — | ×0.7 |
| 02_forecast_windows | 1.66 | measured | 1.66 | 1.66 | 1.66 | 1 | 0 | — | — | ×0.55 |
| 03_training_artifacts | 2.71 | measured | 2.71 ⚠ | 2.71 | 2.71 | 1 | 0 | — | — | ×0.34 |
| 04_operational_audit | 59.41 | measured | 59.41 | 59.41 | 59.41 | 1 | 0 | origin_x_model | 0.3 | ×1.32 |
| 05_trees_benchmark | 698.3 | measured | 698.3 | 698.3 | 698.3 | 1 | 0 | configuration | 100 | ×1.45 |
| 06_ablation_anomaly_tdep | 513.52 | measured | 513.52 | 513.52 | 513.52 | 1 | 0 | configuration | 60 | ×1.03 |
| 07_exogenous_availability | 275.73 | measured | 275.73 | 275.73 | 275.73 | 1 | 0 | configuration | 60 | ×1.15 |
| 08_lstm | 43.2 | measured | 43.2 ⚠ | 43.2 | 43.2 | 1 | 0 | epoch | 12 | ×0.09 |
| 09_tft | 183.76 | measured | 183.76 ⚠ | 183.76 | 183.76 | 1 | 0 | epoch | 55 | ×0.11 |
| 10_leakage_audit_models | 141.03 | measured | 141.03 | 141.03 | 141.03 | 1 | 0 | origin_x_model | 0.4 | ×1.41 |
| 11_evaluation | 3.7 | measured | 3.7 | 3.7 | 3.7 | 1 | 0 | — | — | ×0.25 |
| 12_calibration | 4.48 | measured | 4.48 ⚠ | 4.48 | 4.48 | 1 | 0 | — | — | ×0.15 |
| 13_explainability | 486.09 | measured | 486.09 | 486.09 | 486.09 | 1 | 0 | window | 5 | ×1.62 |
| 14_robustness | 1323.79 | measured | 1323.79 | 1323.79 | 1323.79 | 1 | 0 | seed_run | 400 | ×0.49 |
| 15_statistical_inference | 52.73 | measured | 52.73 | 52.73 | 52.73 | 1 | 0 | bootstrap_job | 1.5 | ×0.59 |
| 16_figures | 51.05 | measured | 51.05 | 51.05 | 51.05 | 1 | 0 | figure | 2 | ×1.28 |
| 17_rq_synthesis | 1.29 | measured | 1.29 | 1.29 | 1.29 | 1 | 0 | — | — | ×0.43 |

## current run

- mode: `full` — 17 of 17 stages closed, started 2026-11-21T02:46:25+00:00


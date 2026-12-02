# c17-2026 · experiments

Reproducible package for *Subseasonal air temperature forecasting in the Central Andes via
thermal anomaly decomposition, gradient boosting, LSTM and a Temporal Fusion Transformer*.

## The research question the pipeline answers

> How much forecast skill over local climatology do gradient-boosting ensembles, an LSTM and a
> Temporal Fusion Transformer provide for hourly air temperature at Huayao (Central Andes) at lead
> times of 1–720 h under a leakage-free operational protocol, and how do this skill and the
> calibration of their prediction intervals vary with lead time?

In plain words: how well can different AI models predict the temperature of every hour of the next
30 days at Huayao, using only what is known when the forecast is made; do they beat the usual
temperature of the place (climatology), and how reliable are their values and ranges as they look
further ahead?

It is split into seven sub-questions (`pipeline.yaml`, `sub_questions`); every stage declares which
ones it serves, and stage 17 writes the answer to each one with its evidence:

| RQ | Sub-question | Evidence (stages) |
|---|---|---|
| RQ0 | Do forecasts use only what is known at the origin t0? | 03, 04, 10 |
| RQ1 | Does the anomaly target (vs absolute TT) change the error? | 06, 15 (factor C); 13 (SHAP) |
| RQ2 | Do T_dep and wind histories add skill? | 06, 15 (factors B, A); 13 (SHAP) |
| RQ3 | How do trees, LSTM and TFT rank by lead-time band, and which gaps are real? | 11, 15; 14 (robustness) |
| RQ4 | Which models give calibrated P10–P90 intervals? | 09, 12 (**new analysis**), 14, 15 |
| RQ5 | How much depends on exogenous information (rainfall policy, C1 oracle)? | 07, 15 |
| RQ6 | Which inputs and which past hours drive each model's forecasts (explainability)? | 13 |

## Layout

```
experiments/
  pipeline.yaml        stage graph: RQ, depends_on, inputs, outputs (single source of truth)
  config.yaml          data hash, protocol, smoke budgets, calibration settings
  colab.yaml           Colab spec -> notebooks/experiments.ipynb (generated, never hand-edited)
  timings.yaml         a-priori duration per stage
  01_data_qc.py … 17_rq_synthesis.py   one independent script per stage
  _common.py           paths (DATA_DIR / OUTPUT_DIR), config, atomic writers, SHA-256
  _stage.py            harness: dependency check, logging, checks, summary.json, errors
  _data.py             verified loaders of shared objects (series, manifests, artifacts, models)
  _networks.py         helpers shared by 08_lstm and 09_tft
  _figures_xai.py      Fig23-Fig28 (SHAP and robustness)
  _progress.py         #PROG progress lines
  src/                 methodology modules (legacy, verbatim, Spanish identifiers)
  run_all.py, colab_run.py   entry points (scripts/_colab_runtime.py)
```

The stages compose functions of `src/`; no numerical step was rewritten. A full local run with
the legacy model caches reproduces the legacy predictions, metrics and tables T1–T8 **bitwise**
(see `CHANGELOG.md`).

## Stages and dependencies

```
01_data_qc ─┬─ 02_forecast_windows ─┐
            └─ 03_training_artifacts ┴─ 04_operational_audit ── 05_trees_benchmark ─┬─ 06_ablation_anomaly_tdep ── 07_exogenous_availability
                                                                                    └─ 08_lstm ── 09_tft
  10_leakage_audit_models  <── 05, 07, 08, 09
  11_evaluation            <── 04, 05, 06, 07, 08, 09
  12_calibration           <── 11
  13_explainability        <── 05, 08, 09          (SHAP; models loaded, never retrained)
  14_robustness            <── 05, 08, 09, 11, 12  (daily origins, seasons, seeds)
  15_statistical_inference <── 03, 11
  16_figures               <── 10, 12, 13, 14, 15
  17_rq_synthesis          <── 16
```

| Stage | RQ | What it does | Main outputs (`outputs/steps/<stage>/`) | GPU |
|---|---|---|---|---|
| `01_data_qc` | RQ0 | Reads the CSV, audits the hourly grid, QC flags, derives u, v, Td, T_dep, checks UTC−5 | `serie_procesada.parquet` (+ hash), `qc_resumen.json` | no |
| `02_forecast_windows` | RQ0 | Fixes every origin and valid time of validation 2024, test 2025, original calendar | `manifiesto_*`, `manifiesto_hashes.json` | no |
| `03_training_artifacts` | RQ0, RQ1 | Month-hour climatologies (anomaly baseline) and MASE scale from 2018–2023 only | `artefactos_entrenamiento.json` | no |
| `04_operational_audit` | RQ0, RQ3 | Causal context contract; anti-leakage test with two negative controls; climatology and persistence forecasts | `predicciones_referencias.parquet`, `test_antifuga_referencias.csv` | no |
| `05_trees_benchmark` | RQ3 | LightGBM, XGBoost, CatBoost, Random Forest (main configuration) | `predicciones_arboles.parquet`, models in `outputs/models/trees/` | no |
| `06_ablation_anomaly_tdep` | RQ1, RQ2 | 2×2×2 ablation (wind × T_dep × anomaly) with LightGBM | `ablacion_efectos_factoriales.csv` | no |
| `07_exogenous_availability` | RQ5 | Rainfall policies P0/P1/P2 and the C1 exogenous oracle (non-operational) | `precipitacion_P0_P1_P2.csv` | no |
| `08_lstm` | RQ3 | LSTM; owns the training-only network scaler | `predicciones_lstm.parquet`, `escalado_entrenamiento.json` | optional |
| `09_tft` | RQ3, RQ4 | TFT (P10/P50/P90) and the lr 1e-3 sensitivity run; interpretability | `predicciones_tft.parquet`, `metricas_probabilisticas_TFT.csv` | optional |
| `10_leakage_audit_models` | RQ0 | Full-chain anti-leakage test of every learned model; C1 as positive control | `test_antifuga_modelos.csv` | optional |
| `11_evaluation` | RQ1–RQ5 | Merges all forecasts (legacy order), metrics by band, hierarchy and skill vs climatology | `predicciones_combinadas.parquet`, `jerarquia_por_tramo.csv` | no |
| `12_calibration` | RQ4 | **New:** residual-quantile recalibration of point models (fit 2024, score 2025) | `jerarquia_calibracion.csv` | no |
| `13_explainability` | RQ1, RQ2, RQ6 | SHAP: exact TreeSHAP for the four tree families, expected gradients for LSTM and TFT; by input group, lead-time band and time lag; additivity and completeness checked | `shap_grupos_arboles.csv`, `atribucion_redes_*.csv` | optional |
| `14_robustness` | RQ3, RQ4 | 336 daily origins of 2025 with moving-block bootstrap (block-length sensitivity); wet/dry season; retraining with extra random seeds | `habilidad_origenes_diarios.csv`, `semillas_metricas.csv` | recommended |
| `15_statistical_inference` | RQ1–RQ5 | DM-HLN, Wilcoxon, window and block bootstrap, HAC, Holm; tables T1–T8 (CSV + LaTeX) | `tables/` | no |
| `16_figures` | all | Fig01–Fig28, PNG + PDF + the CSV of the plotted numbers | `figures/` | no |
| `17_rq_synthesis` | all | Answers, claims, RAG index, report | `outputs/rag/` | no |

Models are cached once in `outputs/models/` (trees: key = specification + data + training-matrix
summary, accepted only if they reproduce their recorded control predictions; networks: key recorded
by the stage that trained them, in `networks/full/` or `networks/smoke/`). Later stages load them, so
re-running 10 or 11 never retrains anything.

## Running all of it, or part of it

```bash
python experiments/colab_run.py --check-data          # CSV present and SHA-256 matches
python experiments/run_all.py                         # every stage (skips unchanged ones)
python experiments/run_all.py --mode smoke            # tiny budgets, wiring check (never cite)
python experiments/run_all.py --only 12_calibration   # one stage, always re-run
python experiments/run_all.py --from 13 --to 17       # a range (e.g. only the new SHAP + robustness + outputs)
python experiments/15_statistical_inference.py        # a stage on its own (dependencies must exist)
```

On Colab: sync the code to Drive (`python scripts/paper_drive_sync.py`, see `COLAB.md`), open
`MyDrive/paper-code/c17-2026/experiments.ipynb` and *Runtime → Run all*, or use `step("09")` /
`step_range("05", "07")` in the run cell. The notebook is generated from `colab.yaml`
(`python scripts/paper_notebook.py --slug c17-2026`).

Smoke mode (`EXP_FAST=1`, `smoke:` in `config.yaml`): trees train on one origin per week, networks
stop at 2 epochs, the TFT sensitivity run is skipped, bootstraps use B = 200. Stages 01–04 are
identical in both modes; from `05_trees_benchmark` on (`smoke_from`), a stage refuses inputs produced
in the other mode.

## Explainability and robustness (stages 13 and 14)

**SHAP (stage 13).** Every forecast hour of the 12 test windows of 2025 is attributed to its inputs, in
°C of temperature anomaly:

- tree families: exact TreeSHAP; the check XAI-T01 verifies base value + Σ SHAP = model output;
- LSTM and TFT: expected gradients (the SHAP estimator of `shap.GradientExplainer`) explaining the **mean**
  forecast of each lead-time band (not each hourly value) against training-period baselines; XAI-T03 checks
  completeness and XAI-T05 repeats the attribution with other baselines and twice the samples (stability).

Results are aggregated by physical group (temperature history, humidity, pressure, wind, T_dep,
rainfall, calendar, climatology, lead time) and by **time lag before the origin** (how far back each
model looks). SHAP describes the fitted models (where a model puts its weight, not whether it "learned" the
physics); whether an input improves accuracy is the ablation's job.

**Robustness (stage 14).**

| Check | What it guards against |
|---|---|
| 336 daily origins in 2025 (models already trained), moving-block bootstrap with one block = one 720-h window, drawn inside runs of consecutive origins, repeated with blocks of 15 and 60 origins; p-values (k + 1)/(B + 1) | conclusions resting on only 12 origins |
| Skill by season of the origin (wet Dec–Mar, dry May–Aug, transition), blocks drawn inside each contiguous run of the season | a result driven by one season |
| Extra random seeds for CatBoost, Random Forest, LSTM, TFT (`config.yaml: robustness`) | a lucky or unlucky initialisation; LightGBM and XGBoost use no row or feature subsampling, so the seed does not enter their fit (confirmed with two seeds on a training subset, ROB-T03) |
| P10–P90 coverage on the 336 origins | calibration judged on 12 windows only |

## Errors and logs: what failed, where and when

Before doing any work, every stage checks that each stage in its `depends_on` finished with status
`ok` (in the same mode) and that its declared inputs exist; otherwise it stops with status `blocked`
and prints the command to run first. Every stage writes:

| File | Content |
|---|---|
| `outputs/steps/<stage>/summary.json` (+ `.yaml`) | status (`ok`, `checks_failed`, `failed`, `blocked`), start/end time, seconds per sub-step, dependencies and input hashes, every check, key results with units and source file, artifacts with description, rows, columns and SHA-256, environment, and on failure the exception, its message, traceback and **the sub-step where it happened** |
| `outputs/steps/<stage>/tests.csv` | the stage's checks (code, test, PASA/FALLA/OMITIDO, detail) |
| `outputs/logs/<stage>.events.jsonl` | one JSON line per log event: time, level, stage, sub-step, message (warnings included) |
| `outputs/logs/<stage>.log`, `errors.log`, `status.json` | runtime logs of `_colab_runtime` (COLAB.md) |

A stage also fails if any output declared in `pipeline.yaml` was not written.

## Machine-readable results (RAG)

Every table is CSV or Parquet, every record JSON/YAML. Stage 15 writes `outputs/rag/`:

| File | Use |
|---|---|
| `rq_answers.yaml` | answer to RQ0–RQ5, derived by fixed rules from the numbers, with claims and caveats |
| `claims.yaml` | atomic citable claims: statement, value, 95 % CI, p, status (`supported`, `not_detected`, `descriptive`, `new_analysis`), source file |
| `index.json` / `index.yaml` | every file of the run: stage, path, description, rows, columns, SHA-256 |
| `pipeline.json` | the stage graph with each stage's status |
| `glossary.yaml` | the terms used in the files |
| `REPORT.md` | the same synthesis for a human reader |

Rule used in the answers: an effect is `supported` only if its Holm-adjusted p (DM-HLN p for the single
main comparison) is below 0.05; otherwise it is `not_detected` and reported with its interval and
minimum detectable effect, never as equivalence.

## Input data

`data/raw/huayao_hourly_2018_2025.csv` — hourly records of the Huayao automatic weather station
(Observatorio de Huancayo, IGP; 3329 m a.s.l., −12.0401, −75.32049), 2018-01-01 00:00 →
2025-12-31 23:00, local time UTC−5, 70,128 rows. SHA-256
`16eac745a96277b467300e461a7be5fd57df07228ed9d0c798d14d4d2222f410` (the hash pinned by the legacy
reproducibility notebook). On Colab it must be at
`MyDrive/paper-code/c17-2026/data/raw/huayao_hourly_2018_2025.csv`; `--check-data` stops with that
path when it is missing or differs. Nothing is downloaded and nothing is stubbed.

## Progress

Stage-level progress comes from the runtime; work units from `_progress.prog` (`antileak`,
`reference`, `model`, `epoch <network>`, `bootstrap`, `figure`). Each stage prints its a-priori
duration from `timings.yaml`. `desc` stays fixed within a phase (COLAB.md, "The pipeline contract").

## Glossary of identifiers (Spanish → English)

Modules, scripts and this README are English; identifiers inside `src/` are Spanish and kept
verbatim so the code stays byte-comparable with the legacy phases.

| Spanish | English |
|---|---|
| `fase1` … `fase4` | legacy phases (now stages 01–04, 05–07, 08–10, 13) |
| `serie`, `crudo` | processed series, raw frame |
| `banderas` / `flags` | quality-control flags |
| `huecos` | gaps (logger outages) |
| `manifiesto_ventanas` | forecast-origin manifest |
| `origen_t0`, `fecha_valida`, `h` | forecast origin, valid time, lead time |
| `validacion_corregido`, `prueba_corregido`, `prueba_original` | validation 2024, test 2025 corrected calendar, test 2025 original calendar |
| `tramo` | lead-time band (`001-024` … `337-720`, `global`) |
| `artefactos_entrenamiento` | training-only artifacts (climatology, MASE scale) |
| `contexto`, `historia`, `futuro_conocido` | causal context, observed past, deterministic future |
| `antifuga` | anti-leakage test |
| `ablacion` | 2×2×2 ablation |
| `precipitacion` (P0/P1/P2) | precipitation policy |
| `oraculo` / C1 | oracle diagnostic with observed future predictors (non-operational) |
| `arboles` | tree models |
| `redes` | neural networks |
| `epoca`, `perdida_ent`, `perdida_val`, `mejor_epoca` | epoch, training loss, validation loss, selected epoch |
| `cuantiles`, `PICP`, `MPIW`, `QL` | quantiles, coverage, mean interval width, quantile loss |
| `dMAE`, `IC_*`, `MDE_80` | paired MAE difference, confidence interval, minimum detectable effect (80 %) |
| `ventana_k` | window index |
| `tablas`, `figuras`, `cuadernillo` | tables, figures, booklet |

Generated files keep their Spanish column names on purpose: they are the interface the legacy
tables and the manuscript were built on. Figure file names, titles, labels and legends are English.
LaTeX table captions and column headers remain Spanish: they are manuscript content, not file names.

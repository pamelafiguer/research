# c17-2026 · experiments

Reproducible package for *Subseasonal air temperature forecasting in the Central Andes via
thermal anomaly decomposition, gradient boosting, LSTM and a Temporal Fusion Transformer*.

Five steps, each a thin script that wires paths and mode and calls the module that holds the
methodology. The modules are the legacy phase code, verbatim in methodology and Spanish
identifiers; see `CHANGELOG.md` for every difference and its hash.

```
01_integrity.py      -> src/c17_integrity.py       (ex Fase 1)
02_boosted_trees.py  -> src/c17_boosted_trees.py   (ex Fase 2)
03_deep_models.py    -> src/c17_deep_models.py     (ex Fase 3) + src/c17_figures.py (ex graficos 1-3)
04_statistics.py     -> src/c17_statistics.py      (ex Fase 4)
05_figures.py        -> src/c17_figures_stats.py   (ex graficos F4, figures 15-21)
```

## What each step reads and writes

Every step writes to `outputs/steps/<NN>_<name>/` (or `$OUTPUT_DIR/steps/` on Colab).

| Step | Reads | Writes | GPU |
|---|---|---|---|
| `01_integrity` | `data/raw/huayao_hourly_2018_2025.csv` | `serie_procesada`, QC flags and holes, three origin manifests + coverage, `artefactos_entrenamiento.json`, `test_antifuga_detalle.csv`, reference metrics, `tests_resultado.csv`, `manifiesto_sha256.json` | no |
| `02_boosted_trees` | the CSV, `01_integrity/artefactos_entrenamiento.json` | `predicciones_largas`, `metricas_todas`, `mae_por_ventana`, 2×2×2 ablation + Yates effects, precipitation P0/P1/P2, C1 diagnostic, feature importance, `cache_modelos/` | no (multi-core) |
| `03_deep_models` | the CSV, `01_integrity/`, `02_boosted_trees/` | `predicciones_redes`, `predicciones_combinadas_fases2_3`, point and probabilistic metrics, training history, TFT variable selection and attention, `test_antifuga_redes.csv`, `figures/` with Fig01–Fig14 (PNG + PDF + data CSV) and `figures_C17_steps1_3.pdf`, `cache_redes/` | recommended (T4); CPU ≈ 2–3× slower |
| `04_statistics` | `03_deep_models/` (all predictions), `01_integrity/` (MASE scale), the CSV (artifact check) | DM-HLN / Wilcoxon / MDE, cluster and MBB bootstrap, HAC curve, Holm families, `tables/` T1–T8 as CSV + LaTeX, plus `T00_index.csv`, `tests_resultado.csv` | no |
| `05_figures` | `04_statistics/tables/*.csv` + `config_entorno.json`, `03_deep_models/predicciones_combinadas_fases2_3` | `figures/` with Fig15–Fig21 (PNG + PDF + data CSV) and `figures_C17_step04_EN.pdf` | no |

Figures 1–14 are produced by step 03 and figures 15–21 by step 05, one owner each;
step 04 therefore always runs with `--sin_figuras`.

Each step also writes its legacy archive `outputs/steps/C17_RutaC_<step>.zip` (the modules bundle
their own outputs). It is a convenience copy of what is already in the step folder, kept because the
legacy phases wrote it; nothing downstream reads it.

## Input data

`data/raw/huayao_hourly_2018_2025.csv` — hourly records of the Huayao automatic weather station
(Observatorio de Huancayo, IGP; 3329 m a.s.l., −12.0401, −75.32049), 2018-01-01 00:00 →
2025-12-31 23:00, local time UTC−5, 70,128 rows.

SHA-256 `16eac745a96277b467300e461a7be5fd57df07228ed9d0c798d14d4d2222f410`, which is the hash the
legacy reproducibility notebook pinned (`EXPECTED_CSV_SHA256`): the same bytes, published under a
descriptive name. `--check-data` verifies it.

On Colab the file must be at `MyDrive/paper-code/c17-2026/data/raw/huayao_hourly_2018_2025.csv`;
cell 2 runs `colab_run.py --check-data`, which stops with that exact path when the file is missing or
differs. Nothing is downloaded and nothing is stubbed.

## How to run

Locally (from `papers/c17-2026/`):

```bash
python experiments/colab_run.py --check-data
python experiments/run_all.py                     # every stage
python experiments/run_all.py --only 03_deep_models
python experiments/run_all.py --mode smoke        # tiny budgets, wiring check
```

On Colab: open `MyDrive/paper-code/c17-2026/experiments.ipynb` and *Runtime → Run all*. That notebook
is generated from `colab.yaml` (`python scripts/paper_notebook.py --slug c17-2026`); never edit it by
hand. `notebooks/notebook.ipynb` is the readers' notebook: it imports the same modules and runs the
five steps cell by cell, with the manuscript tables, figures and report.

Modes: `smoke` maps to the modules' own debug flags — step 02 trains on origins every 168 h
(`--rapido`), step 03 caps epochs at 2 and skips the lr-sensitivity network, step 04 uses B = 200.
Step 01 is identical in both modes. Smoke numbers are never cited.

## Progress

The notebook draws a live text bar per `#PROG` level (`_colab_runtime`). Stage-level progress comes
from the runtime; the work units come from `_progress.prog`:

| Step | Level | Unit |
|---|---|---|
| 01 | `antileak`, `reference` | origin × model of the anti-leakage chain; reference window × model |
| 02 | `model`, `predict` | configuration trained; configuration predicted over the windows |
| 03 | `epoch LSTM`, `epoch TFT`, `epoch TFT_sens_lr` | epoch of that network |
| 04 | `bootstrap` | MBB batch of 500 replicates |
| 05 | `figure` | figure drawn |

Each stage prints its a-priori duration from `timings.yaml` before it starts, so the bar has a
denominator from the first second. No tqdm, no widgets.

**`desc` stays fixed within a phase.** `_colab_runtime` restarts a bar's clock whenever `desc`
changes, so the item being worked on must not travel in `desc` — it goes in the `[FIT] …` line the
step already prints. Emitting `prog("model", i, n, spec.id)` is the bug that produced
`11/14 79% 0.0/s elapsed 00:00 left ?` in the first real run: every configuration reset the clock and
the ETA disappeared. The rule lives in `COLAB.md` ("The pipeline contract") and its behaviour is
pinned by `tests/test_colab_runtime.py`.

## Glossary of identifiers (Spanish → English)

Modules, scripts and this README are English; identifiers inside `src/` are Spanish and kept
verbatim so the code stays byte-comparable with the legacy phases.

| Spanish | English |
|---|---|
| `fase1` … `fase4` | step 01 … 04 |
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

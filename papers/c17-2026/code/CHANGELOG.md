# CHANGELOG · module variants and differences

The six modules in `src/` are copies of the `%%writefile` bodies extracted to
`legacy/extracted/` (verbatim, hashes verified against the original notebooks by
`legacy/extracted/SOURCES.json`). This file records which variant is canonical, the hash of
every original, and every line that had to change to fit the step layout.

## 2026-11-20 · corrections after external review of stages 13-14

* Seasons: the bootstrap drew blocks across non-adjacent dates (30 April next to 1 September in the
  transition season, and circular wrap-around). Blocks are now drawn only inside runs of consecutive
  origins (moving-block bootstrap, Kunsch 1989), for the seasons and for the full year.
* `block_origins` had no effect (the block was derived from the horizon). It is now used; `null` derives
  it. New `block_sensitivity: [15, 30, 60]` recomputes every comparison (`sensibilidad_bloque.csv`).
* Bootstrap p-values could be exactly 0 (no replicate beyond zero). They now use (k + 1)/(B + 1).
* Network attributions: documented that they explain the band-mean forecast, not each hour; new
  stability run with other baselines and twice the samples (XAI-T05, `atribucion_redes_estabilidad.csv`).
* Wording: seed statements now say what was shown (no subsampling + two seeds on a subset); SHAP text
  describes where a model puts its weight, not what it "learned".

## 2026-11-19 · SHAP explanations and robustness checks

New stages (existing results unchanged; stages 13-15 renumbered to 15-17):

* `13_explainability` — exact TreeSHAP for LightGBM, XGBoost, CatBoost and Random Forest (band-stratified,
  re-weighted sample for Random Forest), and expected-gradient SHAP for LSTM and TFT, on the 12 test windows
  of 2025; aggregated by input group, lead-time band and look-back. Checks: additivity (XAI-T01), test rows
  only (XAI-T02), completeness (XAI-T03), training-only baseline (XAI-T04).
* `14_robustness` — 336 daily origins of 2025 with block bootstrap (block = 720 h), season split,
  P10-P90 coverage on those origins, and retraining with extra random seeds (CatBoost, Random Forest, LSTM,
  TFT); LightGBM and XGBoost have no row/feature subsampling (seed checked on a subset, ROB-T03).
* Fig23-Fig28 (`_figures_xai.py`), RQ6 (explainability) and robustness claims in `outputs/rag/`.
* Research question updated to the skill-over-climatology formulation (pipeline.yaml, README).
* New dependency: `shap==0.54.1`.

## 2026-11-14 · stage pipeline organised around the research question

The five thin step scripts (`01_integrity.py` … `05_figures.py`, `_paths.py`) were replaced by
fifteen independent stages (`01_data_qc.py` … `17_rq_synthesis.py`) declared in `pipeline.yaml`
(sub-question, dependencies, inputs, outputs), a harness (`_stage.py`: dependency check before any
work, structured logs, `summary.json` with the failing sub-step, checks, key results and artifacts),
verified loaders (`_data.py`) and a synthesis stage writing `outputs/rag/`.

* **Methodology: unchanged.** The modules in `src/` are untouched; stages call their functions.
  With the legacy model caches, a local full run reproduces bitwise the legacy combined predictions
  (492,480 rows), `metricas_puntuales_todas.csv`, the eight inference tables T1–T8 and their LaTeX.
  The only textual difference is the label of the secondary-comparison family
  (`confirmatory (Holm, 12 tests)` instead of `confirmatoria (Holm, 12 pruebas)`).
* **Series persisted once.** Stage 01 writes the processed series as Parquet with its content
  hash; every stage reads and verifies it instead of re-deriving it from the CSV. Root cause: the
  dew-point computation differs by up to ~4e-15 between CPUs, which made the F2/F3/F4-T00
  artifact-hash checks fail when a run resumed on another Colab VM.
* **Shared model cache** in `outputs/models/` (trees by specification key with control-prediction
  verification; networks by the key recorded at training time, smoke and full kept apart).
* **New analysis — review before citing:** `12_calibration` (residual-quantile recalibration of
  every point model, fitted on 2024 validation, scored on 2025) and `Fig22_calibration_hierarchy`.
* **New descriptive tables:** `11_evaluation/jerarquia_por_tramo.csv` (rank and skill vs
  climatology by band); `17_rq_synthesis` answers RQ0–RQ5 from the existing numbers by fixed rules.
* **Figure layout fixes (no number changes).** Root causes: `letra()` read a non-existent
  `ax.title._pad` and reset every panel title to a 6-pt pad (titles over the labels above the axes,
  Fig01); Fig07 titles held a literal `\n`; booklet captions sat at a fixed y = -0.02, under legends
  placed below the axes (Fig07, Fig22); the calibration booklet was written as
  `figures_C17_phase4_EN.pdf` and renamed, which deleted the Fig15-Fig21 booklet. Also: rotated or
  shortened band labels (Fig05, Fig07, Fig09), missing-RR counts moved out of the panel titles
  (Fig09), chosen epoch in the legend instead of next to the star (Fig12), fewer ticks (Fig15),
  window-mean label moved to an empty corner (Fig17), legend below the axis (Fig20), one-line
  annotation in the gap between rows (Fig03). FIG-T01 now also checks the three booklets.
* The superseded readers' notebook `notebooks/notebook.ipynb` (it ran the five old steps) was
  removed; `notebooks/experiments.ipynb` is regenerated from `colab.yaml`.

## Canonical variant

| Module (now) | Source file (legacy) | Source notebook | Cell | sha256 (legacy) | sha256 (now) |
|---|---|---|---|---|---|
| `src/c17_integrity.py` | `c17_fase1_v01.py` | `C17_RutaC_Reproducibility.ipynb` | 11 | `d1ca9c437ca49337e0d58d8e930038f137de84b0d98c1cbc3e7b4492cddaafa3` | `f3d43691ec8c313b86d14c9b45578fa6b9a650a8e253137f72ab57b35cc52f3c` |
| `src/c17_boosted_trees.py` | `c17_fase2_v01.py` | `C17_RutaC_Reproducibility.ipynb` | 13 | `9df9f2d0382ddacbbe6161a36873e6b4b63a830e68af468c3f85b04d2220fa32` | `02ad67fe8f2c72ff6f5ad7e92197270c6f3f061f2975336bb07cb67680717448` |
| `src/c17_deep_models.py` | `c17_fase3_v01.py` | `C17_RutaC_Reproducibility.ipynb` | 17 | `a81699e855e0e9658e734abbd27d2d6e7e408c3630fc9be559254582cd0a7deb` | `12e74dcdd160db16f2497383e8b3cb3fa60d4e087baeac10b0fd1edfc84680a7` |
| `src/c17_statistics.py` | `c17_fase4_v01.py` | `C17_RutaC_Reproducibility.ipynb` | 21 | `dd6a0c650f575b23ea709bfd9df0a264c3273784e754bc729c4b1eb24500857f` | `8f2423d09f0fc3df1c8555929c99dae0bb7f66bc82d2077992e3f5375f6b6834` |
| `src/c17_figures.py` | `c17_graficos_v01.py` | `C17_RutaC_Fase3_Colab_v01 (1).ipynb` | 6 | `278b0e2919331b92342488da14330b355a023e3c57a8978f19eeca9ce039d88d` | `e3c0dd8a17d9df0c53d4228a9bc8e6a64179527de650cc34926c85943f05d10a` |
| `src/c17_figures_stats.py` | `c17_graficos_f4_v01.py` | `C17_RutaC_Reproducibility.ipynb` | 19 | `f4f5ed67c6efdb441c6a8aa1b205e8f739b124cd57e47c2345ed9233ee1ea60b` | `5268aa37d54c863a8a9cf8a275822219f79a6ff788b0a4549af9912570cedd0d` |

Why these: the Reproducibility notebook is the last curated copy of the four computational phases
and of the Phase-4 figure module, and it is the one whose E2E run produced the article. For the
Phase 1–3 figure module the Reproducibility copy (`082d7afcaf76…`) is an older draft, so the Fase 3
notebook copy (`278b0e291933…`) is canonical: it is the one the English labels were written against.

### Variants present in the five notebooks

`legacy/extracted/SOURCES.json` lists every occurrence; the 12-character prefixes differ, so the
copies are **not** byte-identical between notebooks:

| Module | Fase 1 nb | Fase 2 nb | Fase 3 nb | Fase 4 nb | Reproducibility nb |
|---|---|---|---|---|---|
| `c17_fase1` | `073e77a65ebd` (cell 4) | `073e77a65ebd` (4) | `073e77a65ebd` (4) | `073e77a65ebd` (4) | `d1ca9c437ca4` (11) **canonical** |
| `c17_fase2` | — | `0d53cd18b4c7` (5) | — | — | `9df9f2d0382d` (13) **canonical** |
| `c17_graficos` | — | — | `278b0e291933` (6) **canonical** | `b65325b997bb` (5) | `082d7afcaf76` (15) |
| `c17_fase3` | — | — | `6abcf67629d6` (7) | — | `a81699e855e0` (17) **canonical** |
| `c17_graficos_f4` | — | — | — | `cab5820d53c9` (6) | `f4f5ed67c6ef` (19) **canonical** |
| `c17_fase4` | — | — | — | `0e20b9fde93e` (7) | `dd6a0c650f57` (21) **canonical** |

The earlier phase notebooks carry the versions of the submission, the Reproducibility notebook the
corrected evaluation (Route C). This package reproduces the corrected evaluation, hence the
canonical choice. Nothing was merged from two variants of the same module.

## Every change made to the canonical copies

No algorithmic change, no reordering of computations, no re-tuning. Only what the step layout and
the Colab contract require:

1. **Module name and import style.** `import c17_fase1_v01 as f1` → `import c17_integrity as f1`;
   the `sys.path.insert(0, Path(__file__).parent)` hack removed (the step scripts and
   `colab_run.py` put `experiments/` and `experiments/src/` on `sys.path`). The figure module is
   imported as `c17_figures`, and the Phase-4 figure module as `c17_figures_stats`.
2. **Output root passed in.** `VERSION` becomes the step folder name (`01_integrity`,
   `02_boosted_trees`, `03_deep_models`, `04_statistics`); `--salida` defaults to `outputs/steps`
   instead of `salidas_C17_RutaC`, and `Config.dir_salida` follows. Cross-phase paths now read
   `raiz / "02_boosted_trees"`, `raiz / "03_deep_models"`, `raiz / "01_integrity"`.
3. **Stable one-folder-per-step layout.** The legacy suffixes `_rapido`, `_dep{N}` and `_B{N}` were
   removed from the output folder name (they still appear in the log and in `config_entorno.json`).
   Without this, a smoke run would write to a folder the next step does not read. Smoke and full
   share one folder; the runtime keeps them apart by fingerprint.
4. **Input file name.** `localizar_csv` candidate `IGP_EstacionEMA_data_2018_2025.csv` →
   `huayao_hourly_2018_2025.csv` (the same bytes under the paper's name, verified by SHA-256).
5. **Progress emission.** `from _progress import prog`, then one call per real work unit:
   `antileak`/`reference` (step 01), `model`/`predict` (step 02), `epoch <network>` (step 03),
   `bootstrap` (step 04), `figure` (step 05). No computation moved.
6. **English figure labels.** In `c17_figures.py` every title, axis label, legend, caption, month
   abbreviation and figure file name was translated (`Fig01_serie_y_particion` →
   `Fig01_series_and_split`, `figuras_C17_fases1-3.pdf` → `figures_C17_steps1_3.pdf`, the `_datos.csv`
   suffix → `_data.csv`, the `figures/` output folder). Spanish identifiers (`Escritor`, `guardar`,
   `cuadernillo`, `etq`, `letra`, `MESES_ES`, `tramos`, …) are untouched, as required. Residual Spanish
   captions in `c17_figures_stats.py` were translated too, and its booklet footer now reads `booklet`.
7. **English output file names in the tables.** Folder `tablas` → `tables`; `T1_metricas_puntuales_IC`
   → `T1_point_metrics_CI`, and likewise T2–T8 and `tables_step04.xlsx`. Table *content* stays Spanish
   (manuscript captions and column headers are not file names).
8. **Header note.** Each module gains a three-line English header saying which step it is and what
   changed. The Spanish methodology docstrings below it are untouched: they are the record of the
   method and the glossary of the identifiers.
9. **LaTeX provenance comment.** `% Generado por c17_fase4_v01.py` → `% Generated by
   src/c17_statistics.py` (a comment inside the generated `.tex`, not part of any table).

## What was verified, not changed

- All six canonical hashes were recomputed from `legacy/extracted/` **and** from the corresponding
  `%%writefile` cell of the original notebook: 12/12 match.
- The MarkItDown conversion of the five notebooks (`legacy/converted/`) contains every code cell and
  every `%%writefile` body byte for byte, except that runs of blank lines collapse to one blank line
  (a Markdown formatting normalisation, no code loss). No complementary `nbconvert` step was needed.

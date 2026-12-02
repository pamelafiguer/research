# c25-2026 · experiments

Final delivery: **v7.2** (30-11-2026). Start with `../INSTRUCCIONES_ES.txt`.

Reproducible package for the C25-2026 study on **probabilistic monthly forecasting of registered
cases of violence against women and family-group members in Peru** (MININTER SIDPOL, January
2018 - March 2026). Stages 24-30 are the core of the study; stages 01-23 prepare the data and
hold complementary analyses that are not part of its main claim.

## The research question

> At which territorial levels do machine-learning models that share information across series
> improve monthly forecasts of registered cases relative to simple methods, and how reliable are
> their uncertainty intervals?

In plain words: when is it worth using a model that learns from many series at once (global
models, Chronos-2 with cross-learning, combinations) instead of a simple rule such as "the mean of
the last three months", at the national, type, department and department x type levels; and do the
stated ranges contain what actually happens as often as they claim?

The study is a retrospective predictive comparison. It attributes no cause, and registered cases
measure reports to the police, not the occurrence of violence.

## Data and unit of analysis

A single file: `Base_datos_DenunciasViolenciaMujer_Marzo2026.csv` (cut-off March 2026, SHA-256
pinned in `config.yaml`). Each row counts **modality records**: a complaint with several modalities
counts once per modality, so the CANTIDAD totals exceed the number of complaints. Files published
later (extractions to May and to July 2026) count complaints and have no MODALIDAD column. They
are never mixed with this file (see "Forecasts after March 2026").

## Core: forecasting system (stages 24-30)

| Stage | What it does |
|---|---|
| 24_fs_hierarchy | 104 monthly series 2020-01..2026-03: national (1), type groups (3), departments (25), department x type (75); summing matrix and audit |
| 25_fs_base_forecasts | 13 rolling origins (Dec 2023 - Dec 2024) x horizons 1-12: rules (seasonal naive, 12- and 3-month means), ETS, pooled count GLM (negative binomial), global LightGBM |
| 26_fs_foundation | zero-shot Chronos-Bolt and Chronos-2; Chronos-2 grouped by the hierarchy and with cross-learning (GPU recommended) |
| 27_fs_evaluate | predictive distributions, reconciliation (bottom-up, OLS, WLS, MinT-shrink), CRPS, WIS, coverage, 12-month totals, combinations, Diebold-Mariano + Holm vs every rule |
| 28_fs_adaptive_calibration | one-month-ahead intervals: static split conformal, adaptive conformal inference (ACI), bounded quantile tracking |
| 29_fs_prospective | forecasts April 2026 - March 2027 frozen with SHA-256 of code, configuration and data |
| 30_fs_report | Fig18-Fig21, FigS19-FigS23, `fsys_answers.yaml`, `FORECAST_SYSTEM_REPORT.md` |

Protocol, decisions and amendments F1-F9: `FORECAST_SYSTEM_PROTOCOL.md`; parameters:
`forecast_system.yaml`; stage contracts: `pipeline_forecast_system.yaml`; core functions: `_fsys.py`
(tests: `tests/test_fsys.py`).

## Main results (full Colab run, 29-11-2026; targets January 2024 - December 2025)

CRPS over horizons 1-12, base forecasts. Ratio < 1 means the best model beats the best simple
rule, which at every level was the 3-month mean.

| Level | Best model | CRPS ratio vs best rule | CRPS skill vs seasonal naive |
|---|---|---|---|
| National | equal-weight combination | 1.126 (rule better) | 10.1 % |
| Type group | equal-weight combination | 1.118 (rule better) | 10.8 % |
| Department | Chronos-2 (cross-learning) | 0.958 | 16.8 % |
| Department x type | Chronos-2 (cross-learning) | 0.960 | 17.5 % |

- **Where the models help.** Chronos-2 with cross-learning has the lowest error at the department
  and department x type levels, about 4 % below the 3-month mean and 17 % below the seasonal naive.
  At the national and type-group levels no model beats the 3-month mean.
- **No uniform superiority.** At horizons 1-3, no method beats all three rules at once after Holm
  correction (amendment F3), at any level. Against the seasonal naive alone, most models win
  (55 of 59 comparisons over all series at h = 1).
- **Reconciliation** changes the CRPS by -3.6 % to +0.9 % (median over methods): small.
- **Intervals.** The 80 % ranges built from each method's past errors cover 46-77 % of department
  months and 50-75 % of department x type months, depending on the method: they are too narrow. One-month-ahead conformal intervals come close to
  the 90 % target: ACI 90.1 % at departments and 90.5 % at cells, but 9-10 % of its intervals are
  unbounded. Bounded quantile tracking (F6) gives 92.8-93.4 % with no unbounded interval.

Every number comes from `outputs/steps/27_fs_evaluate/`, `28_fs_adaptive_calibration/` and
`30_fs_report/FORECAST_SYSTEM_REPORT.md`.

## Forecasts after March 2026

- Stage 29 froze the forecasts on 2026-11-29T23:04:52Z (origin March 2026). Its primary
  evaluation (`ens_select` vs every rule, cells and departments, horizons 1-3 and 4-9) is
  **pending** until a file in the same unit, with MODALIDAD, is published for April 2026 onwards.
  `tools/evaluate_prospective.py` scores it and verifies the hashes.
- Amendment F9 was declared before any score. It allows only a secondary check at the national and
  departmental levels, with the complaints of the July 2026 extraction converted to modality
  records (`tools/convert_complaints.py`).
  - For April-June 2026, the simple rules were ahead of every model, every method forecast too
    low, and the coverage of the ranges was low.
  - The months closest to the origin were still incomplete in the training file: March 2026 was
    about 13 % below later extractions, and January-February about 4-5 %.
  - These results are reported as a limitation (one origin, converted units), not as the
    evaluation.

## Not included

Hotspot detection, composition of types, under-recording and a hierarchical Bayesian count model
are left for future work: they widen the objective and need new experiments.

## Preparation and complementary analyses (stages 01-23)

Stages 01-04 verify the file, build the panel and the denominator, and prepare the features. The
forecasting system uses the cleaned records and the absence states of stage 02. Stages 05-17
(territorial clustering, first forecasting competition) and 18-23 (divergence of departmental
trajectories) are complementary analyses with their own questions and reports. Rates are
**registered cases per 100,000 inhabitants** (INEI total population at 30 June), never a
percentage of victims.

Reproducibility tests: `python -m unittest discover -s code/tests -v` from the project root. Set
`C25_REVIEW_OUTPUTS` to a completed run's absolute output path to include artifact and
reconstruction tests. Smoke numbers must never be cited as results.

### Original question of stages 01-17

> How stable and interpretable are the territorial priorities derived from clustering the load of
> registered cases (2018-2025), once population size and changes in administrative recording are
> taken into account; and to what extent do machine-learning models improve monthly forecasts, and
> the coverage of their prediction intervals, relative to simple reference methods?

Stage 17 fills the answer template of `pipeline.yaml` in `outputs/rag/final_answer.yaml`.

| RQ | Sub-question | Evidence (stages) |
|---|---|---|
| RQ0 | Is the official Jan-2018–Mar-2026 file analysed, what is a record, is the denominator compatible, are zero / absent / discontinued cells separated? | 01, 02, 03, 04 |
| RQ1 | What changes in the priorities when population is considered (counts vs rates)? | 08 (needs the denominator) |
| RQ2 | Do the groups hold across algorithms, seeds and periods, against a quantile classification and a marginal-preserving null? | 05, 06, 07, 14 |
| RQ3 | How much do retired types, the 2019 reclassification and NUM_REGISTROS move the classification? | 02, 07, 08 |
| RQ4 | Which variables determine the real cluster labels (surrogate fidelity on later years, centroids, removal)? | 06, 08, 09 |
| RQ5 | Spatial dependence and whether department or type add information beyond the load | 10, 11, 14 |
| RQ6 | Fair forecasting competition: same information, identical cells, errors by department, type and period | 12, 14 |
| RQ7 | Coverage of the intervals per cell and for the annual total in later periods; 2026 issuance | 13 |
| RQ8 | Which manuscript numbers are reproduced and which statements contradict each other | 15 |

### How the 11 observations of the study design are implemented

| # | Observation | Where | What the code does |
|---|---|---|---|
| 1 | Correct file and period | `config.yaml` `data`, stage 01 | SHA-256 pinned (`9f63a083…`), period 2018-01..2026-03, every month present, totals 2,538,277 (2018–2025) and 71,901 (2026) checked; any mismatch fails a check. |
| 2 | What a record represents | `config.yaml` `scope`, `steps/01_data_qc/data_dictionary.yaml` | Row = district × month × type; CANTIDAD = number of cases (official dictionary), not persons or victims; AÑO/MES = date of the act; no sex or age field; scope = women **and** family-group members. Dictionary link in `scope.official_dictionary` (check QC-09). |
| 3 | Compatible denominator | `config.yaml` `population`, stage 02 | Primary = total population (`population_total.csv`, INEI, hash and 225 rows pinned; cases include family members of any sex and age). Checks RATE-00…RATE-05. Female 15+ is refused unless justified. Missing file → `rates_available: false`, the run is count-based and every output says so; nothing is imputed. |
| 4 | Coherent panel | stage 02 | Lima Metropolitana + Lima Region → LIMA, "PROV. CONST. DEL CALLAO" → CALLAO. Each cell is `observed`, `zero`, `not_recorded` or `residual`; retired types (detected by rule: Maltrato sin lesión from 2019-08, Física y psicológica from 2019-12) are never zeros. |
| 5 | Fit / select / evaluate | `config.yaml` `split`, stages 04, 12, 13 | Clustering: fit 2018–2023, select 2024, evaluate 2025. Forecast H1: select on 2023 using a fit through 2022; final fit through 2023, calibrate 2024, evaluate 2025. Annual forecasts select before their calibration year. All already examined periods remain retrospective. |
| 6 | Clustering vs simple classification | stages 05, 08 | Quantile classification (fit-year quantiles of the load) beside K-Means, GMM, Ward, DBSCAN, K-Prototypes; explicit selection rules; group sizes and excluded (noise / state) cells; stability of the priority lists. |
| 7 | Validation and explanation | stages 06, 08, 09 | Kruskal–Wallis on the load flagged as circular, never as external validation; SHAP explains the real K-Means labels with fidelity on 2024 and 2025; centroids in original units; removal of each variable. |
| 8 | Fair forecasting competition | stage 12 | Same-month-last-year and 12-month mean always in the race (plus 3-month and seasonal 3-year means), on exactly the same cells (check FC-03), included when choosing the method; errors by department, type and period. |
| 9 | Information available when forecasting | stage 12 `info_audit.csv` | Lags, means and maxima only from months before the target; check FC-04 overwrites the target month and later and requires identical features. No contemporaneous quantity is an input. |
| 10 | Intervals and annual total | stage 13 | Fit, calibration and evaluation separated; coverage and width by cell size; annual interval from month blocks of national errors of earlier origins only; sum of predictions and bias-corrected total both reported. |
| 11 | Reproducible, traceable | all | Independent stages, `config.yaml`, Colab notebook, `errors.log`, per-stage logs and `summary.json`, CSV/JSON/YAML outputs, every figure with its `_data.csv`, a layout check (no overlapping text) and `figures_with_captions.pdf`. |

## Input files (`data/raw/`, on Colab `MyDrive/paper-code/c25-2026/data/raw/`)

| File | Content | Required |
|---|---|---|
| `Base_datos_DenunciasViolenciaMujer_Marzo2026.csv` | MININTER SIDPOL registered cases ("Violencia contra la Mujer e Integrantes del Grupo Familiar"), 8 columns (MODALIDAD, PROV_HECHO, DIST_HECHO, UBIGEO_HECHO, AÑO, MES, DPTO_HECHO, CANTIDAD) | yes (hash pinned) |
| `population_total.csv` | `DEPARTMENT, YEAR, POPULATION` — INEI total population projected at 30 June, 25 units × 2018–2026 (Lima as one unit, Callao separate), SHA-256 `3b9bfa82…` | for rates (RQ1); primary |
| `population_female.csv` | same columns, female population of all ages | optional sensitivity |

Without `population_total.csv` the pipeline still runs end to end on counts, and `basis.json`,
`denominator_status.json`, `rq_answers.yaml` and `final_answer.yaml` say that the rate analysis is
incomplete. Adding the file and re-running from stage 02 switches the primary basis to rates and
enables the counts-vs-rates comparison (RQ1, Fig. 5) and the maps (Fig. 3).

## Layout

```
experiments/
  pipeline.yaml        research question, sub-questions, stage graph (RQ, depends_on, inputs, outputs)
  config.yaml          file, period, scope, denominator, states, split, features, budgets, manuscript values
  colab.yaml           Colab spec -> notebooks/experiments.ipynb (generated, never hand-edited)
  timings.yaml         a-priori duration per stage
  01_data_qc.py … 17_rq_synthesis.py   one independent script per stage
  _common.py           paths, config, budgets, denominator lookup, atomic writers, SHA-256
  _stage.py            harness: dependency check, logging, checks, summary.json, errors
  _data.py             verified loaders (records, states, panel, basis, features, labels)
  _cluster.py          clustering metrics, load-ordered labels, priority lists, ARI
  _forecast.py         state-aware grid, causal features, models, documented reference rules
  _stats.py            Holm, moving-block indices, bootstrap p-values, conformal quantile
  _figstyle.py         figure system: print size, black text, fixed palette, layout checker, map drawing
  assets/              peru_departments.json (department boundaries, MPL-2.0) for the maps
  run_all.py, colab_run.py   entry points (scripts/_colab_runtime.py)
```

## Stages and dependencies

```
01_data_qc ── 02_population_rates ─┬─ 03_descriptives
                                   ├─ 04_features_split ─┬─ 05_cluster_competition ─┬─ 06_partition_validation
                                   │                     │                          ├─ 07_temporal_stability
                                   │                     │                          ├─ 08_recording_intensity
                                   │                     │                          ├─ 09_explainability
                                   │                     │                          └─ 11_equity
                                   │                     └─ 10_spatial
                                   └─ 12_forecast_models ── 13_forecast_uncertainty
  14_statistical_inference <── 06, 07, 08, 10, 11, 12
  15_manuscript_audit      <── 03, 06-11, 13
  16_figures               <── 03, 06-11, 13, 14
  17_rq_synthesis          <── 14, 15, 16
```

## Extension: divergence of departmental trajectories (stages 18-23)

An independent extension; it does not change the manuscript's objective or stages 01-17.
Question, decisions and amendments: `DIVERGENCE_PROTOCOL.md`; parameters: `divergence.yaml`;
stage contracts: `pipeline_divergence.yaml` (merged into the pipeline by `_common.py`). Both files
are hashed only into the keys of stages 18-23 (`colab.yaml` `stage_files`), so editing them never
re-runs 01-17.

| Stage | What it answers |
|---|---|
| 18_trajectory_panel | DQ0: department x month series (log(1 + cases per 100,000)), audit, reproduction of the exploratory diagnostic |
| 19_similarity_divergence | DQ1: D_W (24 months before the origin), D_P (12 months after), dD for all 300 pairs; the 30 most similar pairs selected from the window only |
| 20_divergence_reference | DQ2: selection-aware "no structural change" references R1 (stable levels) and R2 (continued trends) |
| 21_divergence_forecast | DQ3, DQ5: selection T-23..T-12, calibration T-11..T (fit through T-12), forecasts from the selected learner refitted through T (A3; A2 frozen fit as sensitivity) vs reference rules and "stable distance"; separation, intervals, attributions |
| 22_divergence_sensitivity | DQ4: 10 scenarios, leave-one-department-out, types |
| 23_divergence_report | Fig11-Fig17, FigS15-FigS18, `divergence_answers.yaml`, `DIVERGENCE_REPORT.md` (also in `outputs/rag/divergence/`) |

In the notebook (cell 4): `step_range("18", "23")` runs only the extension and keeps 01-17;
`step_range("18", "23", mode="smoke")` is a quick verification (its outputs say "smoke" and are not
results; a later full run replaces them).

## Running only the core

In the notebook: `step_range("24", "30")` runs the forecasting system once stage 02 exists.
Do not re-run stage 29 after the freeze: its outputs and `protocol_freeze.json` are the record of
the prospective forecasts.

## Running all of it, or part of it

```bash
python code/colab_run.py --check-data                  # from the delivered project root
python code/colab_run.py --mode full                   # every stage (skips unchanged ones)
python code/colab_run.py --mode smoke                  # reduced budgets; never cite these numbers
python code/colab_run.py --only 16_figures              # a single stage after its dependencies exist
python code/colab_run.py --from 12 --to 14              # a range after dependencies exist
```

On Colab: upload the complete folder to `MyDrive/paper-code/c25-2026-corregido/`,
open `experiments.ipynb` and use *Runtime → Run all*, MODE="full". CPU is sufficient.
After the first complete run, `step("06")` or `step_range("12", "14")` run parts.
Run time depends on the assigned machine and chosen budgets; no fixed duration is guaranteed.

## When something fails

Read `outputs/logs/errors.log` (stage, step, exception, command to resume). Each stage also writes
`outputs/logs/<stage>.log`, `<stage>.events.jsonl` and `outputs/steps/<stage>/summary.json` with
`status` (`ok`, `checks_failed`, `failed`, `blocked`), the failing step, the traceback, its checks
(`tests.csv`) and every artifact with its SHA-256. A skipped check (`OMITIDO`) records something that
could not be verified (official dictionary, rates without denominator) without stopping the run.

## Machine-readable results (RAG)

`outputs/rag/`: `final_answer.yaml` (the study's answer, filled with numbers), `rq_answers.yaml`,
`claims.yaml` (statement, numbers, status, source file), `index.json|yaml`, `pipeline.json`,
`glossary.yaml`, `REPORT.md`. Decision rule: *supported* = Holm-adjusted p < 0.05 with the claimed
sign; *not_detected* comes with its interval and MDE, never as equivalence; *incomplete* = an input
is missing.

## Validation

`code/tests/test_revision.py`, `code/tests/test_trajectory.py` and `code/tests/test_fsys.py`
include synthetic unit cases and checks against completed artifacts. `validacion/` contains the
actual local validation evidence for this delivery. Smoke outputs are kept outside
the delivered scientific output folder so a subsequent full run cannot mistake
them for final results. Stage 17 synthesizes the base question; stage 23 separately
answers the trajectory-divergence question and stage 30 the forecasting-system question.

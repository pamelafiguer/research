# c25-2026 experiments · changelog

## v7.2 (2026-11-30) — final delivery: forecasting system as the core; amendment F9

- README: research question of the forecasting system (stages 24-30) as the study's question; stages
  01-23 presented as preparation and complementary analyses; results of the full run of 29-11-2026;
  data kept at the March 2026 cut-off (modality records). No stage code changes except 30 (v7.1).

- `tools/convert_complaints.py`: converts a complaints file (no modality) to modality-record units per
  department and writes the targets read by `tools/evaluate_prospective.py`, plus `vintage_check.csv`.
- AMENDMENT_F9.md and protocol section 11: rule fixed before scoring. No stage changes; no run keys change.
- v7.1 (2026-11-29): `30_fs_report.py` compares the best of every model and combination with the best rule.

## v7 (2026-11-28) — amendments F3-F8, prospective forecasts (stages 24-30)

Declared in FORECAST_SYSTEM_PROTOCOL.md section 11 and forecast_system.yaml (`v7`) after the v6
Colab run and before any v7 code ran. Stages 01-23 unchanged (their keys change only through
`_fsys.py`, which every stage hashes: the first v7 run re-runs everything).

- F3 (stage 27): every method vs EACH simple rule at horizons 1-3, Holm within family
  (`dm_vs_rules.csv`, `beats_every_rule.csv`).
- F4 (stages 27-29): combinations `ens_equal` and `ens_select` (per origin, horizon and level, the method
  with the lowest past error over 12 observed origins; no look at the evaluation period).
- F5 (stage 26): `chronos_2_grouped` (multivariate hierarchy groups) and `chronos_2_cross`
  (cross-learning over the 104 series of an origin).
- F6 (stage 28): quantile tracking, a bounded adaptive radius (check FA-03: never unbounded).
- F7 (stage 27): split-conformal 80 % intervals of 12-month totals.
- F8 (stages 24, 25, 29): hierarchy to March 2026 as history only (FS-05, FE-04: no evaluation target
  after December 2025); stage 29 freezes every method's forecasts for April 2026 - March 2027 with
  SHA-256 hashes; `tools/evaluate_prospective.py` scores them once published.
- Report renumbered: 29_fs_prospective, 30_fs_report; new figures FigS22 (vs every rule) and FigS23
  (prospective national forecast); Fig21b adds quantile tracking; Fig19 uses a method list fixed in
  the configuration.
- Tests: quantile tracking, ensembles (no look-ahead), CRPS from stored quantiles.

## v6 (2026-11-27) — A3 forecasting rule, clustering caveats, forecasting-system extension (stages 24-29)

Built on delivery A2 (whose Colab full run of 2026-11-27 is the baseline). Adding `_fsys.py` and
changing `_common.py` changes every stage key: the first run of v6 re-runs all stages.

- Stage 21 (RESULTS_VERSION 4): amendment A3. Selection (T-23..T-12) and calibration (errors of the
  T-12 fit on T-11..T) unchanged from A2; the point forecasts of T+1..T+12 now come from the selected
  configuration refitted through T. A2 kept as `a2_sensitivity_*.csv`. Non-zero coefficients of the
  final linear fits exported; a selected learner without any is reported as the 12-month mean plus a
  constant. Local check against the A2 Colab run: random forest MAE at December 2022 0.270 (A2) vs
  0.135 (A3); the selected learner (Lasso) has no non-zero coefficient at the three origins.
- Stage 23 (RESULTS_VERSION 6): caption of Fig. 17, revision string, DQ3 summary (collapse count and
  the A2 sensitivity) and limitations describe A3.
- Stage 17 (RESULTS_VERSION 6): border choices read by side. k = 2 is the smallest admissible
  partition (reported with the BIC difference of 1 vs 2 components and the criteria that agree);
  GMM at the upper border with a fit-row silhouette below 0.1 (0.015) is reported as degenerate and left out of
  the agreement between algorithms (K-Means vs Ward ARI reported instead of K-Means vs GMM).
- New extension, stages 24-29 (`FORECAST_SYSTEM_PROTOCOL.md`, `forecast_system.yaml`,
  `pipeline_forecast_system.yaml`, `_fsys.py`, `tests/test_fsys.py`): coherent probabilistic
  forecasting of 104 hierarchical series with rolling origins, count GLM, global LightGBM, optional
  zero-shot foundation models, reconciliation, CRPS/WIS, Diebold-Mariano + Holm and adaptive
  conformal inference. Figures Fig18-Fig21, FigS19-FigS21. Amendments F1 and F2 labelled.
- `colab.yaml`: stages 24-29, `stage_files` for 24, `gpu: optional`, statsmodels in `pip`;
  chronos-forecasting is installed by stage 26 itself on Colab (a failed install cannot stop the run).
- Tests: `tests/test_fsys.py` (hierarchy, reconciliation, scores, paths, count GLM, DM, Holm, ACI);
  artifact tests count every declared stage and the A3 chronology columns.

## Current delivery A2 — corrected integration

- Restored the earlier corrected base, including state-fit cutoff, absence
  sensitivity, independent selection/calibration and descriptive-only association.
- Stage 21 now freezes each final fit through T-12: select T-23..T-12,
  independently calibrate T-11..T, evaluate T+1..T+12. No refit on calibration.
- Saved per-pair A1 means/bounds, independent calibration residuals, seeds,
  chronology, SHAP values and interval-block sensitivity (1/3/6).
- Added raw-future perturbation checks, independent expected-value SHAP checks,
  export reconstruction tests and scenario-completeness checks.
- Restricted scenario robustness claims to the tested quantities, corrected
  2026 availability wording and explicitly retained failed interval coverage.
- Figures distinguish eligible subtotals and reference ranges; zero feature
  attributions are explicitly reported rather than ranked arbitrarily.
- New isolated Drive folder; current tests and regenerated delivery manifest.
  The history below describes earlier versions, not this delivery's validation.

## 2026-11-27 (b) — figure checks robust across matplotlib versions (stage 16 → RESULTS_VERSION 4, stage 23 → 2)

Colab (matplotlib 3.10.0) failed three layout checks of stage 16 that passed locally (matplotlib 3.11.2); text metrics
and tick positions differ slightly between the two versions. Reproduced with 3.10.0 before fixing.

- Fig. 7 and Fig. S7: the first x tick label touched the first y tick label at the axes corner; the x limits now leave
  a margin (and Fig. S7 uses at most 4 x ticks). Fig. 12 and Fig. 14 had the same corner contact under 3.10 and get
  the same margin.
- Fig. S10 (and the map labels of Fig. 3): `place_labels` measured each candidate position without the leader line
  but stored the final extent with it, so the labels after it were placed against a wrong box. It now measures and
  stores the text alone, scores leader lines that cross another label, places crowded points first and re-places
  any label still in conflict (up to 4 passes).
- `layout_issues`: annotations are checked by their text box (an annotation's extent includes its leader line), a
  leader line that crosses another text is reported, and a legend placed inside a panel must fit in it. The last
  rule found the legend of Fig. 7c spilling over the y axis; its second entry is now "Stable types" (caption says
  which types).
- Verified: stages 16 and 23 pass every check under matplotlib 3.10.0 and 3.11.2; full smoke run under 3.10.0
  passes all stages.

## 2026-11-27 — extension: divergence of departmental trajectories (stages 18-23, new)

- New stages 18-23 with `_trajectory.py`, `divergence.yaml`, `pipeline_divergence.yaml` and
  `DIVERGENCE_PROTOCOL.md` (written before the main comparison; amendment A1 recorded after it).
- `scripts/_colab_runtime.py`: optional `stage_files` in colab.yaml hash extra config into the key of
  one stage and the later ones only (test in tests/test_colab_runtime.py); stages 01-17 keep their keys.
- Tests: tests/test_trajectory.py (identical trajectories, known separation, regression to the mean
  in the reference, window-only reference, leakage-free features, series construction).
- Stages 01-17, their outputs and figures are unchanged.

## 2026-11-25 (b) — publication figures rebuilt (stage 16 → RESULTS_VERSION 3)

- 10 main figures (Fig01–Fig10) and 14 supplementary (FigS01–FigS14), all drawn at print size
  (7.0 in full width; 7–8 pt text) instead of 21 figures of 6.6–13.9 in that journals would shrink.
- New figures: choropleth maps of the 2025 rate, persistence in the top-6 list and LISA clusters
  (Fig03, boundaries vendored in `assets/peru_departments.json`, MPL-2.0); department × year rate
  heatmap with the priority lists framed (Fig04); national monthly series with one-month-ahead and
  issued forecasts (Fig08); learner × rule matrix of MAE changes with Holm marks (Fig09).
- Department names with their accents (Áncash, Apurímac, Huánuco, Junín, San Martín, Madre de
  Dios); SIDPOL types and features in English with the Spanish originals in the captions; en dashes
  in ranges, true minus signs; no truncated bars; captions no longer drawn inside the images
  (journal requirement) but kept in `captions.yaml`, `figure_index.csv` and
  `figures_with_captions.pdf` (one A4 page per figure).
- Layout is checked, not assumed: `_figstyle.layout_issues` fails a figure (check FIG-xx) when two
  texts overlap, a text enters another panel, a label covers a marker, a legend covers data or
  content leaves the figure; point and map labels are placed by `place_labels` (collision-free,
  leader lines). `figure_text.csv` lists every drawn string for the spelling review.

## 2026-11-25 — population denominator and widened scope (stages 01, 02 → RESULTS_VERSION 3)

- `population_total.csv` (INEI total population projected at 30 June, 25 units × 2018–2026,
  SHA-256 `3b9bfa82…`) added; config pins hash, 225 rows and source URL. New checks in stage 02:
  RATE-00 (hash), RATE-03 (rows), RATE-04 (every department × year), RATE-05 (same units as cases).
  The primary basis is now rates (`basis.json` primary = rates, LOAD = TASA_100K).
- Scope from the official dictionary ("Violencia contra la Mujer e Integrantes del Grupo
  Familiar"): CANTIDAD = number of cases; AÑO/MES = date of the act; no sex or age field.
  `scope.official_dictionary` holds the link, so QC-09 passes.
- Title and question widened to "registered cases of violence against women and family-group
  members"; rates described everywhere as registered cases per 100,000 inhabitants (glossary,
  figure labels, captions, REPORT.md, final_answer.yaml carries title and rate meaning).

## 2026-11-24 (b) — new research question and the 11 observations (RESULTS_VERSION 2)

Run for the first time on the official file (`Base_datos_DenunciasViolenciaMujer_Marzo2026.csv`,
SHA-256 `9f63a083…`, 194,425 rows, January 2018 – March 2026).

- Research question rewritten around stable/interpretable priorities and a fair forecasting
  competition (pipeline.yaml, sub-questions RQ0–RQ8, answer template filled by stage 17 in
  `rag/final_answer.yaml`).
- Obs. 1: hash, period, months and totals pinned in config.yaml and checked by stage 01.
- Obs. 2: `data_dictionary.yaml` (what a row and CANTIDAD are; scope = women and family-group
  members per the MININTER portal). The official dictionary was not reachable: skipped check.
- Obs. 3: primary denominator = total population; female 15+ refused without justification; a
  missing file makes the run count-based and labelled, never imputed.
- Obs. 4: Callao spelling unified; cell states observed / zero / not_recorded / residual; the rule
  detects "maltrato sin lesión" (retired 2019-08) and the Nov–Dec 2019 reclassification of
  "violencia física y psicológica" (retired 2019-12, 21 residual reports).
- Obs. 5: split fit 2018–2023 / validation 2024 / test 2025; forecasting fitted from 2021-01;
  successive origins Dec 2021–Dec 2024; issuance Dec 2025 and Mar 2026.
- Obs. 6: quantile classification as transparent reference; group sizes and excluded cells.
- Obs. 7: KW flagged circular; surrogate on real labels with fidelity on 2024 and 2025; centroids.
- Obs. 8: seasonal naive and 12-month mean always included; identical cells (FC-03); errors by
  department, type and period.
- Obs. 9: information audit (FC-04).
- Obs. 10: annual coverage over successive years; sum vs bias-corrected total reported.
- Figures: new Fig. 2 (recording changes), Fig. 20 (errors by department), Fig. 21 (counts vs rates,
  drawn when the denominator exists); figures renumbered 1–21.

## 2026-11-24 (a) — stage pipeline (RESULTS_VERSION 1 everywhere)

Rebuilt from the two legacy notebooks (`../legacy/notebooks/`) and the manuscript
(`../legacy/B08_VIOLENCE_AGAINST_WOMEN_PERU_ENG.pdf`) into 17 independent stages with declared
dependencies, logs, error records and RAG outputs, following the c17-2026 architecture and COLAB.md.

### Verified problems of the legacy material, and what the pipeline does instead

| # | Legacy | Root cause (verified) | Pipeline |
|---|---|---|---|
| 1 | Methods say clustering uses TASA_100K and TASA_MAX | The official notebook never computes them (0 occurrences in 54 cells); the audit script ran in PROXY mode (log counts) and the manuscript's PCA 60.11/76.84 %, silhouettes 0.4036/0.4787, bootstrap 0.4064 and H = 6911.10 match that PROXY output exactly | Stage 02 requires the INEI denominator; no rate without it |
| 2 | Columns mapped by position when names fail | The CSV header has a BOM and `AÑO` read as Latin-1 (`AÃ\x91O`), so name matching failed and the 8-column positional fallback was used | Names folded (accents, BOM, case); no positional fallback |
| 3 | DBSCAN eps fixed by inspecting the grid; K-Prototypes k fixed "by the visual elbow"; GMM searched 2–9 while the paper reports 20 | Hand-picked hyper-parameters | Explicit rules in `config.yaml` (noise cap, knee of the cost curve, full 2–20 grid, border flag) |
| 4 | Label-permutation test called "definitive evidence" | Shuffled labels on fixed points give silhouette ≈ 0 for any partition | Column-permutation null with refit (marginals kept); label test kept as a weak control |
| 5 | Kruskal-Wallis on the rate as support | The rate builds the clusters (circular) | Reported as internal coherence only |
| 6 | Surrogate fidelity 99.97 % | In-sample fidelity of a forest on its own training rows; in the notebook the forest predicts a TOTAL_CASOS quartile (cell 12) or median split (block Q1-C) while TOTAL_CASOS is itself an input, not the cluster label | Target = cluster label; fidelity also on held-out 2025 |
| 7 | "A three-month moving average beats XGBoost" | The regressors used year, month and label codes only (no lags), the moving average used the three preceding observed months: unequal information | Equal-information benchmark (H1 and multi-step); the legacy set-up replicated beside it |
| 8 | Conformal coverage 95.54 % | Constant width over cells that span orders of magnitude; calibration = last 20 % of unsorted training rows | Calibration on 2024, test on 2025, coverage by cell-size tercile, scaled score |
| 9 | Annual interval ±0.99 %, excluding the point sum | 1,251 cell errors simulated as independent | Moving-block bootstrap of national monthly errors; the independent version computed beside it; retrospective 2025 and Jan–Mar 2026 checks |
| 10 | Stress test T2 "silhouette rises to 0.588" | Silhouette of the contaminated set measures how separable the noise is | ARI on the real rows |
| 11 | Priority list "coincides fully" with the control | No uncertainty on the list | Bootstrap frequency of each department and Jaccard distribution |
| 12 | Text in red in figures; overlapping legends | Annotation colours set to series colours (`MDPI_RED`) | `_figstyle.py`: all text black, captions below every element |

The text contradictions found in the manuscript are listed in `config.yaml`
(`manuscript.internal_inconsistencies`) and written by stage 15.

At that point neither input file was available; version (b) above is the first run on the
official file.

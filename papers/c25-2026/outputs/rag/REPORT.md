# c25-2026 — research-question synthesis (full run, 2026-11-30T01:41:14+00:00)

**Title.** Territorial stratification and monthly forecasting of registered cases of violence against women and family-group members in Peru

**Research question.** How stable and interpretable are the territorial priorities derived from clustering the load of registered cases of violence against women and family-group members in Peru (2018-2025), once population size and changes in administrative recording are taken into account; and to what extent do machine-learning models improve monthly forecasts, and the coverage of their prediction intervals, relative to simple reference methods evaluated on the same observations?

**Rates.** registered cases per 100,000 inhabitants (not a percentage of victims, not unique persons)

**Decision rule.** supported = Holm-adjusted p < 0.05 with the claimed sign; contradicted = Holm p < 0.05 with the opposite sign; not_detected = otherwise, with interval and MDE, never equivalence; descriptive = no test; incomplete = an input (the population denominator) is missing.

## RQ0 — Data, scope and denominator

*Is the official January 2018 - March 2026 file the one analysed (hash, period, totals), what does a record represent, is the denominator compatible with the scope of the cases, and are zero, absent and discontinued cells kept apart?*

**Answer (answered).** File, period, totals and cell states verified; rates of registered cases per 100,000 inhabitants available.

- `RQ0-01` [descriptive] Official file verified: 194,425 rows, period 2018-01..2026-03, SHA-256 pinned, 2,538,277 registered cases 2018-2025 and 71,901 in 2026; checks failed: none. (`steps/01_data_qc/data_quality.json`)
- `RQ0-02` [descriptive] A row is a district x month x type aggregate; CANTIDAD counts registered cases, not persons or distinct women; the source covers women and family-group members (Law 30364) and has no sex or age of the victim; year and month are those of the act. Official data dictionary: https://www.datosabiertos.gob.pe/dataset/violencia-contra-la-mujer-e-integrantes-del-grupo-familiar-enero-2025. (`steps/01_data_qc/data_dictionary.yaml`)
- `RQ0-03` [descriptive] Cell states: {'observed': 10670, 'zero': 5230, 'not_recorded': 3880, 'residual': 20}; discontinued types: {'MALTRATO SIN LESION': '2019-08', 'VIOLENCIA FISICA Y PSICOLOGICA': '2019-12'}. (`steps/02_population_rates/modality_states.csv`)
- `RQ0-04` [descriptive] Denominator: primary = total population; rates complete: True. Clustering basis of this run: rates. (`steps/02_population_rates/denominator_status.json`)

> Caveat: Registered cases measure demand on the police system, not violence experienced; rates are not a share of victims.

## RQ1 — What changes when population is considered

*Which departments enter or leave the priority list when the same clustering is run on registered cases per 100,000 inhabitants instead of counts?*

**Answer (answered).** Population adjustment changes the lists (mean Jaccard 0.364).

- `RQ1-01` [descriptive] Counts vs rates priority lists: mean yearly Jaccard 0.364; 2025 changes {'AYACUCHO': 'rates_only', 'CUSCO': 'counts_only', 'HUANCAVELICA': 'counts_only', 'LIMA': 'counts_only', 'MADRE DE DIOS': 'rates_only', 'TUMBES': 'rates_only'}. (`steps/08_recording_intensity/population_comparison.csv`)

> Caveat: Rates still mix incidence with access to reporting.

## RQ2 — Consistency of the classification

*Do the groups and the priority list hold across algorithms, seeds and periods, against a transparent quantile classification, and beyond a marginal-preserving null?*

**Answer (supported).** Seed ARI 1.00, annual-refit ARI 0.85; against the strong null: supported. K-Means vs the quantile classification: ARI 0.70; K-Means vs Ward ARI 0.58 (GMM degenerate, see caveats); consecutive-year top-6 lists Jaccard 0.47.

- `RQ2-01` [supported] Partition exceeds the column-permutation null by 0.158 silhouette (Holm p = 0.0100). (`steps/06_partition_validation/null_tests.csv`)
- `RQ2-02` [descriptive] kmeans: k = 2, silhouette 0.292 / 0.363 / 0.344 (2018-2023 / 2024 / 2025), noise in 2025 0.0 %. (`steps/05_cluster_competition/comparison.csv`)
- `RQ2-03` [descriptive] quantile: k = 2, silhouette 0.244 / 0.325 / 0.314 (2018-2023 / 2024 / 2025), noise in 2025 0.0 %. (`steps/05_cluster_competition/comparison.csv`)
- `RQ2-04` [descriptive] gmm: k = 20, silhouette 0.015 / 0.088 / 0.117 (2018-2023 / 2024 / 2025), noise in 2025 0.0 %. (`steps/05_cluster_competition/comparison.csv`)
- `RQ2-05` [descriptive] ward: k = 2, silhouette 0.268 / 0.327 / 0.303 (2018-2023 / 2024 / 2025), noise in 2025 0.0 %. (`steps/05_cluster_competition/comparison.csv`)
- `RQ2-06` [descriptive] dbscan: k = 2, silhouette 0.427 / 0.415 / 0.391 (2018-2023 / 2024 / 2025), noise in 2025 0.9 %. (`steps/05_cluster_competition/comparison.csv`)
- `RQ2-07` [descriptive] kprototypes: k = 5, silhouette 0.204 / 0.279 / 0.273 (2018-2023 / 2024 / 2025), noise in 2025 0.0 %. (`steps/05_cluster_competition/comparison.csv`)
- `RQ2-08` [descriptive] K-Means seeds ARI 0.998; annual refits ARI 0.855; K-Means vs quantile classification ARI 0.705 (lists Jaccard 0.550). (`steps/08_recording_intensity/quantile_vs_kmeans.csv`)
- `RQ2-09` [descriptive] Top-6 priority lists change between consecutive years (mean Jaccard 0.467); departments in the list every fit year: 1; in >= 90 % of 2025 bootstrap lists: ['MOQUEGUA']. (`steps/07_temporal_stability/priority_by_year.csv`)

> Caveat: kmeans: k = 2 is the smallest admissible partition of its grid [2, 10], not a truncated search; two components are preferred to one (BIC difference 5,890). Silhouette chose k = 2, Calinski-Harabasz k = 2, Davies-Bouldin k = 10.
> Caveat: gmm: the BIC is lowest at the upper border k = 20 of [2, 20], jumps erratically between neighbouring k, and the silhouette on the fit rows is 0.015: no interior optimum, so GMM is reported as degenerate and left out of the agreement between algorithms.
> Caveat: ward: k = 2 is the smallest admissible partition of its grid [2, 10], not a truncated search; two components are preferred to one (BIC difference 5,890).

## RQ3 — Changes in administrative recording

*How much of the classification and of its drift is explained by types that stop being recorded, by the 2019 reclassification and by the number of district records (NUM_REGISTROS)?*

**Answer (answered).** Composition effect of retired types on the high-group share: 18.1 pp (all types) vs 22.4 pp (types recorded every year). Removing NUM_REGISTROS: 2025 ARI 0.96, priority-list Jaccard 1.00.

- `RQ3-01` [descriptive] Types retired from the records: {'MALTRATO SIN LESION': '2019-08', 'VIOLENCIA FISICA Y PSICOLOGICA': '2019-12'}; 16 residual cases after retirement. (`steps/02_population_rates/modality_states.csv`)
- `RQ3-02` [descriptive] High-group share changes 18.1 pp with all types and 22.4 pp with only the types recorded every year; cases of those types change 136.9 % over the same span, largely by absorbing the retired category. (`steps/07_temporal_stability/composition_drift.csv`)
- `RQ3-03` [descriptive] Without NUM_REGISTROS: 2025 ARI 0.956, priority Jaccard 1.000 (bootstrap mean 0.924). (`steps/08_recording_intensity/control_no_records.json`)

> Caveat: Composition effects must be removed before reading any trend in the high group.

## RQ4 — Interpretability

*Which variables determine the assignment of the real cluster labels, according to a surrogate whose fidelity is measured on later years, the centroids and the removal of each variable?*

**Answer (answered).** The assignment is explained by the load variables (TASA_100K first) and, through them, by the type of violence (Cramér's V 0.923).

- `RQ4-01` [descriptive] Surrogate trained on the real K-Means labels: fidelity 99.96 % (fit), 99.59 % (2024), 98.12 % (2025). (`steps/09_explainability/surrogate_fidelity.json`)
- `RQ4-02` [descriptive] Top driver: TASA_100K; largest centroid separation: TASA_100K; most disruptive removal: without TASA_MAX; Spearman SHAP-permutation 0.913. (`steps/09_explainability/importance_consensus.csv`)
- `RQ4-03` [descriptive] Cramér's V between the high group and type: 0.923; with department: 0.261 (2025). (`steps/11_equity/equity_tests.csv`)

> Caveat: The surrogate explains the partition, not the causes of violence; KW on LOAD is circular and is not evidence.

## RQ5 — Spatial and group context

*Are departmental loads spatially autocorrelated, and do department or type add information to the high-load assignment beyond the load itself?*

**Answer (answered).** Departmental loads are spatially autocorrelated. Department/type increments are descriptive; repeated panel observations and penalised fits do not justify the previous chi-square significance claims.

- `RQ5-01` [supported] departmental loads are spatially autocorrelated: effect 0.2301, Holm p = 0.0397. (`steps/14_statistical_inference/claims_tests.csv`)
- `RQ5-02` [descriptive] REGION adds information beyond the load: effect 0.0929, Holm p = n/a. (`steps/14_statistical_inference/claims_tests.csv`)
- `RQ5-03` [descriptive] MODALIDAD adds information beyond the load: effect 0.0288, Holm p = n/a. (`steps/14_statistical_inference/claims_tests.csv`)

> Caveat: Weights from approximate capital coordinates; contiguity weights remain a sensitivity check.

## RQ6 — Fair forecasting competition

*With the same information (no value of the month being forecast) and on exactly the same observations, does any learner reduce the monthly error of the same-month-last-year rule and of the 12-month historical mean, overall and by department, type and period?*

**Answer (answered).** With equal information and identical cells: one month ahead, some learner beats seasonal_moving_average_3, seasonal_naive but none beats historical_mean_12m, moving_average_3, and some learner is worse than moving_average_3; twelve months ahead, some learner beats seasonal_moving_average_3 but none beats historical_mean_12m, moving_average_3, seasonal_naive.

- `RQ6-01` [supported] one month ahead, 2025: 8 of 20 learner-reference comparisons favour the learner and 1 favour the reference after Holm; learners beat the same-month-last-year rule in 3 of 5 comparisons and the 12-month mean in 0 of 5. (`steps/14_statistical_inference/forecast_tests.csv`)
- `RQ6-02` [supported] horizons 1-12 jointly from Dec 2024: 3 of 20 learner-reference comparisons favour the learner and 0 favour the reference after Holm; learners beat the same-month-last-year rule in 0 of 5 comparisons and the 12-month mean in 0 of 5. (`steps/14_statistical_inference/forecast_tests.csv`)
- `RQ6-03` [supported] Information audit: no feature reads the month forecast or later (check FC-04); every method is scored on the same cells (FC-03). (`steps/12_forecast_models/info_audit.csv`)
- `RQ6-04` [descriptive] Best learner / best reference MAE ratio: 1.040 (one month, 2025), 0.896 (12 months from Dec 2024); learners win in 3 departments (one month, 2025). (`steps/12_forecast_models/metrics_by_group.csv`)
- `RQ6-05` [descriptive] Manuscript protocol replicated: 3-month mean MAE 22.01 vs XGBoost without lags 37.16: the gap reflects unequal information. (`steps/12_forecast_models/legacy_protocol_metrics.csv`)

> Caveat: Every method over-predicted 2025 (mean bias 5.1 to 23.7 cases per cell, one month ahead), a year in which registered cases changed -9.7 %.

## RQ7 — Reliability of the intervals

*Do intervals fitted, calibrated and evaluated on separate periods reach their nominal coverage per cell and, accounting for dependence between months and territories, for the national annual total in successive years and in January-March 2026?*

**Answer (answered).** Cell intervals reach 95.4 % overall (nominal 95 %) with a 13.7 pp spread across cell sizes; annual intervals calibrated only on earlier years contained the observed eligible subtotal in 0/3 years (block) and 0/3 (independent cells).

- `RQ7-01` [descriptive] Cell intervals (method selected on 2023, refit 2021-2023, calibrated 2024, evaluated 2025): coverage 95.4 % constant width, 95.0 % scaled width; coverage range across cell sizes 13.7 pp and 13.3 pp. (`steps/13_forecast_uncertainty/conformal_cells.csv`)
- `RQ7-02` [descriptive] Annual eligible subtotals (2023, 2024, 2025): observed inside the block interval in 0/3 years and inside the independent-cells interval in 0/3. (`steps/13_forecast_uncertainty/annual_coverage.csv`)
- `RQ7-03` [descriptive] Retrospective Dec 2025 simulation for Jan-Mar 2026: total error 21.4 % for the operational method (seasonal_moving_average_3, chosen before the reserved calibration year); lowest cell error: ridge. (`steps/13_forecast_uncertainty/nowcast_check.csv`)
- `RQ7-04` [descriptive] 2026 (retrospective Mar 2026 simulation; full observed months plus eligible future pairs): sum 311,718, bias-corrected 282,719, nominal 95 % block range, without a coverage guarantee, 279,090-290,967 (seasonal_moving_average_3). (`steps/13_forecast_uncertainty/annual_interval.json`)
- `RQ7-05` [descriptive] The 2026 total depends on the method: 252,911 to 311,718 across the nine methods (21.4 % of the median). (`steps/13_forecast_uncertainty/annual_interval.json`)

> Caveat: Only three annual checks are available. Method choice precedes the reserved calibration year. Coverage is empirical and may fail; no operational 95% guarantee. Full and eligible totals are reconciled separately. Simulated origins do not prove real-time data availability.

## RQ8 — Agreement between manuscript and evidence

*Which numbers of the submitted manuscript are reproduced, which differ, and which statements contradict each other or the source?*

**Answer (answered).** Data volumes are reproduced; clustering and forecasting numbers differ because the manuscript mixed bases and protocols (see the audit table).

- `RQ8-01` [descriptive] Manuscript numbers: 17 reproduced, 16 discrepant, 0 not computed (of 33). (`steps/15_manuscript_audit/manuscript_vs_pipeline.csv`)
- `RQ8-02` [descriptive] 17 statements contradict each other or the source. (`steps/15_manuscript_audit/internal_inconsistencies.yaml`)


## Stages

| stage | status | checks | seconds |
|---|---|---|---|
| 01_data_qc | ok | 10 ok / 0 failed / 0 skipped | 4.4 |
| 02_population_rates | ok | 9 ok / 0 failed / 0 skipped | 2.3 |
| 03_descriptives | ok | 0 ok / 0 failed / 0 skipped | 0.3 |
| 04_features_split | ok | 2 ok / 0 failed / 0 skipped | 0.3 |
| 05_cluster_competition | ok | 1 ok / 0 failed / 0 skipped | 156.4 |
| 06_partition_validation | ok | 0 ok / 0 failed / 0 skipped | 751.3 |
| 07_temporal_stability | ok | 0 ok / 0 failed / 0 skipped | 24.0 |
| 08_recording_intensity | ok | 1 ok / 0 failed / 0 skipped | 6.8 |
| 09_explainability | ok | 0 ok / 0 failed / 0 skipped | 25.6 |
| 10_spatial | ok | 0 ok / 0 failed / 0 skipped | 9.0 |
| 11_equity | ok | 1 ok / 0 failed / 0 skipped | 0.3 |
| 12_forecast_models | ok | 7 ok / 0 failed / 0 skipped | 145.4 |
| 13_forecast_uncertainty | ok | 4 ok / 0 failed / 0 skipped | 3.3 |
| 14_statistical_inference | ok | 0 ok / 0 failed / 0 skipped | 51.7 |
| 15_manuscript_audit | ok | 0 ok / 0 failed / 0 skipped | 0.3 |
| 16_figures | ok | 24 ok / 0 failed / 0 skipped | 86.3 |

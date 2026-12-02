CURRENT REVISION A3 (2026-11-27) — replaces the A2 point-forecast rule; A2 is kept as a sensitivity.
The earlier sections document the analysis history, not a new preregistration.

• Selection: targets T-23..T-12, inner model fitted through T-24 (unchanged from A2).
• Calibration errors: model fitted on targets through T-12, scored on T-11..T (unchanged from A2).
• Point forecasts of T+1..T+12 (A3, primary): the selected configuration refitted on every
  target through T, as in split-conformal practice (calibrate a model that never saw the
  calibration year, refit for the final forecast). Under A2 the T-12 fit was frozen for the
  test year, so its forecasts were one year older than the reference rules they were compared
  with (random forest MAE 0.270 vs 0.137 at December 2022). A2 stays in
  a2_sensitivity_*.csv. Neither rule reuses the selection year for calibration.
• Collapse diagnostic: the number of non-zero coefficients of the final linear fits is exported;
  when the selected learner has none, its forecast is the 12-month mean plus a constant and the
  report says so (the selection then preferred the null model).
• (A2 text, retained for the record) Final fitted model: targets through T-12, frozen during
  calibration and test. Calibration: T-11..T; evaluation: T+1..T+12.
• Example: for T=December 2022, selection is 2021, calibration is 2022,
  and evaluation is 2023. The inner fit ends in 2020; final fit ends in 2021.
• Frozen type-state inference uses only data through December 2020. This
  taxonomy is available at all fitted-model cutoffs; earlier training rows
  are reconstructed retrospectively with that taxonomy and current population.
• Predictive ranges are exploratory, not coverage-guaranteed. One independent
  annual calibration path is resampled jointly across departments in blocks
  of 3 horizons, with lengths 1 and 6 reported separately. This assumes
  transferable residual behaviour across horizons/years; keep poor coverage.
• A1 per-pair means/bounds, original point forecasts, residuals, seeds,
  selected models and chronology are exported. Only the preselected model's
  performance supports operational comparison; test-set best is descriptive.
• DQ4 scenarios address DQ1-DQ2. Forecast sensitivity is restricted to interval
  block length, not all scenarios. SHAP is predictive attribution, not causality.
• All previously examined periods remain retrospective. Further changes after
  this run must be recorded; do not optimize against these test outcomes.

# Protocol: divergence of departmental trajectories (stages 18-23)

Status: written on 2026-11-27, **before** the main comparison of stages 19-22 was
run, and recorded in `divergence.yaml`. It is **not** a pre-registration made
before any exploration:

- an exploratory diagnostic (similarity in 2021-2022, distances in 2023-2025,
  a 2021 -> 2022 comparison) was computed on 2026-11-26 and shown to the authors;
  stage 18 reproduces it and labels it exploratory;
- the 2023-2025 data were already used by stages 03-17 (cell-level clustering and
  forecasting). No part of 2018-2025 is an unseen test set. January-March 2026
  was already examined in stage 13 and is too short for 12-month divergence;
  those partial months are excluded from the extension.

The original extension was separate from stages 01-17. Revision A2 also restores
the earlier corrected base (frozen category rules, independent uncertainty
selection and missingness sensitivity). Re-run the complete pipeline; do not
combine the previous outputs with this revision.

## 1. Question and type of study

> To what extent do the trajectories of registered cases of violence against women
> and family-group members diverge between initially similar Peruvian departments,
> and can machine-learning models anticipate that divergence better than
> conventional methods, given population size and changes in recording?

Descriptive and predictive. Differences between departments are not attributed
to causes; a change in registered cases is not read as an equal change in
violence; SHAP values describe what a forecasting model uses, not causes.
Stability, no improvement and inconclusive results are valid answers.

## 2. Data audit (stage 18)

- Unit: department (25: 24 departments with Lima as one unit, plus Callao) x
  calendar month; source rows are district x month x type (MININTER SIDPOL),
  aggregated by stage 02 into department x type x month cells with a state:
  `observed`, `zero` (type recorded, no published row: inferred zero),
  `not_recorded` (type no longer recorded) and `residual` (a few reports under a
  retired type).
- Period: January 2018 - March 2026; 2026 is partial (three months) and is
  never treated as a year. The study ends in December 2025.
- Population: INEI total population projected at 30 June (`population_total.csv`),
  one value per department and year, held constant within the year. Only the
  current vintage of the projections is available, not the projections that
  existed at each origin, so every exercise is retrospective, not a
  reproduction of real-time operation.
- Types: "ill-treatment without injury" (to July 2019) and "physical and
  psychological violence" (to November 2019) are retired; every window of the
  primary design starts in 2021 or later, after both retirements.

## 3. Series

y(d, t) = log(1 + r(d, t)), with r = registered cases per 100,000 inhabitants
in month t (department total of the types recorded in that month). Monthly
rates have a median of about 81 and range from about 6 to 290 (stage 18 audit; this
sentence first said "roughly 20 to 150" and was corrected after the audit), so
log(1 + r) is close to log(r) except at the lowest rates: a difference of 0.10
between two departments means one rate is about 10.5 % higher than the other. Distances are therefore gaps between rates on a ratio scale; a
50 % increase of a distance is **not** a 50 % increase of violence or of cases.

## 4. Similarity, divergence, selection

For each origin T (a December), the similarity window W is the 24 months
ending at T and the divergence window P the 12 months after T.

- Primary similarity: D_W(a, b) = root mean square of y(a, t) - y(b, t) over W
  (typical proportional gap between the two monthly rate series; it combines
  level, trend and seasonality).
- Alternative (level and shape): D^2 = L^2 + S^2 exactly, with L the mean gap
  (level) and S the standard deviation of the monthly gap (shape: diverging
  trends, different seasonality, month-to-month noise). Sensitivity S04 selects
  on S (parallel trajectories regardless of level).
- Divergence: dD = D_P - D_W (log-ratio units), with its level and shape parts.
- Selection (fixed before seeing P): the 30 pairs (lowest 10 %) of the 300
  pairs by D_W, using W only. Sensitivity: lowest 20 %, and each department's
  nearest neighbour.
- All 300 pairs are exported for every origin, not only the selected ones.

Origins: December 2022 (W = 2021-2022, P = 2023), December 2023 (W = 2022-2023,
P = 2024), December 2024 (W = 2023-2024, P = 2025). December 2021 needs a window
that contains 2020 (lockdown) and is a separate sensitivity (S01). Consecutive
origins overlap (the P of one origin is inside the W of the next), so they are
three views of one history, not three independent replications.

## 5. Regression to the mean: reference model (stage 20)

Choosing the most similar pairs selects pairs whose W distance is small partly
by chance, so their distance grows afterwards even when nothing changes. A
comparison between two observed years cannot separate this from real
divergence, so the reference is a simulation of "no structural change" whose
parameters are estimated on W only, with the selection repeated inside every
replicate:

- R1 (stable levels): y = mu_d + s_m + e; every department keeps its W mean;
  s_m is a seasonal profile common to all departments (estimated on W).
- R2 (continued trends): y = mu_d + beta_d t + s_m + e; the W linear trend of
  every department continues through P.
- e: residuals of W, resampled in moving blocks of 3 months, the same months for
  all 25 departments at once. This keeps short temporal dependence and the
  common movements between departments (a national shock hits every department
  in the same simulated month). Department-specific seasonality is not modelled
  (two observations per calendar month are too few) and enters as noise.
- Per replicate: simulate 36 months, compute D_W*, select the lowest 10 % by
  D_W*, compute D_P* and the mean dD* over the selected pairs.
- Reported: observed mean dD of the selected pairs, reference mean and 95 %
  range of mean dD*, and the share of replicates with mean dD* >= observed
  ("reference percentile"). This is a model-based comparison under explicitly
  stated assumptions, not a design-based p-value; no correction across origins is
  attempted because the origins overlap.
- Per pair: a selected pair is flagged when its dD exceeds the 95th percentile
  of dD* among selected pairs (pooled over replicates). Flags share departments
  and are counted descriptively.
- If R1 and R2 disagree, the result is reported as dependent on the assumption.

## 6. Forecasting (stage 21)

- Target: y(d, t). Pooled direct models over the 25 departments, one model per
  family and origin, horizon h = 1..12 as a feature.
- Features at forecast origin s (all from months <= s): y(s), y(s-1), y(s-2),
  mean of the last 3 and 12 months, slope of the last 12 months, y(s+h-12)
  (seasonal lag, always <= s), month of the target (sine, cosine), h. The model
  predicts y(s+h) - mean12(s); lags enter relative to mean12(s). Scaling is
  fitted inside each model on the training rows of that origin.
- Training rows at origin T: every origin s from December 2019 with s + h <= T
  (the training window differs from the similarity window W; it contains 2020).
- Hyperparameters: small grid per family, chosen on the 12 months before T
  (multi-step from T - 12, model trained on targets <= T - 12), then refitted on
  all rows <= T.
- Protocols, never mixed: MS = forecasts for T+1..T+12 issued at T; H1 = one
  month ahead for every month of P, with lags updated by observed months but the
  model fitted at T.
- Learners: ridge, lasso, random forest, XGBoost, LightGBM (the families of
  stage 12, refitted from scratch; no stage 04/12 feature or model is reused,
  since those were fitted on 2018-2023).
- Reference rules: seasonal naive y(t-12), mean of the last 12 months, last
  value. Separation references: "stable distance" (D_P = D_W) and the R1
  expectation of D_P for the pair.
- Separation: D_P-hat(a, b) = RMS over P of the forecast gap. Metrics: MAE of
  y and of the rate (per 100,000) per series; MAE of D_P-hat for the 30
  selected pairs and for all 300 pairs; Spearman correlation between predicted
  and observed dD over all pairs (ranking). Percentage errors are not used.
- Intervals for D_P: draws of whole calibration error matrices (the 12 x 25
  errors of the selection year, resampled in blocks of 3 horizons, all
  departments together), so the two forecasts of a pair keep their dependence;
  90 % interval of D_P per pair; coverage and width reported. The calibration
  year is also the hyperparameter-selection year (stated as a limitation).
- With 3 overlapping origins and 25 series the comparison is descriptive: means
  per origin and the number of origins in which a learner beats every
  reference; no p-values.

## 7. Sensitivity (stage 22)

S01 origin December 2021 (window with 2020); S02 window 12 months; S03 window
36 months (origins 2023 and 2024 only); S04 shape similarity; S05 lowest 20 %;
S06 nearest neighbour; S07 counts instead of rates; S08 inferred zeros imputed
from the past 12 months of the same department and type (absent rows treated as
unknown instead of zero); S09 residual reports of retired types included; S10
psychological and physical violence only. Leave-one-department-out for the
primary design. Types: monthly when the median department-month count
(2021-2025) is at least 10, quarterly when the median department-quarter count
is at least 10, otherwise annual description only. No type is combined with
another to change a result.

## 8. Explainability (stage 21)

SHAP (tree models) or exact linear attributions (ridge, lasso) of the MS model
that the inner validation selects at the December 2024 origin: (i) mean |SHAP|
per feature over departments and horizons (what the forecast of a department
uses); (ii) for each selected pair, the decomposition of the predicted mean gap
over P into the gap of the last-12-month means plus the difference of the
feature attributions of the two departments (exact for the mean gap; the RMS
distance itself is not additive). Neither is the SHAP of stage 09, which
explains cluster labels.

## 9. What is primary and what is exploratory

Primary: origins 2022-12, 2023-12, 2024-12; D_W/D_P/dD; R1 and R2 reference
comparisons; MS separation metrics against "stable distance" and the R1
expectation. Secondary: H1, intervals, SHAP, sensitivity S01-S10,
leave-one-out, types. Exploratory: the 2026-11-26 diagnostic (stage 18
reproduction) and anything computed for a single pair.

## 10. Checks

Stage checks (TJ-*, DV-*, RF-*, FD-*) and unit tests cover: 25 units with Lima
unified and Callao separate; no duplicate department-months or pairs;
rate = cases / population x 100,000; window dates (W <= T < P); selection
unchanged when the data after T are altered; features unchanged when data after
the forecast origin are altered; every method scored on the same rows;
simulation parameters taken from W only and selection repeated inside every
replicate; synthetic panels with identical trajectories, stable noisy
trajectories and a known separation.

## 11. Amendments (recorded after the first full run)

- **A1 (2026-11-27, stage 21, after seeing the first separation results).** Section 6
  defines D_P-hat as the RMS over P of the gap between two point forecasts. Point
  forecasts are conditional means: their gap omits the month-to-month variation that the
  observed D_P contains, so this estimator is biased low by construction (Jensen's
  inequality), which favours the "stable distance" rule and the noisy reference rules
  (seasonal naive, last value) for a reason unrelated to anticipation. Stage 21 therefore
  also reports, for every MS method, the predictive mean of D_P: the mean over joint
  draws of RMS(forecast path + calibration errors of that method). The protocol estimator
  stays in the tables (`estimator = rms_of_point_forecasts`) and both are reported; A1 was
  added after the first results were seen and is labelled as such.
- **Note on H1 separation.** H1 forecasts use the observed months of P, so their
  separation is not an anticipation of P; H1 separation rows are reported for
  completeness only. DQ3 is answered with MS.
- **A3 (2026-11-27, stage 21, after the A2 run).** Point forecasts come from the selected
  configuration refitted through the origin; selection and calibration are unchanged from A2.
  Motivation: A2 compared learners whose parameters stopped at T-12 with rules that use data
  through T. A2 is reported as a sensitivity (`a2_sensitivity_*.csv`). Decided after seeing
  both A2 and earlier results: these are not blind tests.

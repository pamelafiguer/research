# Divergence of departmental trajectories: report (full run)

**Question.** To what extent do the trajectories of registered cases of violence against women and family-group members diverge between initially similar Peruvian departments, and can machine-learning models anticipate that divergence better than conventional methods, given population size and changes in recording?

## DQ0 Data

25 departmental monthly series 2018-2025 (Lima unified, Callao separate), rates per 100,000 with the INEI total population; 2026 partial and unused; retired types absent from every primary window; retrospective exercise (current population vintage only)

## DQ1 Similarity and distance (descriptive)

- Dec 2022: the 30 most similar pairs moved from D_W 0.108 to D_P 0.161 (mean dD +0.053; 83 % of them increased); all 300 pairs: mean dD +0.015; Spearman D_W-D_P 0.84
- Dec 2023: the 30 most similar pairs moved from D_W 0.118 to D_P 0.146 (mean dD +0.028; 70 % of them increased); all 300 pairs: mean dD -0.010; Spearman D_W-D_P 0.91
- Dec 2024: the 30 most similar pairs moved from D_W 0.119 to D_P 0.145 (mean dD +0.027; 67 % of them increased); all 300 pairs: mean dD -0.005; Spearman D_W-D_P 0.86

## DQ2 Against selection and noise (model-based references)

- Dec 2022, R1 stable levels: observed +0.053, reference mean +0.007 (95 % -0.015 to +0.038), share of replicates >= observed 0.003: above reference
- Dec 2022, R2 continued trends: observed +0.053, reference mean +0.033 (95 % +0.013 to +0.058), share of replicates >= observed 0.060: within reference
- Dec 2023, R1 stable levels: observed +0.028, reference mean +0.009 (95 % -0.010 to +0.033), share of replicates >= observed 0.067: within reference
- Dec 2023, R2 continued trends: observed +0.028, reference mean +0.027 (95 % +0.007 to +0.053), share of replicates >= observed 0.431: within reference
- Dec 2024, R1 stable levels: observed +0.027, reference mean +0.009 (95 % -0.006 to +0.033), share of replicates >= observed 0.068: within reference
- Dec 2024, R2 continued trends: observed +0.027, reference mean +0.046 (95 % +0.029 to +0.068), share of replicates >= observed 0.989: below reference

Summary: above R1 at 1 of 3 origins, above R2 at 0 of 3.

## DQ3 Anticipating the separation (descriptive)

- Dec 2022 (protocol estimator): learner chosen by the inner validation Lasso 0.105, best learner 0.076, best reference R2 expectation 0.060, stable distance 0.063
- Dec 2022 (predictive mean, A1): learner chosen by the inner validation Lasso 0.055, best learner 0.051, best reference Seasonal naive 0.055, stable distance 0.063
- Dec 2023 (protocol estimator): learner chosen by the inner validation Lasso 0.092, best learner 0.071, best reference Stable distance 0.038, stable distance 0.038
- Dec 2023 (predictive mean, A1): learner chosen by the inner validation Lasso 0.050, best learner 0.050, best reference Stable distance 0.038, stable distance 0.038
- Dec 2024 (protocol estimator): learner chosen by the inner validation Lasso 0.082, best learner 0.052, best reference Stable distance 0.048, stable distance 0.048
- Dec 2024 (predictive mean, A1): learner chosen by the inner validation Lasso 0.072, best learner 0.057, best reference Stable distance 0.048, stable distance 0.048

Summary: the learner chosen before the evaluation beats every reference in separation at 0 of 3 origins with the protocol estimator and 0 of 3 with the predictive mean (A1); in monthly accuracy (MS) at 1 of 3; interval coverage of D_P for that learner 53 %, 50 %, 40 % (nominal 90 %); the chosen learner had no non-zero coefficient (12-month mean plus a constant) at 3 of 3 origins; with the T-12 fit frozen (A2 sensitivity) it wins in monthly accuracy at 0 of 3.

## DQ4 Sensitivity of descriptions and reference comparisons

For descriptions and reference comparisons only, 73 % of scenario rows keep the primary verdict; leave-one-out share above R1 per origin: Dec 2022 100 %, Dec 2023 52 %, Dec 2024 20 %

- Serious threat: annual description
- Serious coercion: annual description
- Ill-treatment without injury: none
- Economic or patrimonial violence: monthly
- Physical violence: monthly
- Physical and psychological violence: none
- Psychological violence: monthly
- Sexual violence: annual description

## DQ5 Attribution (not causes)

all fitted feature attributions are zero; the forecast is its past-12-month mean plus a constant correction

## Limitations

- 2023-2025 had been examined before the protocol (stages 03-17 and an exploratory diagnostic); no period is an unseen test; January-March 2026 is too short for 12-month divergence
- only the current vintage of the INEI projections exists: retrospective, not real-time
- three origins with overlapping windows and 25 departments: comparisons are descriptive; reference percentiles depend on the R1 / R2 assumptions
- registered cases measure reports to the police, not violence; no cause is attributed to any difference
- amendment A1 (predictive-mean separation) was added after the first results and is labelled
- amendments A2 and A3 separate selection (T-23..T-12) from calibration (T-11..T, errors of a model fitted through T-12); A3 (primary) refits the selected model through T for the forecasts of T+1..T+12, A2 (sensitivity) keeps the T-12 fit. Both were added after earlier results: they are not the original protocol
- intervals are exploratory block-bootstrap predictive ranges, not guaranteed calibrated intervals: only one 12-month calibration path is available per origin; resampling blocks of horizons assumes transferable residual behaviour across horizons and years. Coverage and width are reported, including block lengths 1/3/6
- the full scenario sensitivity concerns DQ1-DQ2, not forecasting performance; predictive sensitivity here is restricted to interval block length. The share of agreeing scenarios is not a confidence probability
- SHAP explains model predictions and signed mean gaps, not the nonlinear RMS divergence or its causes

## Pending

- freeze the revised protocol before accessing genuinely unexamined data; January-March 2026 was already examined by stage 13, and any future evaluation must document the exact data availability and issue date
- optional future research: count models for sparse types, if data support them; not required to close this analysis

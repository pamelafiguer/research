# Protocol: forecasting system (stages 24-30)

The parameters (`forecast_system.yaml`) were fixed on 2026-11-27 before stages 24-29 were first
run; this text was written after that first run and records every change made since as an
amendment (section 9). Parameters: `forecast_system.yaml`; stage contracts:
`pipeline_forecast_system.yaml`; core functions: `_fsys.py` (unit tests: `tests/test_fsys.py`).

## 1. Question and type of study

Can a probabilistic forecasting system that is coherent across territorial levels and types of
violence, and adaptively calibrated, improve the accuracy and reliability of monthly forecasts of
registered cases of violence against women and family-group members relative to simple rules, and
at which levels? It is a retrospective, predictive comparison. It attributes no cause and is
independent of the manuscript objective (stages 01-17) and of the divergence extension (18-23).

All evaluation targets (January 2024 - December 2025) had been examined by earlier stages: no
period is an unseen test. The first unseen period is April-December 2026.

## 2. Hierarchy (stage 24)

Counts, not rates: only counts add up across levels, which reconciliation needs; a department's
rate per 100,000 follows from its forecast by dividing by its population. Period January 2020 -
December 2025 (the first month after the 2019 retirement of the two combined types). Bottom
series = 25 departments x 3 type groups (psychological; physical; other = economic, sexual,
serious threat, serious coercion): 75 cells. Aggregates: national (1), type groups (3),
departments (25): 104 series. States counted: observed and inferred zero (primary absence policy
of stage 02); residual cells of retired types excluded.

## 3. Rolling origins and base forecasts (stage 25)

Evaluation origins: every month from December 2023 to December 2024 (13 origins), horizons 1-12,
all observed. At every origin each series receives a path on y = log(1 + cases) from:
seasonal naive, 12-month mean, 3-month mean (rules); ETS with damped additive trend and additive
seasonality (one fit per series and origin); a pooled Poisson GLM per horizon with a 12-month-mean
exposure and a negative-binomial dispersion estimated by moments; a global LightGBM over all series
and horizons (target relative to the 12-month mean). Hyperparameters are fixed in the configuration
before the first run: there is no tuning and therefore no selection to leak. Global models are
refitted at every origin on rows whose target month is at or before the origin.

## 4. Foundation models (stage 26)

Chronos-Bolt (small) and Chronos-2, zero-shot, published weights, the raw counts of each series up
to the origin as context; the median becomes the point path. When the package or the weights are
not available the stage records why and the rest runs without them (they are then absent from the
results, which say so).

## 5. Predictive distributions and reconciliation (stage 27)

Paths = point path + residual paths of the same method at the 12 most recent origins whose 12
targets were all observed at the origin, resampled in blocks of 3 horizons with all series
together (cross-series and cross-horizon dependence kept); 500 draws; the same random choices for
every method at an origin. Reconciliation in counts of every draw: none (base), bottom-up, OLS,
structural WLS, MinT-shrink (covariance of the one-month-ahead residuals of every earlier origin,
Schäfer-Strimmer shrinkage towards the diagonal). Negative cells after projection are set to 0
and the hierarchy re-summed, so every reconciled draw is coherent and non-negative.

## 6. Scores and tests (stage 27)

Absolute error of the median, CRPS (exact for the empirical law of the draws), weighted interval
score (median + 11 central intervals), coverage of 80 % and 95 % intervals, by level and horizon,
and the same for the 12-month total of every series. Skill relative to the seasonal naive rule
without reconciliation. Diebold-Mariano tests of the CRPS per origin at horizons 1 and 3 (Newey-West
lag h-1, Harvey-Leybourne-Newbold correction, Student t with T-1 df), for the national series and
for all series scaled by their 2021-2022 seasonal variation, with Holm's correction within each
family. Longer horizons overlap too much across 13 origins and are reported descriptively.

## 7. Adaptive calibration (stage 28)

One-month-ahead forecasts issued every month from December 2021 to November 2025. Interval =
point +- radius from the absolute errors of the previous 12 issues: static split conformal (level
0.90) versus adaptive conformal inference (Gibbs and Candes, 2021), alpha updated after each
outcome with step gamma = 0.05 (primary; short sequences), 0.01 and 0.10 as sensitivity. Coverage,
width and the share of unbounded intervals over the issues of December 2023 - November 2025.

## 8. What is primary

Primary: CRPS skill by level (stage 27, raw residual paths) and the coverage of the static and
adaptive one-month-ahead intervals (stage 28, 12-issue window, gamma 0.05). Everything else is
secondary or sensitivity.

## 9. Amendments (recorded after the first full run of stages 24-28)

- **F1 (stage 27).** The first results showed that residual paths from 2022-2023 carry their mean
  error into 2024-2025 (registrations declined) and intervals under-cover. The same paths with each
  horizon's pool mean removed ("centred") are reported as a sensitivity only.
- **F2 (stage 28).** With a 12-issue window, ACI often asks for more coverage than 12 past errors
  support (unbounded intervals). The same rules with a 24-issue window are reported as a
  sensitivity on the same evaluated issues.
- **Implementation note (stage 27, before any reported number).** MinT-shrink first used the
  pooled multi-horizon residuals of the 12 pool paths; it was changed to the one-month-ahead
  residuals of every earlier origin, the standard MinT estimator, because the pooled residuals are
  dependent within a path and made the shrinkage intensity far too small (about 0.04).

## 10. Checks

FS-01..05 (hierarchy), FB-01..04 (leakage, training cutoff, completeness, seasonal naive),
FF-01..02 (foundation availability, context cutoff), FE-01..03 (coherence of every reconciled
draw, pools before the origin, same rows for every method), FA-00..02 (consecutive issues, radius
from earlier errors only, same issues for every rule), FIG-F01..07 (layout of every figure).

## 11. Amendments of v7 (F3-F8), declared before running v7

Declared on 2026-11-28, after the v6 Colab run had been seen and before any v7 code ran. The v6
results that motivated them: at horizons 1-3 Chronos-Bolt, Chronos-2 and the count GLM had the
lowest CRPS at every level, while over horizons 1-12 the 3-month mean was best; interval coverage
was poor, ACI left up to 29 % of national intervals unbounded, and 12-month totals were rarely
covered. Each amendment answers one of these points; none is a new attempt to make a method win,
and every one is reported whatever it shows. Parameters: `forecast_system.yaml`, key `v7`.

- **F3 (stage 27).** Diebold-Mariano at horizons 1, 2 and 3 of every method against EACH simple rule
  (seasonal naive, 12-month mean, 3-month mean), families "national" and "all series scaled", Holm
  within family. A method "beats the rules" at a horizon only if it beats all three.
- **F4 (stage 27, also used by 28 and 29).** Two combinations with no member chosen on the
  evaluation period: `ens_equal`, the mean of the log paths of every base and foundation method;
  `ens_select`, at each origin, horizon and level, the method with the lowest mean absolute log
  error over the last 12 origins whose target at that horizon was observed at the origin (fewer than
  6 such origins: equal weight). Both get residual pools and reconciliation like any method.
- **F5 (stage 26).** Chronos-2 using the hierarchy: `chronos_2_grouped`, multivariate inputs (national
  with the 3 type groups; each department with its 3 cells); `chronos_2_cross`, the 104 series of an
  origin in one batch with `cross_learning=True`.
- **F6 (stage 28).** Bounded adaptive one-month-ahead intervals by quantile tracking (the P part of
  conformal PID control): radius_{t+1} = max(0, radius_t + eta_t (miss_t - 0.10)), eta_t = 0.1 x the
  largest absolute error of the trailing 12 issues; starts at the static radius. 0.05 and 0.2 as
  sensitivity. Compared with the static rule and ACI on the same issues.
- **F7 (stage 27).** Split-conformal 80 % interval of each series' 12-month total from the 12 pool
  origins (log ratio of observed to forecast total); 95 % is not estimable from 12 scores.
- **F8 (stages 24, 25, 26, 29).** Prospective forecasts. The hierarchy now runs to March 2026; January-
  March 2026 serve only as history for one more origin, March 2026, and no evaluation target is after
  December 2025 (check FE-04). Stage 29 issues every method's forecasts for April 2026 - March 2027
  (base, OLS and MinT-shrink, median and 80/95 % ranges), stores them with SHA-256 hashes of the code,
  the configuration and the data, and `tools/evaluate_prospective.py` scores them once those months
  are published. Primary prospective comparison, fixed now: `ens_select` against every rule, CRPS at
  horizons 1-3 and 4-9 (April-December 2026), cells and departments. This is the first test of the
  system on data nobody has seen.

- **F9 (2026-11-30T00:06:02Z, after the freeze, before any score).** The files published after March
  2026 (extractions to May and to July 2026) count complaints, not modality records, and have no
  modality, so the primary comparison of F8 (cells and departments in modality-record units) stays
  pending until a modality file is published. Secondary evaluation, labelled "converted-unit,
  out-of-sample" and never "prospective": July 2026 extraction, April-June 2026 (h = 1-3; July is the
  last month of its extraction and enters only as a sensitivity), national and departmental levels,
  targets converted with the per-department ratio complaints / modality records of January
  2022-December 2025 (`tools/convert_complaints.py`; sensitivity: ratio +/- 2 monthly standard
  deviations). Full text and SHA-256 in AMENDMENT_F9.md.

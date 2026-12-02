# Forecasting system: report (full run)

**Question.** Can a probabilistic forecasting system that is coherent across territorial levels and types of violence, and adaptively calibrated, improve the accuracy and reliability of monthly forecasts of registered cases of violence against women and family-group members relative to simple rules, and at which levels?

## FQ0 (descriptive)
- 104 series (1 national, 3 type group, 25 department, 75 department × type), 2020-01 to 2026-03, 1,972,302 registered cases; coherent by construction (checks FS-01..05)

## FQ1 (descriptive forecast comparison (retrospective))
- National: best base method 3-month mean (CRPS skill 20.1 % vs seasonal naive); best combination 3-month mean + Base (20.1 %)
- Type group: best base method 3-month mean (CRPS skill 20.2 % vs seasonal naive); best combination 3-month mean + Base (20.2 %)
- Department: best base method Chronos-2 (cross-learning) (CRPS skill 16.8 % vs seasonal naive); best combination Chronos-2 (cross-learning) + OLS (17.4 %)
- Department × type: best base method Chronos-2 (cross-learning) (CRPS skill 17.5 % vs seasonal naive); best combination Chronos-2 (cross-learning) + OLS (18.9 %)
- National: best model Ensemble (equal weights) vs best rule 3-month mean: CRPS ratio 1.126
- Type group: best model Ensemble (equal weights) vs best rule 3-month mean: CRPS ratio 1.118
- Department: best model Chronos-2 (cross-learning) vs best rule 3-month mean: CRPS ratio 0.958
- Department × type: best model Chronos-2 (cross-learning) vs best rule 3-month mean: CRPS ratio 0.960
- foundation models: Chronos-Bolt (small), Chronos-2, Chronos-2 (grouped), Chronos-2 (cross-learning)

## FQ2 (descriptive forecast comparison (retrospective))
- National: median CRPS change from reconciliation over methods Bottom-up -3.3 %, MinT-shrink -3.4 %, OLS -0.3 %, WLS (structural) -1.2 %
- Type group: median CRPS change from reconciliation over methods Bottom-up -3.4 %, MinT-shrink -3.6 %, OLS -0.1 %, WLS (structural) -1.4 %
- Department: median CRPS change from reconciliation over methods Bottom-up -1.2 %, MinT-shrink -0.5 %, OLS +0.8 %, WLS (structural) +0.1 %
- Department × type: median CRPS change from reconciliation over methods Bottom-up +0.0 %, MinT-shrink +0.5 %, OLS +0.9 %, WLS (structural) +0.8 %

## FQ3 (empirical coverage (no guarantee))
- National monthly: 80 % intervals cover 21.8 %-89.7 %, 95 % intervals 44.9 %-97.4 % across methods
- Type group monthly: 80 % intervals cover 21.4 %-86.8 %, 95 % intervals 36.5 %-97.0 % across methods
- Department monthly: 80 % intervals cover 45.7 %-77.4 %, 95 % intervals 59.2 %-89.5 % across methods
- Department × type monthly: 80 % intervals cover 49.6 %-75.1 %, 95 % intervals 65.6 %-87.4 % across methods
- National 12-month totals: 95 % coverage 7.7 %-92.3 % across methods (13 overlapping origins); mean absolute percentage error of the median 7.7 %-11.4 %
- Amendment F1 (centred residual paths, sensitivity): national monthly 95 % coverage 50.6 %-98.7 %, 12-month totals 0.0 %-92.3 %

## FQ4 (empirical coverage (no guarantee))
- National: static coverage 88.2 % (gap 5.3 pp); ACI coverage 88.2 % (gap 2.9 pp, 19.1 % unbounded)
- Type group: static coverage 89.4 % (gap 4.1 pp); ACI coverage 88.2 % (gap 3.2 pp, 13.9 % unbounded)
- Department: static coverage 91.6 % (gap 4.1 pp); ACI coverage 90.1 % (gap 2.9 pp, 9.1 % unbounded)
- Department × type: static coverage 92.1 % (gap 4.1 pp); ACI coverage 90.5 % (gap 3.1 pp, 9.9 % unbounded)
- Amendment F2 (24-issue window): ACI gap National 3.7 pp (6.9 % unbounded), Type group 3.1 pp (4.6 % unbounded), Department 2.9 pp (2.9 % unbounded), Department × type 3.0 pp (3.2 % unbounded)

## FQ5 (Diebold-Mariano with Holm (low power))
- national, h = 1: 2 of 59 comparisons better than seasonal naive after Holm, 0 worse
- national, h = 3: 0 of 59 comparisons better than seasonal naive after Holm, 4 worse
- all series scaled, h = 1: 55 of 59 comparisons better than seasonal naive after Holm, 1 worse
- all series scaled, h = 3: 51 of 59 comparisons better than seasonal naive after Holm, 1 worse
- F3 all series scaled, h = 1: better than all three rules after Holm: none
- F3 all series scaled, h = 2: better than all three rules after Holm: none
- F3 all series scaled, h = 3: better than all three rules after Holm: none
- F3 national, h = 1: better than all three rules after Holm: none
- F3 national, h = 2: better than all three rules after Holm: none
- F3 national, h = 3: better than all three rules after Holm: none

## F4 (combinations (amendment F4))
- National: Ensemble (equal weights) rank 2 of 12 (CRPS skill 10.1 %), Ensemble (selected) rank 8 of 12 (CRPS skill 1.3 %)
- Type group: Ensemble (equal weights) rank 2 of 12 (CRPS skill 10.8 %), Ensemble (selected) rank 9 of 12 (CRPS skill 1.1 %)
- Department: Ensemble (equal weights) rank 2 of 12 (CRPS skill 16.1 %), Ensemble (selected) rank 7 of 12 (CRPS skill 8.7 %)
- Department × type: Ensemble (equal weights) rank 2 of 12 (CRPS skill 16.8 %), Ensemble (selected) rank 5 of 12 (CRPS skill 13.0 %)
- ens_select choices at the evaluation origins: Chronos-2 (cross-learning) 28 %, 12-month mean 27 %, Chronos-Bolt (small) 27 %, 3-month mean 11 %, Chronos-2 4 %

## F5 (Chronos-2 with the hierarchy (amendment F5))
- Chronos-2: CRPS skill National 1.6 %, Type group 3.6 %, Department 9.9 %, Department × type 10.4 %
- Chronos-2 (grouped): CRPS skill National -0.2 %, Type group 1.2 %, Department 11.3 %, Department × type 12.4 %
- Chronos-2 (cross-learning): CRPS skill National 8.7 %, Type group 9.4 %, Department 16.8 %, Department × type 17.5 %

## F6 (bounded adaptive intervals (amendment F6))
- National: coverage 92.7 %, gap 5.3 pp, unbounded 0.0 %
- Type group: coverage 94.3 %, gap 6.9 pp, unbounded 0.0 %
- Department: coverage 92.8 %, gap 5.1 pp, unbounded 0.0 %
- Department × type: coverage 93.4 %, gap 5.8 pp, unbounded 0.0 %

## F7 (conformal 12-month totals (amendment F7))
- National: 80 % conformal totals cover 0.0 %-100.0 % across methods
- Type group: 80 % conformal totals cover 43.6 %-100.0 % across methods
- Department: 80 % conformal totals cover 59.4 %-89.8 % across methods
- Department × type: 80 % conformal totals cover 62.1 %-85.0 % across methods

## FQ6 (prospective forecasts, not yet scored (amendment F8))
- frozen 2026-11-30T01:59:08+00:00 (valid), origin 2026-03, targets 2026-04 to 2027-03, 12 methods
- national 12-month total (sum of monthly medians, base): Ensemble (selected) 257,029, Ensemble (equal weights) 254,044, 3-month mean 268,038, Chronos-Bolt (small) 235,406 (monthly medians do not add to the median of the total)
- primary comparison once published: ens_select vs every rule, CRPS at horizons 1-3 and 4-9, cells and departments

## Limitations

- retrospective: evaluation targets 2024-2025 had been examined by stages 03-23; no period is unseen
- 13 rolling origins with overlapping 12-month windows; tests only at horizons 1 and 3
- registered cases measure reports to the police, not violence; no cause is attributed
- predictive distributions from each method's own residual paths: they assume the errors of 2022-2023 transfer to 2024-2025, which the coverage results contradict
- amendments F1 (centred paths) and F2 (24-issue ACI window) were added after the first results and are labelled as sensitivity; F3-F8 were declared after the v6 results and before running v7
- inferred zeros count as 0 (primary absence policy); 10-12 cells average fewer than 10 cases a month

## Pending

- score the frozen forecasts of stage 29 with tools/evaluate_prospective.py once April-December 2026 are published (first unseen period; primary comparison fixed in the protocol)
- foundation models on Colab if they did not run (stage 26)

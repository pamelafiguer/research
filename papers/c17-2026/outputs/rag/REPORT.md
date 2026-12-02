# c17-2026 — research-question synthesis (full run, 2026-11-21T03:50:33+00:00)

**Research question.** How much forecast skill over local climatology do gradient-boosting ensembles, an LSTM and a Temporal Fusion Transformer provide for hourly air temperature at Huayao (Central Andes) at lead times of 1-720 h under a leakage-free operational protocol, and how do this skill and the calibration of their prediction intervals vary with lead time?

**Decision rule.** supported = Holm-adjusted p < 0.05 (DM-HLN p for the single main comparison); not_detected = otherwise, reported with its 95 % window CI and MDE, never as equivalence; descriptive = no test; new_analysis = stage 12 (not in the original submission).

## RQ0 — Operational validity

*Do the forecasts use only information available at the forecast origin (observations up to t0 - 1 h, calendar and the training climatology)?*

**Answer (supported).** Yes. All forecasts depend only on information available at t0: corrupting the future in five ways never changed a forecast, while every deliberate leak was detected.

- `RQ0-01` [supported] Every operational model kept its 720 forecasts bitwise identical in 1485 of 1485 corrupted-future cases. (`steps/10_leakage_audit_models/test_antifuga_modelos.csv`)
- `RQ0-02` [supported] The test detected all three deliberate leaks (off-by-one at t0, future oracle, C1 exogenous oracle), so it has power to find leakage. (`steps/04_operational_audit/test_antifuga_referencias.csv`)

> Caveat: Bitwise identity is verified on the 33 distinct evaluation origins, not on every hour.

## RQ1 — Thermal-anomaly decomposition

*Does predicting the anomaly with respect to the training month-hour climatology, instead of absolute temperature, change the error of the same model under C0, globally and by lead-time band?*

**Answer (not_detected).** Global effects on test MAE (negative = helps): anomaly target (vs absolute TT): -0.0055 °C, Holm p = 1.000 (not detected). No factor has a statistically detectable global effect with 12 test windows: the data show neither a gain nor a loss of accuracy from it (see each interval and MDE).

- `RQ1-01` [not_detected] anomaly target (vs absolute TT), all lead times (1-720 h): effect on MAE -0.0055 °C (95 % CI [-0.0186, +0.0072], Holm p = 1.000) — no detectable effect (95 % CI [-0.019, +0.007] °C; minimum detectable effect ≈ 0.021 °C); this is not evidence of equivalence. (`steps/15_statistical_inference/tables/T5_ablation_effects_CI.csv`)
- `RQ1-02` [not_detected] anomaly target (vs absolute TT), 1-24 h: effect on MAE -0.0234 °C (95 % CI [-0.1104, +0.1145], Holm p = 1.000) — no detectable effect (95 % CI [-0.110, +0.115] °C; minimum detectable effect ≈ 0.194 °C); this is not evidence of equivalence. (`steps/15_statistical_inference/tables/T5_ablation_effects_CI.csv`)
- `RQ1-03` [not_detected] anomaly target (vs absolute TT), 25-72 h: effect on MAE +0.0339 °C (95 % CI [-0.0016, +0.0772], Holm p = 0.857) — no detectable effect (95 % CI [-0.002, +0.077] °C; minimum detectable effect ≈ 0.066 °C); this is not evidence of equivalence. (`steps/15_statistical_inference/tables/T5_ablation_effects_CI.csv`)
- `RQ1-04` [not_detected] anomaly target (vs absolute TT), 73-168 h: effect on MAE -0.0027 °C (95 % CI [-0.0212, +0.0176], Holm p = 1.000) — no detectable effect (95 % CI [-0.021, +0.018] °C; minimum detectable effect ≈ 0.032 °C); this is not evidence of equivalence. (`steps/15_statistical_inference/tables/T5_ablation_effects_CI.csv`)
- `RQ1-05` [not_detected] anomaly target (vs absolute TT), 169-336 h: effect on MAE -0.0079 °C (95 % CI [-0.0257, +0.0110], Holm p = 1.000) — no detectable effect (95 % CI [-0.026, +0.011] °C; minimum detectable effect ≈ 0.031 °C); this is not evidence of equivalence. (`steps/15_statistical_inference/tables/T5_ablation_effects_CI.csv`)
- `RQ1-06` [not_detected] anomaly target (vs absolute TT), 337-720 h: effect on MAE -0.0089 °C (95 % CI [-0.0233, +0.0049], Holm p = 1.000) — no detectable effect (95 % CI [-0.023, +0.005] °C; minimum detectable effect ≈ 0.024 °C); this is not evidence of equivalence. (`steps/15_statistical_inference/tables/T5_ablation_effects_CI.csv`)

> Caveat: Effects are LightGBM-specific (2x2x2 ablation, P2, C0).
> Caveat: Per-band effects are descriptive within each band (Holm within band).
> Caveat: Twelve independent origins give limited power: see MDE_80 per claim.

## RQ2 — Causal thermodynamic predictors

*Does the observed history of dew-point depression (factor B), and of the wind vector (factor A), add predictive capacity under C0?*

**Answer (not_detected).** Global effects on test MAE (negative = helps): T_dep history: -0.0004 °C, Holm p = 1.000 (not detected); wind-vector history: -0.0001 °C, Holm p = 1.000 (not detected). No factor has a statistically detectable global effect with 12 test windows: the data show neither a gain nor a loss of accuracy from it (see each interval and MDE).

- `RQ2-01` [not_detected] T_dep history, all lead times (1-720 h): effect on MAE -0.0004 °C (95 % CI [-0.0035, +0.0029], Holm p = 1.000) — no detectable effect (95 % CI [-0.004, +0.003] °C; minimum detectable effect ≈ 0.005 °C); this is not evidence of equivalence. (`steps/15_statistical_inference/tables/T5_ablation_effects_CI.csv`)
- `RQ2-02` [not_detected] T_dep history, 1-24 h: effect on MAE -0.0105 °C (95 % CI [-0.0278, +0.0047], Holm p = 1.000) — no detectable effect (95 % CI [-0.028, +0.005] °C; minimum detectable effect ≈ 0.026 °C); this is not evidence of equivalence. (`steps/15_statistical_inference/tables/T5_ablation_effects_CI.csv`)
- `RQ2-03` [not_detected] T_dep history, 25-72 h: effect on MAE +0.0062 °C (95 % CI [-0.0032, +0.0157], Holm p = 1.000) — no detectable effect (95 % CI [-0.003, +0.016] °C; minimum detectable effect ≈ 0.015 °C); this is not evidence of equivalence. (`steps/15_statistical_inference/tables/T5_ablation_effects_CI.csv`)
- `RQ2-04` [not_detected] T_dep history, 73-168 h: effect on MAE +0.0012 °C (95 % CI [-0.0067, +0.0085], Holm p = 1.000) — no detectable effect (95 % CI [-0.007, +0.009] °C; minimum detectable effect ≈ 0.012 °C); this is not evidence of equivalence. (`steps/15_statistical_inference/tables/T5_ablation_effects_CI.csv`)
- `RQ2-05` [not_detected] T_dep history, 169-336 h: effect on MAE -0.0025 °C (95 % CI [-0.0130, +0.0068], Holm p = 1.000) — no detectable effect (95 % CI [-0.013, +0.007] °C; minimum detectable effect ≈ 0.016 °C); this is not evidence of equivalence. (`steps/15_statistical_inference/tables/T5_ablation_effects_CI.csv`)
- `RQ2-06` [not_detected] T_dep history, 337-720 h: effect on MAE -0.0000 °C (95 % CI [-0.0029, +0.0028], Holm p = 1.000) — no detectable effect (95 % CI [-0.003, +0.003] °C; minimum detectable effect ≈ 0.005 °C); this is not evidence of equivalence. (`steps/15_statistical_inference/tables/T5_ablation_effects_CI.csv`)
- `RQ2-07` [not_detected] wind-vector history, all lead times (1-720 h): effect on MAE -0.0001 °C (95 % CI [-0.0027, +0.0025], Holm p = 1.000) — no detectable effect (95 % CI [-0.003, +0.003] °C; minimum detectable effect ≈ 0.004 °C); this is not evidence of equivalence. (`steps/15_statistical_inference/tables/T5_ablation_effects_CI.csv`)
- `RQ2-08` [not_detected] wind-vector history, 1-24 h: effect on MAE +0.0085 °C (95 % CI [-0.0073, +0.0272], Holm p = 1.000) — no detectable effect (95 % CI [-0.007, +0.027] °C; minimum detectable effect ≈ 0.028 °C); this is not evidence of equivalence. (`steps/15_statistical_inference/tables/T5_ablation_effects_CI.csv`)
- `RQ2-09` [not_detected] wind-vector history, 25-72 h: effect on MAE -0.0035 °C (95 % CI [-0.0171, +0.0111], Holm p = 1.000) — no detectable effect (95 % CI [-0.017, +0.011] °C; minimum detectable effect ≈ 0.023 °C); this is not evidence of equivalence. (`steps/15_statistical_inference/tables/T5_ablation_effects_CI.csv`)
- `RQ2-10` [not_detected] wind-vector history, 73-168 h: effect on MAE -0.0060 °C (95 % CI [-0.0148, +0.0029], Holm p = 1.000) — no detectable effect (95 % CI [-0.015, +0.003] °C; minimum detectable effect ≈ 0.014 °C); this is not evidence of equivalence. (`steps/15_statistical_inference/tables/T5_ablation_effects_CI.csv`)
- `RQ2-11` [not_detected] wind-vector history, 169-336 h: effect on MAE -0.0011 °C (95 % CI [-0.0124, +0.0105], Holm p = 1.000) — no detectable effect (95 % CI [-0.012, +0.010] °C; minimum detectable effect ≈ 0.019 °C); this is not evidence of equivalence. (`steps/15_statistical_inference/tables/T5_ablation_effects_CI.csv`)
- `RQ2-12` [not_detected] wind-vector history, 337-720 h: effect on MAE +0.0017 °C (95 % CI [-0.0038, +0.0078], Holm p = 1.000) — no detectable effect (95 % CI [-0.004, +0.008] °C; minimum detectable effect ≈ 0.009 °C); this is not evidence of equivalence. (`steps/15_statistical_inference/tables/T5_ablation_effects_CI.csv`)

> Caveat: Effects are LightGBM-specific (2x2x2 ablation, P2, C0).
> Caveat: Per-band effects are descriptive within each band (Holm within band).
> Caveat: Twelve independent origins give limited power: see MDE_80 per claim.

## RQ3 — Performance hierarchy by lead-time regime

*How do gradient boosting (LightGBM, XGBoost, CatBoost), Random Forest, LSTM and TFT rank against climatology and against each other in each lead-time band (1-24, 25-72, 73-168, 169-336, 337-720 h), and which differences are statistically supported with the forecast origin as the unit of replication?*

**Answer (not_detected).** Best operational model by band (test 2025): 1-24 h: LSTM (MAE 1.424 °C, skill +0.203); 25-72 h: LSTM (MAE 1.613 °C, skill +0.030); 73-168 h: LightGBM (MAE 1.650 °C, skill +0.039); 169-336 h: LightGBM (MAE 1.589 °C, skill +0.031); 337-720 h: LightGBM (MAE 1.624 °C, skill +0.003); all lead times (1-720 h): LightGBM (MAE 1.621 °C, skill +0.018). The main LightGBM vs TFT difference is -0.0660 °C (DM-HLN p = 0.099), not statistically detectable; 0 of 12 secondary comparisons survive Holm.

- `RQ3-01` [descriptive] Lowest test MAE in 1-24 h: LSTM (1.424 °C, skill vs climatology +0.203); climatology ranks 6 of 9. (`steps/11_evaluation/jerarquia_por_tramo.csv`)
- `RQ3-02` [descriptive] Lowest test MAE in 25-72 h: LSTM (1.613 °C, skill vs climatology +0.030); climatology ranks 5 of 9. (`steps/11_evaluation/jerarquia_por_tramo.csv`)
- `RQ3-03` [descriptive] Lowest test MAE in 73-168 h: LightGBM (1.650 °C, skill vs climatology +0.039); climatology ranks 6 of 9. (`steps/11_evaluation/jerarquia_por_tramo.csv`)
- `RQ3-04` [descriptive] Lowest test MAE in 169-336 h: LightGBM (1.589 °C, skill vs climatology +0.031); climatology ranks 6 of 9. (`steps/11_evaluation/jerarquia_por_tramo.csv`)
- `RQ3-05` [descriptive] Lowest test MAE in 337-720 h: LightGBM (1.624 °C, skill vs climatology +0.003); climatology ranks 3 of 9. (`steps/11_evaluation/jerarquia_por_tramo.csv`)
- `RQ3-06` [descriptive] Lowest test MAE in all lead times (1-720 h): LightGBM (1.621 °C, skill vs climatology +0.018); climatology ranks 7 of 9. (`steps/11_evaluation/jerarquia_por_tramo.csv`)
- `RQ3-07` [not_detected] LightGBM - TFT global test MAE difference -0.0660 °C (DM-HLN p = 0.099, Wilcoxon p = 0.042, 95 % window CI [-0.1334, +0.0005]). (`steps/15_statistical_inference/tables/T3_main_comparison.csv`)
- `RQ3-08` [descriptive] LightGBM - TFT, 1-24 h: -0.3371 °C (DM-HLN p = 0.037, descriptive). (`steps/15_statistical_inference/tables/T3_main_comparison.csv`)
- `RQ3-09` [descriptive] LightGBM - TFT, 25-72 h: -0.2067 °C (DM-HLN p = 0.062, descriptive). (`steps/15_statistical_inference/tables/T3_main_comparison.csv`)
- `RQ3-10` [descriptive] LightGBM - TFT, 73-168 h: -0.1015 °C (DM-HLN p = 0.318, descriptive). (`steps/15_statistical_inference/tables/T3_main_comparison.csv`)
- `RQ3-11` [descriptive] LightGBM - TFT, 169-336 h: -0.0827 °C (DM-HLN p = 0.081, descriptive). (`steps/15_statistical_inference/tables/T3_main_comparison.csv`)
- `RQ3-12` [descriptive] LightGBM - TFT, 337-720 h: -0.0153 °C (DM-HLN p = 0.658, descriptive). (`steps/15_statistical_inference/tables/T3_main_comparison.csv`)
- `RQ3-13` [not_detected] LightGBM - TFT (lr 1e-3), global test MAE: -0.0219 °C (95 % window CI [-0.0713, +0.0251], Holm p = 1.000). (`steps/15_statistical_inference/tables/T4_secondary_comparisons.csv`)
- `RQ3-14` [not_detected] LightGBM - LSTM, global test MAE: -0.0299 °C (95 % window CI [-0.0759, +0.0041], Holm p = 1.000). (`steps/15_statistical_inference/tables/T4_secondary_comparisons.csv`)
- `RQ3-15` [not_detected] LightGBM - XGBoost, global test MAE: -0.0056 °C (95 % window CI [-0.0137, +0.0017], Holm p = 1.000). (`steps/15_statistical_inference/tables/T4_secondary_comparisons.csv`)
- `RQ3-16` [not_detected] LightGBM - CatBoost, global test MAE: -0.0097 °C (95 % window CI [-0.0215, +0.0004], Holm p = 1.000). (`steps/15_statistical_inference/tables/T4_secondary_comparisons.csv`)
- `RQ3-17` [not_detected] LightGBM - Random Forest, global test MAE: -0.0261 °C (95 % window CI [-0.0558, -0.0038], Holm p = 1.000). (`steps/15_statistical_inference/tables/T4_secondary_comparisons.csv`)
- `RQ3-18` [not_detected] LightGBM - Climatology, global test MAE: -0.0302 °C (95 % window CI [-0.0676, -0.0010], Holm p = 1.000). (`steps/15_statistical_inference/tables/T4_secondary_comparisons.csv`)
- `RQ3-19` [not_detected] XGBoost - Climatology, global test MAE: -0.0246 °C (95 % window CI [-0.0588, +0.0014], Holm p = 1.000). (`steps/15_statistical_inference/tables/T4_secondary_comparisons.csv`)
- `RQ3-20` [not_detected] CatBoost - Climatology, global test MAE: -0.0205 °C (95 % window CI [-0.0568, +0.0061], Holm p = 1.000). (`steps/15_statistical_inference/tables/T4_secondary_comparisons.csv`)
- `RQ3-21` [not_detected] Random Forest - Climatology, global test MAE: -0.0041 °C (95 % window CI [-0.0433, +0.0379], Holm p = 1.000). (`steps/15_statistical_inference/tables/T4_secondary_comparisons.csv`)
- `RQ3-22` [not_detected] LSTM - Climatology, global test MAE: -0.0003 °C (95 % window CI [-0.0195, +0.0156], Holm p = 1.000). (`steps/15_statistical_inference/tables/T4_secondary_comparisons.csv`)
- `RQ3-23` [not_detected] TFT - Climatology, global test MAE: +0.0358 °C (95 % window CI [-0.0141, +0.0849], Holm p = 1.000). (`steps/15_statistical_inference/tables/T4_secondary_comparisons.csv`)
- `RQ3-24` [not_detected] TFT (lr 1e-3) - Climatology, global test MAE: -0.0083 °C (95 % window CI [-0.0549, +0.0348], Holm p = 1.000). (`steps/15_statistical_inference/tables/T4_secondary_comparisons.csv`)
- `RQ3-25` [not_detected] Robustness, 336 daily origins of 2025: LightGBM skill vs climatology in all lead times (1-720 h) = +0.016 (95 % block-bootstrap CI [+0.001, +0.036], Holm p = 0.228). (`steps/14_robustness/habilidad_origenes_diarios.csv`)
- `RQ3-26` [not_detected] Robustness, 336 daily origins of 2025: LSTM skill vs climatology in all lead times (1-720 h) = +0.010 (95 % block-bootstrap CI [-0.000, +0.020], Holm p = 0.230). (`steps/14_robustness/habilidad_origenes_diarios.csv`)
- `RQ3-27` [supported] Robustness, 336 daily origins of 2025: TFT skill vs climatology in all lead times (1-720 h) = -0.028 (95 % block-bootstrap CI [-0.052, -0.013], Holm p = 0.014). (`steps/14_robustness/habilidad_origenes_diarios.csv`)
- `RQ3-28` [supported] Robustness, 336 daily origins of 2025: LightGBM skill vs climatology in 1-24 h = +0.096 (95 % block-bootstrap CI [+0.063, +0.147], Holm p = 0.008). (`steps/14_robustness/habilidad_origenes_diarios.csv`)
- `RQ3-29` [supported] Robustness, 336 daily origins of 2025: LSTM skill vs climatology in 1-24 h = +0.196 (95 % block-bootstrap CI [+0.131, +0.281], Holm p = 0.008). (`steps/14_robustness/habilidad_origenes_diarios.csv`)
- `RQ3-30` [supported] Robustness, 336 daily origins of 2025: TFT skill vs climatology in 1-24 h = -0.040 (95 % block-bootstrap CI [-0.070, -0.021], Holm p = 0.008). (`steps/14_robustness/habilidad_origenes_diarios.csv`)
- `RQ3-31` [not_detected] Robustness, 336 daily origins of 2025: LightGBM skill vs climatology in 25-72 h = +0.026 (95 % block-bootstrap CI [+0.004, +0.053], Holm p = 0.092). (`steps/14_robustness/habilidad_origenes_diarios.csv`)
- `RQ3-32` [supported] Robustness, 336 daily origins of 2025: LSTM skill vs climatology in 25-72 h = +0.062 (95 % block-bootstrap CI [+0.027, +0.114], Holm p = 0.008). (`steps/14_robustness/habilidad_origenes_diarios.csv`)
- `RQ3-33` [supported] Robustness, 336 daily origins of 2025: TFT skill vs climatology in 25-72 h = -0.039 (95 % block-bootstrap CI [-0.068, -0.021], Holm p = 0.008). (`steps/14_robustness/habilidad_origenes_diarios.csv`)
- `RQ3-34` [not_detected] Robustness, 336 daily origins of 2025: LightGBM skill vs climatology in 73-168 h = +0.010 (95 % block-bootstrap CI [-0.005, +0.031], Holm p = 1.000). (`steps/14_robustness/habilidad_origenes_diarios.csv`)
- `RQ3-35` [not_detected] Robustness, 336 daily origins of 2025: LSTM skill vs climatology in 73-168 h = +0.005 (95 % block-bootstrap CI [-0.007, +0.017], Holm p = 1.000). (`steps/14_robustness/habilidad_origenes_diarios.csv`)
- `RQ3-36` [supported] Robustness, 336 daily origins of 2025: TFT skill vs climatology in 73-168 h = -0.035 (95 % block-bootstrap CI [-0.065, -0.019], Holm p = 0.008). (`steps/14_robustness/habilidad_origenes_diarios.csv`)
- `RQ3-37` [not_detected] Robustness, 336 daily origins of 2025: LightGBM skill vs climatology in 169-336 h = +0.009 (95 % block-bootstrap CI [-0.007, +0.028], Holm p = 1.000). (`steps/14_robustness/habilidad_origenes_diarios.csv`)
- `RQ3-38` [supported] Robustness, 336 daily origins of 2025: LSTM skill vs climatology in 169-336 h = -0.010 (95 % block-bootstrap CI [-0.019, -0.003], Holm p = 0.042). (`steps/14_robustness/habilidad_origenes_diarios.csv`)
- `RQ3-39` [supported] Robustness, 336 daily origins of 2025: TFT skill vs climatology in 169-336 h = -0.031 (95 % block-bootstrap CI [-0.059, -0.014], Holm p = 0.014). (`steps/14_robustness/habilidad_origenes_diarios.csv`)
- `RQ3-40` [not_detected] Robustness, 336 daily origins of 2025: LightGBM skill vs climatology in 337-720 h = +0.014 (95 % block-bootstrap CI [-0.003, +0.035], Holm p = 0.654). (`steps/14_robustness/habilidad_origenes_diarios.csv`)
- `RQ3-41` [not_detected] Robustness, 336 daily origins of 2025: LSTM skill vs climatology in 337-720 h = +0.001 (95 % block-bootstrap CI [-0.013, +0.014], Holm p = 1.000). (`steps/14_robustness/habilidad_origenes_diarios.csv`)
- `RQ3-42` [not_detected] Robustness, 336 daily origins of 2025: TFT skill vs climatology in 337-720 h = -0.022 (95 % block-bootstrap CI [-0.049, -0.005], Holm p = 0.126). (`steps/14_robustness/habilidad_origenes_diarios.csv`)
- `RQ3-43` [not_detected] Robustness, 336 daily origins: LightGBM - Climatology global MAE -0.0259 °C (95 % CI [-0.0607, -0.0031], Holm p = 0.135). (`steps/14_robustness/diferencias_origenes_diarios.csv`)
- `RQ3-44` [supported] Robustness, 336 daily origins: LightGBM - Daily persistence global MAE -0.6101 °C (95 % CI [-0.7303, -0.5235], Holm p = 0.008). (`steps/14_robustness/diferencias_origenes_diarios.csv`)
- `RQ3-45` [not_detected] Robustness, 336 daily origins: LightGBM - XGBoost global MAE -0.0052 °C (95 % CI [-0.0119, -0.0003], Holm p = 0.156). (`steps/14_robustness/diferencias_origenes_diarios.csv`)
- `RQ3-46` [not_detected] Robustness, 336 daily origins: LightGBM - CatBoost global MAE -0.0068 °C (95 % CI [-0.0215, +0.0011], Holm p = 0.345). (`steps/14_robustness/diferencias_origenes_diarios.csv`)
- `RQ3-47` [not_detected] Robustness, 336 daily origins: LightGBM - Random Forest global MAE -0.0109 °C (95 % CI [-0.0251, +0.0023], Holm p = 0.345). (`steps/14_robustness/diferencias_origenes_diarios.csv`)
- `RQ3-48` [not_detected] Robustness, 336 daily origins: LightGBM - LSTM global MAE -0.0101 °C (95 % CI [-0.0411, +0.0125], Holm p = 0.345). (`steps/14_robustness/diferencias_origenes_diarios.csv`)
- `RQ3-49` [supported] Robustness, 336 daily origins: LightGBM - TFT global MAE -0.0708 °C (95 % CI [-0.1250, -0.0369], Holm p = 0.008). (`steps/14_robustness/diferencias_origenes_diarios.csv`)
- `RQ3-50` [not_detected] Robustness, 336 daily origins: LightGBM - TFT (lr 1e-3) global MAE -0.0258 °C (95 % CI [-0.0700, -0.0056], Holm p = 0.102). (`steps/14_robustness/diferencias_origenes_diarios.csv`)
- `RQ3-51` [supported] Block-length sensitivity: LightGBM - TFT global MAE, Holm p = 0.008 (block 15), 0.008 (block 30), 0.008 (block 60): same conclusion for every block length. (`steps/14_robustness/sensibilidad_bloque.csv`)
- `RQ3-52` [not_detected] Block-length sensitivity: LightGBM - Climatology global MAE, Holm p = 0.054 (block 15), 0.135 (block 30), 0.100 (block 60): same conclusion for every block length. (`steps/14_robustness/sensibilidad_bloque.csv`)
- `RQ3-53` [descriptive] Seed sensitivity: global test MAE of CatBoost ranges 1.626-1.630 °C over 3 seeds; LightGBM (1.621 °C; no row or feature subsampling, so one run) is better than every seed. (`steps/14_robustness/semillas_resumen.csv`)
- `RQ3-54` [descriptive] Seed sensitivity: global test MAE of Random Forest ranges 1.644-1.649 °C over 3 seeds; LightGBM (1.621 °C; no row or feature subsampling, so one run) is better than every seed. (`steps/14_robustness/semillas_resumen.csv`)
- `RQ3-55` [descriptive] Seed sensitivity: global test MAE of LSTM ranges 1.650-1.659 °C over 3 seeds; LightGBM (1.621 °C; no row or feature subsampling, so one run) is better than every seed. (`steps/14_robustness/semillas_resumen.csv`)
- `RQ3-56` [descriptive] Seed sensitivity: global test MAE of TFT ranges 1.667-1.695 °C over 3 seeds; LightGBM (1.621 °C; no row or feature subsampling, so one run) is better than every seed. (`steps/14_robustness/semillas_resumen.csv`)

> Caveat: Rankings within a band are descriptive; only the global main and secondary families are confirmatory.
> Caveat: TFT uses the manuscript learning rate (1.1e-5); TFT_sens_lr is the declared sensitivity run.
> Caveat: Robustness (stage 14): 336 overlapping daily origins with block-bootstrap intervals and extra random seeds; see the RQ3 claims marked 'Robustness'.

## RQ4 — Calibration hierarchy

*Which models provide calibrated 80 % (P10-P90) intervals in 2025: the native TFT quantiles, or every point model after recalibration on the 2024 validation residuals, and how does coverage change with lead time?*

**Answer (new_analysis).** Native TFT intervals cover 0.461 of observations (nominal 0.80). After residual-quantile recalibration on 2024 (new analysis), the lowest quantile loss by band is: 1-24 h: LSTM + residual quantiles (QL 0.457); 25-72 h: TFT (lr 1e-3) (native quantiles) (QL 0.544); 73-168 h: TFT (lr 1e-3) (native quantiles) (QL 0.523); 169-336 h: TFT (lr 1e-3) (native quantiles) (QL 0.505); 337-720 h: TFT (lr 1e-3) (native quantiles) (QL 0.505); all lead times (1-720 h): TFT (lr 1e-3) (native quantiles) (QL 0.510).

- `RQ4-01` [descriptive] TFT native P10-P90 coverage 0.461 (95 % CI [0.399, 0.524]) vs nominal 0.80: 0.80 outside the interval (miscalibrated). (`steps/15_statistical_inference/tables/T2_TFT_probabilistic_CI.csv`)
- `RQ4-02` [descriptive] TFT (lr 1e-3) native P10-P90 coverage 0.777 (95 % CI [0.744, 0.807]) vs nominal 0.80: 0.80 inside the interval. (`steps/15_statistical_inference/tables/T2_TFT_probabilistic_CI.csv`)
- `RQ4-03` [new_analysis] Lowest mean quantile loss in 1-24 h: LSTM + residual quantiles (QL 0.457 °C, PICP 0.804). (`steps/12_calibration/jerarquia_calibracion.csv`)
- `RQ4-04` [new_analysis] Lowest mean quantile loss in 25-72 h: TFT (lr 1e-3) (native quantiles) (QL 0.544 °C, PICP 0.788). (`steps/12_calibration/jerarquia_calibracion.csv`)
- `RQ4-05` [new_analysis] Lowest mean quantile loss in 73-168 h: TFT (lr 1e-3) (native quantiles) (QL 0.523 °C, PICP 0.782). (`steps/12_calibration/jerarquia_calibracion.csv`)
- `RQ4-06` [new_analysis] Lowest mean quantile loss in 169-336 h: TFT (lr 1e-3) (native quantiles) (QL 0.505 °C, PICP 0.781). (`steps/12_calibration/jerarquia_calibracion.csv`)
- `RQ4-07` [new_analysis] Lowest mean quantile loss in 337-720 h: TFT (lr 1e-3) (native quantiles) (QL 0.505 °C, PICP 0.774). (`steps/12_calibration/jerarquia_calibracion.csv`)
- `RQ4-08` [new_analysis] Lowest mean quantile loss in all lead times (1-720 h): TFT (lr 1e-3) (native quantiles) (QL 0.510 °C, PICP 0.777). (`steps/12_calibration/jerarquia_calibracion.csv`)
- `RQ4-09` [new_analysis] Models whose 95 % coverage interval contains 0.80 in 2025 (global): TFT (lr 1e-3) (native quantiles), LightGBM + residual quantiles, XGBoost + residual quantiles, LSTM + residual quantiles, CatBoost + residual quantiles, TFT (lr 1e-3) + residual quantiles, Random Forest + residual quantiles, Climatology + residual quantiles, TFT + residual quantiles. (`steps/12_calibration/jerarquia_calibracion.csv`)
- `RQ4-10` [descriptive] Robustness, 336 daily origins: TFT (native quantiles) P10-P90 coverage 0.473 (95 % CI [0.440, 0.537]); 0.80 outside the interval. (`steps/14_robustness/cobertura_origenes_diarios.csv`)
- `RQ4-11` [descriptive] Robustness, 336 daily origins: TFT (lr 1e-3) (native quantiles) P10-P90 coverage 0.781 (95 % CI [0.754, 0.808]); 0.80 inside the interval. (`steps/14_robustness/cobertura_origenes_diarios.csv`)
- `RQ4-12` [new_analysis] Robustness, 336 daily origins: Climatology + residual quantiles P10-P90 coverage 0.783 (95 % CI [0.735, 0.825]); 0.80 inside the interval. (`steps/14_robustness/cobertura_origenes_diarios.csv`)
- `RQ4-13` [new_analysis] Robustness, 336 daily origins: Daily persistence + residual quantiles P10-P90 coverage 0.751 (95 % CI [0.715, 0.786]); 0.80 outside the interval. (`steps/14_robustness/cobertura_origenes_diarios.csv`)
- `RQ4-14` [new_analysis] Robustness, 336 daily origins: LightGBM + residual quantiles P10-P90 coverage 0.786 (95 % CI [0.745, 0.827]); 0.80 inside the interval. (`steps/14_robustness/cobertura_origenes_diarios.csv`)
- `RQ4-15` [new_analysis] Robustness, 336 daily origins: XGBoost + residual quantiles P10-P90 coverage 0.781 (95 % CI [0.740, 0.823]); 0.80 inside the interval. (`steps/14_robustness/cobertura_origenes_diarios.csv`)
- `RQ4-16` [new_analysis] Robustness, 336 daily origins: CatBoost + residual quantiles P10-P90 coverage 0.782 (95 % CI [0.741, 0.825]); 0.80 inside the interval. (`steps/14_robustness/cobertura_origenes_diarios.csv`)
- `RQ4-17` [new_analysis] Robustness, 336 daily origins: Random Forest + residual quantiles P10-P90 coverage 0.782 (95 % CI [0.742, 0.824]); 0.80 inside the interval. (`steps/14_robustness/cobertura_origenes_diarios.csv`)
- `RQ4-18` [new_analysis] Robustness, 336 daily origins: LSTM + residual quantiles P10-P90 coverage 0.787 (95 % CI [0.749, 0.825]); 0.80 inside the interval. (`steps/14_robustness/cobertura_origenes_diarios.csv`)
- `RQ4-19` [new_analysis] Robustness, 336 daily origins: TFT + residual quantiles P10-P90 coverage 0.781 (95 % CI [0.735, 0.818]); 0.80 inside the interval. (`steps/14_robustness/cobertura_origenes_diarios.csv`)
- `RQ4-20` [new_analysis] Robustness, 336 daily origins: TFT (lr 1e-3) + residual quantiles P10-P90 coverage 0.785 (95 % CI [0.744, 0.824]); 0.80 inside the interval. (`steps/14_robustness/cobertura_origenes_diarios.csv`)

> Caveat: Stage 12 is a NEW analysis not in the original submission; review before citing.
> Caveat: Residual quantiles are fitted per band on 12 validation windows (288-4608 hours per band).

## RQ5 — Availability of exogenous predictors

*How much does accuracy depend on which exogenous information is available: no rainfall predictors (P0), zero-filled (P1) or climatology-filled rainfall (P2), and observed future humidity, wind and T_dep at the valid time (C1, non-operational upper bound)?*

**Answer (mixed).** Global test MAE differences: P0 - P2 -0.0008 °C (Holm p = 0.784); P1 - P2 +0.0018 °C (Holm p = 0.697); C1 oracle - C0 -0.591 °C. Rainfall policies are judged by their Holm-adjusted tests; C1 is a non-operational upper bound reported descriptively.

- `RQ5-01` [not_detected] Rainfall policy P0 minus P2, global test MAE: -0.0008 °C — no detectable effect (95 % CI [-0.006, +0.005] °C; minimum detectable effect ≈ 0.009 °C); this is not evidence of equivalence. (`steps/15_statistical_inference/tables/T6_precipitation_CI.csv`)
- `RQ5-02` [not_detected] Rainfall policy P1 minus P2, global test MAE: +0.0018 °C — no detectable effect (95 % CI [-0.001, +0.005] °C; minimum detectable effect ≈ 0.006 °C); this is not evidence of equivalence. (`steps/15_statistical_inference/tables/T6_precipitation_CI.csv`)
- `RQ5-03` [descriptive] With humidity, wind and T_dep observed at the valid time (C1, NOT operational) the same LightGBM reaches 1.030 °C vs 1.621 °C under C0 (-0.591 °C): an upper bound on what an exogenous forecast could add. (`steps/15_statistical_inference/tables/T1_point_metrics_CI.csv`)
- `RQ5-04` [descriptive] C1 minus C0 MAE by band: 1-24 h -0.594 °C; 25-72 h -0.661 °C; 73-168 h -0.547 °C; 169-336 h -0.522 °C; 337-720 h -0.623 °C. (`steps/15_statistical_inference/tables/T1_point_metrics_CI.csv`)

> Caveat: C1 uses observations at the valid time and is a diagnostic upper bound, never an operational model.

## RQ6 — What drives the forecasts (explainability)

*Which inputs (temperature history, humidity, pressure, wind, T_dep, rainfall, calendar, climatology, lead time) and which past time lags carry the forecasts of each model, and does that change with lead time?*

**Answer (descriptive).** SHAP attributions (descriptive): LightGBM 1-24 h: Calendar 33%; LightGBM 337-720 h: Calendar 29%; LSTM: Pressure 29%, last 24 h 53%; TFT: Climatology 59%, last 24 h 8%; TFT (lr 1e-3): Calendar 38%, last 24 h 8%.

- `RQ6-01` [descriptive] LightGBM, all lead times (1-720 h): the largest SHAP share comes from Calendar (34%); next Pressure (18%). (`steps/13_explainability/shap_grupos_arboles.csv`)
- `RQ6-02` [descriptive] LightGBM, 1-24 h: the largest SHAP share comes from Calendar (33%); next Temperature history (22%). (`steps/13_explainability/shap_grupos_arboles.csv`)
- `RQ6-03` [descriptive] LightGBM, 25-72 h: the largest SHAP share comes from Calendar (40%); next Temperature history (16%). (`steps/13_explainability/shap_grupos_arboles.csv`)
- `RQ6-04` [descriptive] LightGBM, 73-168 h: the largest SHAP share comes from Calendar (43%); next Pressure (16%). (`steps/13_explainability/shap_grupos_arboles.csv`)
- `RQ6-05` [descriptive] LightGBM, 169-336 h: the largest SHAP share comes from Calendar (36%); next Pressure (19%). (`steps/13_explainability/shap_grupos_arboles.csv`)
- `RQ6-06` [descriptive] LightGBM, 337-720 h: the largest SHAP share comes from Calendar (29%); next Pressure (20%). (`steps/13_explainability/shap_grupos_arboles.csv`)
- `RQ6-07` [descriptive] LightGBM, all lead times: SHAP share of the exogenous histories T_dep 8%, Wind 5%, Humidity 6%, Pressure 18%, Rainfall 3%. (`steps/13_explainability/shap_grupos_arboles.csv`)
- `RQ6-08` [descriptive] LSTM: largest attribution share from Pressure (29%); 53% of the history attribution lies in the last 24 h before the origin. (`steps/13_explainability/atribucion_redes_grupos.csv`)
- `RQ6-09` [descriptive] TFT: largest attribution share from Climatology (59%); 8% of the history attribution lies in the last 24 h before the origin. (`steps/13_explainability/atribucion_redes_grupos.csv`)
- `RQ6-10` [descriptive] TFT (lr 1e-3): largest attribution share from Calendar (38%); 8% of the history attribution lies in the last 24 h before the origin. (`steps/13_explainability/atribucion_redes_grupos.csv`)

> Caveat: SHAP explains the fitted models, not the atmosphere; whether an input improves accuracy is answered by the ablation (RQ1, RQ2).
> Caveat: Network attributions explain the mean forecast of each lead-time band, not each hourly value; they use expected gradients against training-period baselines (completeness: completitud_redes.csv; stability with other baselines and 2x samples: atribucion_redes_estabilidad.csv).
> Caveat: A small share for an input says where the fitted model puts its weight, not whether the model could have learned to use it.

## Stages

| stage | status | checks | seconds |
|---|---|---|---|
| 01_data_qc | ok | 3 ok / 0 failed / 0 skipped | 2.4 |
| 02_forecast_windows | ok | 4 ok / 0 failed / 0 skipped | 0.9 |
| 03_training_artifacts | ok | 1 ok / 0 failed / 0 skipped | 1.6 |
| 04_operational_audit | ok | 5 ok / 0 failed / 0 skipped | 58.4 |
| 05_trees_benchmark | ok | 5 ok / 0 failed / 0 skipped | 695.7 |
| 06_ablation_anomaly_tdep | ok | 1 ok / 0 failed / 0 skipped | 512.1 |
| 07_exogenous_availability | ok | 2 ok / 0 failed / 0 skipped | 274.3 |
| 08_lstm | ok | 5 ok / 0 failed / 0 skipped | 41.0 |
| 09_tft | ok | 2 ok / 0 failed / 0 skipped | 182.1 |
| 10_leakage_audit_models | ok | 8 ok / 0 failed / 0 skipped | 139.3 |
| 11_evaluation | ok | 2 ok / 0 failed / 0 skipped | 2.9 |
| 12_calibration | ok | 3 ok / 0 failed / 0 skipped | 3.6 |
| 13_explainability | ok | 5 ok / 0 failed / 0 skipped | 484.0 |
| 14_robustness | ok | 4 ok / 0 failed / 0 skipped | 1321.6 |
| 15_statistical_inference | ok | 7 ok / 0 failed / 0 skipped | 51.2 |
| 16_figures | ok | 1 ok / 0 failed / 0 skipped | 49.6 |

# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 17_rq_synthesis — answers to the research sub-questions, atomic claims and the RAG index.

Why: the research question has six parts (RQ0-RQ5, pipeline.yaml). This stage
reads ONLY files written by earlier stages and turns them into:

  outputs/rag/rq_answers.yaml   per sub-question: the question, a short answer derived
                                by fixed rules from the numbers, the evidence (value,
                                95 % CI, p, source file) and caveats
  outputs/rag/claims.yaml       atomic, citable claims with their numbers and source
                                file, each tagged supported / not detected / descriptive /
                                new analysis
  outputs/rag/index.json|.yaml  every file of the run: stage, path, description, rows,
                                columns, SHA-256; stage status and checks
  outputs/rag/pipeline.json     the stage graph (pipeline.yaml) with each stage's status
  outputs/rag/glossary.yaml     the terms used in the files
  outputs/rag/REPORT.md         the same synthesis for a human reader

Answer rules (no judgement is added here): an effect or difference is
"supported" only when its Holm-adjusted p (or the DM-HLN p for the single main
comparison) is < 0.05; otherwise it is "not detected" and is reported with its
95 % window interval and minimum detectable effect, never as equivalence.

Depends on: 16_figures (and through it every earlier stage).
Writes    : outputs/rag/* (above) and steps/17_rq_synthesis/summary.json
Checks    : RQ-T01 every earlier stage finished with status ok · RQ-T02 every claim cites an
            existing file · RQ-T03 every sub-question RQ0-RQ5 has an answer
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

import _common as C
import _data as D
from _stage import run_stage

RESULTS_VERSION = 1
S = C.STEPS
T = S / "15_statistical_inference" / "tables"
ALPHA = 0.05
BAND_LABEL = {"global": "all lead times (1-720 h)", "001-024": "1-24 h", "025-072": "25-72 h",
              "073-168": "73-168 h", "169-336": "169-336 h", "337-720": "337-720 h"}
FACTOR = {"C_anomalia": ("anomaly target (vs absolute TT)", "RQ1"), "B_Tdep": ("T_dep history", "RQ2"),
          "A_viento": ("wind-vector history", "RQ2")}

GLOSSARY = {
    "SHAP value": "Contribution (°C of anomaly) of one input to the gap between a forecast and the model's average "
                  "forecast; values of all inputs add up to that gap (Lundberg & Lee, 2017).",
    "TreeSHAP": "Exact SHAP values for tree ensembles (Lundberg et al., 2020); used for the four tree families.",
    "expected gradients": "SHAP estimator for neural networks (Erion et al., 2021; shap.GradientExplainer) against "
                          "a baseline of training-period origins; used for LSTM and TFT.",
    "dense origins": "Stage 14: every day of 2025 at 00:00 whose 720 lead hours fit in 2025 (336 origins).",
    "moving-block bootstrap": "Resampling blocks of 30 consecutive daily origins (one window length), drawn only "
                              "inside runs of consecutive origins, so overlapping windows stay together (Kunsch, 1989); "
                              "p-values use (k + 1)/(B + 1) and are never 0.",
    "C0": "Operational scenario: only observations up to t0 - 1 h, the calendar and the training climatology.",
    "C1": "Diagnostic scenario (NOT operational): C0 plus humidity, wind and T_dep observed at the valid time.",
    "P0/P1/P2": "Rainfall policies: P0 no rainfall; P1 missing hours = 0 + missing fraction; P2 missing hours = "
                "training month-hour climatology + missing fraction (main).",
    "T_dep": "Dew-point depression TT - Td (Magnus formula), a causal humidity predictor.",
    "anomaly target": "TT minus the 2018-2023 month-hour climatology; the forecast adds the climatology back.",
    "lead-time band": "Groups of lead times h: 1-24, 25-72, 73-168, 169-336, 337-720 h.",
    "window": "One forecast origin t0 and its 720 hourly lead times; 12 windows per evaluation set.",
    "validacion_corregido": "12 origins every 30 days from 2024-01-01; used only to select network epochs and "
                            "to fit residual quantiles (stage 12).",
    "prueba_corregido": "12 origins every 30 days from 2025-01-01; the test set of every claim.",
    "prueba_original": "First-of-month origins of the earlier submission; kept only to reconcile figures.",
    "MAE/RMSE/MBE": "Mean absolute / root-mean-square / mean (forecast - observation) error in °C.",
    "MASE": "MAE divided by the in-sample MAE of the 24-h seasonal naive forecast over 2018-2023.",
    "skill vs climatology": "1 - MAE(model) / MAE(month-hour climatology); positive = better than climatology.",
    "PICP": "Share of observations inside the P10-P90 interval (nominal 0.80).",
    "MPIW": "Mean width of the P10-P90 interval (°C).",
    "QL": "Quantile (pinball) loss, averaged over P10, P50 and P90; lower is better.",
    "DM-HLN": "Diebold-Mariano test with the Harvey-Leybourne-Newbold correction on the 12 window means "
              "(equivalent to a one-sample t test with 11 df).",
    "window bootstrap": "Resampling the 12 origins with replacement (B = 5000) for 95 % percentile intervals.",
    "MBB": "Moving-block bootstrap inside windows (blocks of 24, 72, 168 h); blocks never cross windows.",
    "Holm": "Holm step-down adjustment of p-values within a family of tests.",
    "MDE_80": "Minimum detectable effect with power 0.80 at alpha 0.05 given the window-level variability.",
    "residual quantiles": "Stage 12 (new): P_q = yhat + quantile_q(y - yhat) per band, fitted on 2024 validation.",
    "anti-leakage test": "Replacing every raw observation at or after t0 (5 ways) must leave the forecast "
                         "bitwise identical; deliberate leaks (controls) must be detected.",
}


name = D.display_name


def _summary(stage: str) -> dict:
    return C.read_json(S / stage / "summary.json")


def _results(stage: str) -> dict:
    return {r["key"]: r for r in _summary(stage).get("key_results", [])}


def _f(x, d=3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.{d}f}"


def _p(p) -> str:
    return "n/a" if p is None or (isinstance(p, float) and np.isnan(p)) else ("<0.001" if p < 0.001 else f"{p:.3f}")


class Claims:
    def __init__(self) -> None:
        self.items: list = []

    def add(self, rq, statement, status, source, **numbers) -> str:
        cid = f"{rq}-{sum(1 for c in self.items if c['rq'] == rq) + 1:02d}"
        self.items.append({"id": cid, "rq": rq, "statement": statement, "status": status, "source": source,
                           **C.to_plain(numbers)})
        return cid


def verdict(est, p, lo, hi, mde=None, better_if_negative=True):
    if p is not None and not np.isnan(p) and p < ALPHA:
        good = (est < 0) if better_if_negative else (est > 0)
        return "supported", ("reduces the error" if good else "increases the error")
    tail = f"; minimum detectable effect ≈ {abs(mde):.3f} °C" if mde is not None and not np.isnan(mde) else ""
    return "not_detected", (f"no detectable effect (95 % CI [{lo:+.3f}, {hi:+.3f}] °C{tail}); this is not "
                            "evidence of equivalence")


def rq0(cl: Claims) -> dict:
    r4, r10 = _results("04_operational_audit"), _results("10_leakage_audit_models")
    s4, s10 = _summary("04_operational_audit"), _summary("10_leakage_audit_models")
    a, b = r4["antileak_reference_identical_cases"], r10["antileak_model_identical_cases"]
    ok_ops = a["value"] == a.get("total") and b["value"] == b.get("total")
    controls = [c for c in s4["checks"]["items"] + s10["checks"]["items"] if c["codigo"] in ("T10", "T11", "F2-T11")]
    ok_ctl = all(c["estado"] == "PASA" for c in controls) and len(controls) == 3
    src = "steps/10_leakage_audit_models/test_antifuga_modelos.csv"
    ids = [cl.add("RQ0", f"Every operational model kept its 720 forecasts bitwise identical in {a['value'] + b['value']} "
                  f"of {a.get('total', 0) + b.get('total', 0)} corrupted-future cases.",
                  "supported" if ok_ops else "failed", src, cases=a["value"] + b["value"],
                  total=a.get("total", 0) + b.get("total", 0)),
           cl.add("RQ0", "The test detected all three deliberate leaks (off-by-one at t0, future oracle, C1 exogenous "
                  "oracle), so it has power to find leakage.", "supported" if ok_ctl else "failed",
                  "steps/04_operational_audit/test_antifuga_referencias.csv")]
    return {"answer": ("Yes. All forecasts depend only on information available at t0: corrupting the future in five "
                       "ways never changed a forecast, while every deliberate leak was detected." if ok_ops and ok_ctl
                       else "NO: the anti-leakage audit failed; see the checks of stages 04 and 10."),
            "status": "supported" if ok_ops and ok_ctl else "failed", "claims": ids,
            "caveats": ["Bitwise identity is verified on the 33 distinct evaluation origins, not on every hour."]}


def rq12(cl: Claims, abl: pd.DataFrame, rq: str) -> dict:
    t = abl[abl["conjunto"] == "prueba_corregido"]
    out, ids, lines = {}, [], []
    for efecto, (label, q) in FACTOR.items():
        if q != rq:
            continue
        for _, r in t[t["efecto"] == efecto].iterrows():
            status, txt = verdict(r["estimacion"], r["p_Holm"], r["IC_inf"], r["IC_sup"], r.get("MDE_80"))
            ids.append(cl.add(rq, f"{label}, {BAND_LABEL[r['tramo']]}: effect on MAE {r['estimacion']:+.4f} °C "
                              f"(95 % CI [{r['IC_inf']:+.4f}, {r['IC_sup']:+.4f}], Holm p = {_p(r['p_Holm'])}) — {txt}.",
                              status, "steps/15_statistical_inference/tables/T5_ablation_effects_CI.csv",
                              effect=efecto, band=r["tramo"], estimate_C=r["estimacion"],
                              ci95=[r["IC_inf"], r["IC_sup"]], p_HLN=r["p_HLN"], p_Holm=r["p_Holm"], MDE_80=r["MDE_80"]))
            if r["tramo"] == "global":
                out[efecto] = status
                lines.append(f"{label}: {r['estimacion']:+.4f} °C, Holm p = {_p(r['p_Holm'])} ({status.replace('_', ' ')})")
    sup = any(v == "supported" for v in out.values())
    return {"answer": ("Global effects on test MAE (negative = helps): " + "; ".join(lines) + ". "
                       + ("At least one factor has a statistically supported global effect."
                          if sup else "No factor has a statistically detectable global effect with 12 test windows: "
                          "the data show neither a gain nor a loss of accuracy from it (see each interval and MDE).")),
            "status": "supported" if sup else "not_detected", "claims": ids,
            "caveats": ["Effects are LightGBM-specific (2x2x2 ablation, P2, C0).",
                        "Per-band effects are descriptive within each band (Holm within band).",
                        "Twelve independent origins give limited power: see MDE_80 per claim."]}


def rq3(cl: Claims, jer: pd.DataFrame, comp: pd.DataFrame, sec: pd.DataFrame) -> dict:
    t = jer[jer["conjunto"] == "prueba_corregido"]
    ids, best = [], []
    for tramo, g in t.groupby("tramo", sort=False):
        g = g.sort_values("rango_MAE")
        b = g.iloc[0]
        clim_rank = int(g[g["modelo"] == "REF|Climatologia"]["rango_MAE"].iloc[0])
        best.append(f"{BAND_LABEL[tramo]}: {name(b['modelo'])} (MAE {b['MAE']:.3f} °C, skill "
                    f"{b['habilidad_vs_climatologia']:+.3f})")
        ids.append(cl.add("RQ3", f"Lowest test MAE in {BAND_LABEL[tramo]}: {name(b['modelo'])} ({b['MAE']:.3f} °C, skill vs "
                          f"climatology {b['habilidad_vs_climatologia']:+.3f}); climatology ranks {clim_rank} of {len(g)}.",
                          "descriptive", "steps/11_evaluation/jerarquia_por_tramo.csv", band=tramo, model=b["modelo"],
                          mae_C=b["MAE"], skill=b["habilidad_vs_climatologia"],
                          ranking=[name(x) for x in g["modelo"]]))
    m = comp[(comp["conjunto"] == "prueba_corregido") & (comp["B"] == "TFT")]
    g = m[m["tramo"] == "global"].iloc[0]
    status = "supported" if g["p_DM_HLN"] < ALPHA else "not_detected"
    ids.append(cl.add("RQ3", f"LightGBM - TFT global test MAE difference {g['dMAE']:+.4f} °C (DM-HLN p = {_p(g['p_DM_HLN'])}, "
                      f"Wilcoxon p = {_p(g['p_Wilcoxon'])}, 95 % window CI [{g['IC_cluster_inf']:+.4f}, "
                      f"{g['IC_cluster_sup']:+.4f}]).", status,
                      "steps/15_statistical_inference/tables/T3_main_comparison.csv", dMAE_C=g["dMAE"],
                      p_DM_HLN=g["p_DM_HLN"], p_Wilcoxon=g["p_Wilcoxon"],
                      ci95=[g["IC_cluster_inf"], g["IC_cluster_sup"]], MDE_80=g["MDE_80"]))
    for _, r in m[m["tramo"] != "global"].iterrows():
        ids.append(cl.add("RQ3", f"LightGBM - TFT, {BAND_LABEL[r['tramo']]}: {r['dMAE']:+.4f} °C (DM-HLN p = "
                          f"{_p(r['p_DM_HLN'])}, descriptive).", "descriptive",
                          "steps/15_statistical_inference/tables/T3_main_comparison.csv", band=r["tramo"],
                          dMAE_C=r["dMAE"], p_DM_HLN=r["p_DM_HLN"], ci95=[r["IC_cluster_inf"], r["IC_cluster_sup"]]))
    s = sec[(sec["conjunto"] == "prueba_corregido") & (sec["tramo"] == "global")]
    n_sig = int((s["p_Holm"] < ALPHA).sum())
    for _, r in s.iterrows():
        ids.append(cl.add("RQ3", f"{name(r['A'])} - {name(r['B'])}, global test MAE: {r['dMAE']:+.4f} °C (95 % window CI "
                          f"[{r['IC_cluster_inf']:+.4f}, {r['IC_cluster_sup']:+.4f}], Holm p = {_p(r['p_Holm'])}).",
                          "supported" if r["p_Holm"] < ALPHA else "not_detected",
                          "steps/15_statistical_inference/tables/T4_secondary_comparisons.csv", dMAE_C=r["dMAE"],
                          p_Holm=r["p_Holm"], ci95=[r["IC_cluster_inf"], r["IC_cluster_sup"]]))
    return {"answer": ("Best operational model by band (test 2025): " + "; ".join(best) + ". "
                       f"The main LightGBM vs TFT difference is {g['dMAE']:+.4f} °C (DM-HLN p = {_p(g['p_DM_HLN'])}), "
                       f"{'statistically supported' if status == 'supported' else 'not statistically detectable'}; "
                       f"{n_sig} of {len(s)} secondary comparisons survive Holm."),
            "status": status, "claims": ids,
            "caveats": ["Rankings within a band are descriptive; only the global main and secondary families are "
                        "confirmatory.", "TFT uses the manuscript learning rate (1.1e-5); TFT_sens_lr is the "
                        "declared sensitivity run."]}


def rq4(cl: Claims, prob: pd.DataFrame, jer: pd.DataFrame) -> dict:
    ids = []
    jer = jer.assign(modelo_nombre=[name(m) + ("" if m.endswith("#cal") else " (native quantiles)") for m in jer["modelo"]])
    p = prob[(prob["conjunto"] == "prueba_corregido")]
    for _, r in p[p["tramo"] == "global"].iterrows():
        ok = bool(r["nominal_dentro_IC"])
        ids.append(cl.add("RQ4", f"{name(r['modelo'])} native P10-P90 coverage {r['PICP']:.3f} (95 % CI "
                          f"[{r['PICP_IC_inf']:.3f}, {r['PICP_IC_sup']:.3f}]) vs nominal 0.80: "
                          f"{'0.80 inside the interval' if ok else '0.80 outside the interval (miscalibrated)'}.",
                          "descriptive", "steps/15_statistical_inference/tables/T2_TFT_probabilistic_CI.csv",
                          model=r["modelo"], picp=r["PICP"], ci95=[r["PICP_IC_inf"], r["PICP_IC_sup"]],
                          mpiw_C=r["MPIW"], nominal_inside_ci=ok))
    j = jer[jer["conjunto"] == "prueba_corregido"]
    best = []
    for tramo, g in j.groupby("tramo", sort=False):
        b = g.sort_values("rango_QL").iloc[0]
        best.append(f"{BAND_LABEL[tramo]}: {b['modelo_nombre']} (QL {b['QL_media']:.3f})")
        ids.append(cl.add("RQ4", f"Lowest mean quantile loss in {BAND_LABEL[tramo]}: {b['modelo_nombre']} "
                          f"(QL {b['QL_media']:.3f} °C, PICP {b['PICP']:.3f}).", "new_analysis",
                          "steps/12_calibration/jerarquia_calibracion.csv", band=tramo, model=b["modelo"],
                          ql_C=b["QL_media"], picp=b["PICP"]))
    g = j[j["tramo"] == "global"]
    inside = g[g["nominal_dentro_IC"].astype(bool)]["modelo_nombre"].tolist()
    ids.append(cl.add("RQ4", f"Models whose 95 % coverage interval contains 0.80 in 2025 (global): "
                      f"{', '.join(inside) if inside else 'none'}.", "new_analysis",
                      "steps/12_calibration/jerarquia_calibracion.csv", models=inside))
    tft = p[(p["tramo"] == "global") & (p["modelo"] == "TFT")]
    tft_txt = (f"Native TFT intervals cover {tft['PICP'].iloc[0]:.3f} of observations (nominal 0.80). "
               if len(tft) else "")
    return {"answer": tft_txt + "After residual-quantile recalibration on 2024 (new analysis), the lowest quantile "
                      "loss by band is: " + "; ".join(best) + ".",
            "status": "new_analysis", "claims": ids,
            "caveats": ["Stage 12 is a NEW analysis not in the original submission; review before citing.",
                        "Residual quantiles are fitted per band on 12 validation windows (288-4608 hours per band)."]}


def rq5(cl: Claims, prec: pd.DataFrame, met: pd.DataFrame) -> dict:
    ids, lines = [], []
    p = prec[(prec["conjunto"] == "prueba_corregido") & (prec["tramo"] == "global")]
    for _, r in p.iterrows():
        status, txt = verdict(r["dMAE"], r["p_Holm"], r["IC_cluster_inf"], r["IC_cluster_sup"], r.get("MDE_80"))
        lines.append(f"{r['politica']} - P2 {r['dMAE']:+.4f} °C (Holm p = {_p(r['p_Holm'])})")
        ids.append(cl.add("RQ5", f"Rainfall policy {r['politica']} minus P2, global test MAE: {r['dMAE']:+.4f} °C — {txt}.",
                          status, "steps/15_statistical_inference/tables/T6_precipitation_CI.csv", policy=r["politica"],
                          dMAE_C=r["dMAE"], p_Holm=r["p_Holm"], ci95=[r["IC_cluster_inf"], r["IC_cluster_sup"]]))
    g = met[(met["conjunto"] == "prueba_corregido")].set_index(["modelo", "tramo"])
    c1, c0 = "LightGBM|W1|D1|anom|P2|C1", "LightGBM|W1|D1|anom|P2|C0"
    if (c1, "global") in g.index:
        d = g.loc[(c1, "global"), "MAE"] - g.loc[(c0, "global"), "MAE"]
        ids.append(cl.add("RQ5", f"With humidity, wind and T_dep observed at the valid time (C1, NOT operational) the "
                          f"same LightGBM reaches {g.loc[(c1, 'global'), 'MAE']:.3f} °C vs {g.loc[(c0, 'global'), 'MAE']:.3f} "
                          f"°C under C0 ({d:+.3f} °C): an upper bound on what an exogenous forecast could add.",
                          "descriptive", "steps/15_statistical_inference/tables/T1_point_metrics_CI.csv",
                          mae_C1=g.loc[(c1, "global"), "MAE"], mae_C0=g.loc[(c0, "global"), "MAE"], diff_C=d))
        bands = [(t, g.loc[(c1, t), "MAE"] - g.loc[(c0, t), "MAE"]) for t in BAND_LABEL if t != "global"
                 and (c1, t) in g.index]
        ids.append(cl.add("RQ5", "C1 minus C0 MAE by band: " + "; ".join(f"{BAND_LABEL[t]} {v:+.3f} °C" for t, v in bands)
                          + ".", "descriptive", "steps/15_statistical_inference/tables/T1_point_metrics_CI.csv",
                          by_band={t: v for t, v in bands}))
        lines.append(f"C1 oracle - C0 {d:+.3f} °C")
    return {"answer": "Global test MAE differences: " + "; ".join(lines) + ". Rainfall policies are judged by their "
                      "Holm-adjusted tests; C1 is a non-operational upper bound reported descriptively.",
            "status": "mixed", "claims": ids,
            "caveats": ["C1 uses observations at the valid time and is a diagnostic upper bound, never an operational model."]}


X = S / "13_explainability"
R = S / "14_robustness"


def rq6(cl: Claims) -> dict:
    """Explainability: descriptive by nature (SHAP describes the fitted models, it is not a test)."""
    ids, lines = [], []
    g = pd.read_csv(X / "shap_grupos_arboles.csv")
    lg = g[g["modelo"] == D.PRINCIPAL]
    for tramo, s in lg.groupby("tramo", sort=False):
        s = s.sort_values("proporcion", ascending=False)
        top = s.iloc[0]
        ids.append(cl.add("RQ6", f"LightGBM, {BAND_LABEL[tramo]}: the largest SHAP share comes from {top['grupo']} "
                          f"({top['proporcion']:.0%}); next {s.iloc[1]['grupo']} ({s.iloc[1]['proporcion']:.0%}).",
                          "descriptive", "steps/13_explainability/shap_grupos_arboles.csv", band=tramo,
                          shares={r.grupo: r.proporcion for r in s.itertuples()}))
        if tramo in ("001-024", "337-720"):
            lines.append(f"LightGBM {BAND_LABEL[tramo]}: {top['grupo']} {top['proporcion']:.0%}")
    gl = lg[lg["tramo"] == "global"].set_index("grupo")["proporcion"]
    small = {k: float(gl.get(k, 0.0)) for k in ("T_dep", "Wind", "Humidity", "Pressure", "Rainfall")}
    ids.append(cl.add("RQ6", "LightGBM, all lead times: SHAP share of the exogenous histories "
                      + ", ".join(f"{k} {v:.0%}" for k, v in small.items()) + ".", "descriptive",
                      "steps/13_explainability/shap_grupos_arboles.csv", shares=small))
    ng = pd.read_csv(X / "atribucion_redes_grupos.csv")
    nl = pd.read_csv(X / "atribucion_redes_rezagos.csv")
    for net in [m for m in ("LSTM", "TFT", "TFT_sens_lr") if m in set(ng["modelo"])]:
        s = ng[(ng["modelo"] == net) & (ng["tramo"] == "global")].sort_values("proporcion", ascending=False)
        l24 = float(nl[(nl["modelo"] == net) & (nl["tramo"] == "global") & (nl["rezago_h"] <= 24)]["proporcion"].sum())
        ids.append(cl.add("RQ6", f"{name(net)}: largest attribution share from {s.iloc[0]['grupo']} "
                          f"({s.iloc[0]['proporcion']:.0%}); {l24:.0%} of the history attribution lies in the last 24 h "
                          "before the origin.", "descriptive", "steps/13_explainability/atribucion_redes_grupos.csv",
                          top_group=s.iloc[0]["grupo"], share=float(s.iloc[0]["proporcion"]), share_last_24h=l24))
        lines.append(f"{name(net)}: {s.iloc[0]['grupo']} {s.iloc[0]['proporcion']:.0%}, last 24 h {l24:.0%}")
    return {"answer": "SHAP attributions (descriptive): " + "; ".join(lines) + ".", "status": "descriptive",
            "claims": ids,
            "caveats": ["SHAP explains the fitted models, not the atmosphere; whether an input improves accuracy is "
                        "answered by the ablation (RQ1, RQ2).",
                        "Network attributions explain the mean forecast of each lead-time band, not each hourly "
                        "value; they use expected gradients against training-period baselines (completeness: "
                        "completitud_redes.csv; stability with other baselines and 2x samples: "
                        "atribucion_redes_estabilidad.csv).",
                        "A small share for an input says where the fitted model puts its weight, not whether the "
                        "model could have learned to use it."]}


def robustness_claims(cl: Claims) -> dict:
    """Claims of stage 14 attached to RQ3 (accuracy) and RQ4 (coverage)."""
    out = {"RQ3": [], "RQ4": []}
    sk = pd.read_csv(R / "habilidad_origenes_diarios.csv")
    sk = sk[sk["subconjunto"] == "all"]
    n = int(sk["n_origenes"].iloc[0]) if len(sk) else 0
    for _, r in sk[sk["modelo"].isin([D.PRINCIPAL, "LSTM", "TFT"])].iterrows():
        lo, hi, ph = r["habilidad_IC_inf"], r["habilidad_IC_sup"], r["p_Holm_habilidad"]
        status = "supported" if ph < ALPHA else "not_detected"
        out["RQ3"].append(cl.add("RQ3", f"Robustness, {n} daily origins of 2025: {name(r['modelo'])} skill vs climatology "
                                 f"in {BAND_LABEL[r['tramo']]} = {r['habilidad']:+.3f} (95 % block-bootstrap CI "
                                 f"[{lo:+.3f}, {hi:+.3f}], Holm p = {_p(ph)}).", status,
                                 "steps/14_robustness/habilidad_origenes_diarios.csv",
                                 band=r["tramo"], skill=r["habilidad"], ci95=[lo, hi], p_Holm=ph, n_origins=n))
    d = pd.read_csv(R / "diferencias_origenes_diarios.csv")
    for _, r in d[d["tramo"] == "global"].iterrows():
        out["RQ3"].append(cl.add("RQ3", f"Robustness, {n} daily origins: LightGBM - {name(r['B'])} global MAE "
                                 f"{r['dMAE']:+.4f} °C (95 % CI [{r['IC_inf']:+.4f}, {r['IC_sup']:+.4f}], Holm p = "
                                 f"{_p(r['p_Holm'])}).", "supported" if r["p_Holm"] < ALPHA else "not_detected",
                                 "steps/14_robustness/diferencias_origenes_diarios.csv", dMAE_C=r["dMAE"],
                                 ci95=[r["IC_inf"], r["IC_sup"]], p_Holm=r["p_Holm"]))
    bs = pd.read_csv(R / "sensibilidad_bloque.csv")
    for b_ in ("TFT", "REF|Climatologia"):
        g = bs[(bs["B"] == b_) & (bs["tramo"] == "global")].sort_values("bloque_origenes")
        if len(g):
            allsig, nosig = bool((g["p_Holm"] < ALPHA).all()), bool((g["p_Holm"] >= ALPHA).all())
            out["RQ3"].append(cl.add("RQ3", f"Block-length sensitivity: LightGBM - {name(b_)} global MAE, Holm p = "
                                     + ", ".join(f"{_p(r.p_Holm)} (block {int(r.bloque_origenes)})" for r in g.itertuples())
                                     + (": same conclusion for every block length." if allsig or nosig else
                                        ": the conclusion depends on the block length."),
                                     "supported" if allsig else "not_detected" if nosig else "descriptive",
                                     "steps/14_robustness/sensibilidad_bloque.csv",
                                     p_holm_by_block={int(r.bloque_origenes): r.p_Holm for r in g.itertuples()}))
    sr = pd.read_csv(R / "semillas_resumen.csv")
    for _, r in sr[sr["tramo"] == "global"].iterrows():
        out["RQ3"].append(cl.add("RQ3", f"Seed sensitivity: global test MAE of {name(r['modelo'])} ranges "
                                 f"{r['MAE_min']:.3f}-{r['MAE_max']:.3f} °C over {int(r['n_semillas'])} seeds; LightGBM "
                                 f"({r['MAE_LightGBM']:.3f} °C; no row or feature subsampling, so one run) is "
                                 + ("better than every seed." if r["LightGBM_mejor_en_todas"] else
                                    "worse than every seed." if r["LightGBM_mejor_en_ninguna"] else
                                    "inside that range."), "descriptive", "steps/14_robustness/semillas_resumen.csv",
                                 mae_min=r["MAE_min"], mae_max=r["MAE_max"], mae_lightgbm=r["MAE_LightGBM"]))
    cv = pd.read_csv(R / "cobertura_origenes_diarios.csv")
    for _, r in cv[cv["tramo"] == "global"].iterrows():
        inside = r["PICP_IC_inf"] <= 0.8 <= r["PICP_IC_sup"]
        out["RQ4"].append(cl.add("RQ4", f"Robustness, {n} daily origins: {r['modelo_nombre']} P10-P90 coverage "
                                 f"{r['PICP']:.3f} (95 % CI [{r['PICP_IC_inf']:.3f}, {r['PICP_IC_sup']:.3f}]); 0.80 "
                                 f"{'inside' if inside else 'outside'} the interval.",
                                 "new_analysis" if r["modelo"].endswith("#cal") else "descriptive",
                                 "steps/14_robustness/cobertura_origenes_diarios.csv", model=r["modelo"],
                                 picp=r["PICP"], ci95=[r["PICP_IC_inf"], r["PICP_IC_sup"]], nominal_inside_ci=bool(inside)))
    return out


def main(ctx) -> None:
    stages = list(C.PIPELINE["stages"])
    mine = ctx.spec.id
    earlier = stages[:stages.index(mine)]

    with ctx.step("collect stage records"):
        recs = {s: _summary(s) for s in earlier}
        bad = [s for s, r in recs.items() if r.get("status") != "ok"]
        ctx.check("RQ-T01", "Every earlier stage finished with status ok", not bad, f"not ok: {bad or 'none'}")
        modes = sorted({r.get("mode") for r in recs.values()})
        if ctx.smoke or "smoke" in modes:
            ctx.note("SMOKE RUN: numbers come from shortened training and B = 200; do not cite them.")

    with ctx.step("answer RQ0-RQ6"):
        cl = Claims()
        abl = pd.read_csv(T / "T5_ablation_effects_CI.csv")
        answers = {"RQ0": rq0(cl), "RQ1": rq12(cl, abl, "RQ1"), "RQ2": rq12(cl, abl, "RQ2"),
                   "RQ3": rq3(cl, pd.read_csv(S / "11_evaluation" / "jerarquia_por_tramo.csv"),
                              pd.read_csv(T / "T3_main_comparison.csv"), pd.read_csv(T / "T4_secondary_comparisons.csv")),
                   "RQ4": rq4(cl, pd.read_csv(T / "T2_TFT_probabilistic_CI.csv"),
                              pd.read_csv(S / "12_calibration" / "jerarquia_calibracion.csv")),
                   "RQ5": rq5(cl, pd.read_csv(T / "T6_precipitation_CI.csv"), pd.read_csv(T / "T1_point_metrics_CI.csv")),
                   "RQ6": rq6(cl)}
        for k, ids in robustness_claims(cl).items():
            answers[k]["claims"] += ids
        answers["RQ3"]["caveats"].append("Robustness (stage 14): 336 overlapping daily origins with block-bootstrap "
                                         "intervals and extra random seeds; see the RQ3 claims marked 'Robustness'.")
        subq = C.PIPELINE["sub_questions"]
        for k, a in answers.items():
            a.update({"title": subq[k]["title"], "question": " ".join(subq[k]["question"].split()),
                      "stages": [s for s in stages if k in C.PIPELINE["stages"][s].get("rq", [])]})
            ctx.result(f"{k}.status", a["status"], "", subq[k]["title"], "rag/rq_answers.yaml")
        ctx.check("RQ-T03", "Every sub-question RQ0-RQ6 has an answer with at least one claim",
                  set(answers) == set(subq) and all(a["claims"] for a in answers.values()))
        missing = [c["id"] for c in cl.items if not (C.OUTPUTS / c["source"]).is_file()]
        ctx.check("RQ-T02", "Every claim cites a file that exists", not missing, f"{len(cl.items)} claims; "
                  f"missing source: {missing or 'none'}")

    with ctx.step("write the RAG files"):
        now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        head = {"paper": "c17-2026", "generated_utc": now, "mode": ctx.mode, "modes_of_inputs": modes,
                "research_question": " ".join(C.PIPELINE["research_question"].split()),
                "research_question_es": " ".join(C.PIPELINE["research_question_es"].split()),
                "decision_rule": "supported = Holm-adjusted p < 0.05 (DM-HLN p for the single main comparison); "
                                 "not_detected = otherwise, reported with its 95 % window CI and MDE, never as "
                                 "equivalence; descriptive = no test; new_analysis = stage 12 (not in the original "
                                 "submission)."}
        C.write_yaml({**head, "answers": answers}, C.RAG / "rq_answers.yaml")
        C.write_yaml({**head, "claims": cl.items}, C.RAG / "claims.yaml")
        files, stage_rows = [], []
        for s, r in recs.items():
            stage_rows.append({"stage": s, "title": r.get("title"), "rq": r.get("rq"), "status": r.get("status"),
                               "mode": r.get("mode"), "elapsed_s": r.get("elapsed_s"),
                               "checks": {k: r.get("checks", {}).get(k) for k in ("passed", "failed", "skipped")}, "depends_on": r.get("depends_on"),
                               "summary": f"steps/{s}/summary.json"})
            for a in r.get("artifacts", []):
                files.append({"stage": s, **a})
        index = {**head, "how_to_use": "Start at rq_answers.yaml (answers) or claims.yaml (citable numbers); every "
                 "claim names its source file, which is listed below with its description and columns. Stage "
                 "records (steps/<stage>/summary.json) hold checks, key results, timings and errors.",
                 "stages": stage_rows, "files": files,
                 "rag_files": ["rag/rq_answers.yaml", "rag/claims.yaml", "rag/index.json", "rag/pipeline.json",
                               "rag/glossary.yaml", "rag/REPORT.md"]}
        C.write_json(index, C.RAG / "index.json")
        C.write_yaml(index, C.RAG / "index.yaml")
        graph = {**C.PIPELINE, "status": {s: recs[s].get("status") for s in recs}}
        C.write_json(graph, C.RAG / "pipeline.json")
        C.write_yaml(GLOSSARY, C.RAG / "glossary.yaml")
        md = [f"# c17-2026 — research-question synthesis ({ctx.mode} run, {now})", "",
              f"**Research question.** {head['research_question']}", "",
              f"**Decision rule.** {head['decision_rule']}", ""]
        if "smoke" in modes:
            md += ["> SMOKE RUN — shortened training and B = 200. Do not cite these numbers.", ""]
        for k, a in answers.items():
            md += [f"## {k} — {a['title']}", "", f"*{a['question']}*", "", f"**Answer ({a['status']}).** {a['answer']}", ""]
            for c in cl.items:
                if c["rq"] == k:
                    md.append(f"- `{c['id']}` [{c['status']}] {c['statement']} (`{c['source']}`)")
            md += [""] + [f"> Caveat: {x}" for x in a["caveats"]] + [""]
        md += ["## Stages", "", "| stage | status | checks | seconds |", "|---|---|---|---|"]
        for r in stage_rows:
            ck = r["checks"]
            md.append(f"| {r['stage']} | {r['status']} | {ck['passed']} ok / {ck['failed']} failed / {ck['skipped']} skipped "
                      f"| {r['elapsed_s']} |")
        C.write_text(C.RAG / "REPORT.md", "\n".join(md) + "\n")
        for name, d in (("rq_answers.yaml", "Answers to RQ0-RQ5 with evidence and caveats"),
                        ("claims.yaml", "Atomic citable claims: statement, numbers, status, source file"),
                        ("index.json", "Index of every file of the run with descriptions and columns"),
                        ("index.yaml", "Same index in YAML"), ("pipeline.json", "Stage graph with status"),
                        ("glossary.yaml", "Terms used in the files"), ("REPORT.md", "Human-readable synthesis")):
            ctx.register(C.RAG / name, d)
        ctx.result("claims", len(cl.items), "claims", "atomic claims written", "rag/claims.yaml",
                   by_status={s: sum(1 for c in cl.items if c["status"] == s) for s in
                              sorted({c["status"] for c in cl.items})})


if __name__ == "__main__":
    raise SystemExit(run_stage("17_rq_synthesis", main, RESULTS_VERSION))

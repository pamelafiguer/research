# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 15_statistical_inference — which differences are distinguishable from sampling noise (RQ1-RQ5).

Why: the 720 hourly errors of one forecast origin are strongly dependent, so
the unit of inference is the origin (12 independent windows per set), not the
hour. This stage turns the descriptive results of 06, 07 and 11 into
inference:

  * MAE, RMSE, MBE, MASE and TFT calibration with 95 % window-bootstrap intervals (T1, T2);
  * main comparison LightGBM vs TFT (and vs the lr-sensitivity TFT): Diebold-Mariano
    with the Harvey-Leybourne-Newbold correction on window means (t with 11 df),
    exact Wilcoxon, paired window bootstrap and moving-block bootstrap inside windows
    with blocks of 24, 72 and 168 h (T3, T3b);
  * secondary comparisons with Holm correction (T4);
  * 2x2x2 ablation effects (anomaly, T_dep, wind) with intervals and Holm (T5);
  * rainfall policy P0/P1 vs P2 (T6);
  * sensitivity of an hourly DM test to the HAC bandwidth, showing why hour-level
    tests overstate significance (T7);
  * reconciliation with the earlier figures on the original calendar (T8).

A p-value >= 0.05 is reported as "no detectable difference", never as equivalence;
each non-significant result carries its interval and the minimum detectable effect.

Depends on: 03_training_artifacts (MASE scale), 11_evaluation (combined forecasts and metrics).
Writes    : steps/15_statistical_inference/tables/  T1-T8 as CSV and LaTeX (booktabs) + T00_index.csv
            steps/15_statistical_inference/inferencia_meta.json  B, block lengths, Newey-West bandwidth
Checks    : F4-T00 artifacts verified · F4-T01 complete panels · F4-T02 metrics = 11_evaluation ·
            F4-T03 empirical size of DM-HLN · F4-T04 DM-HLN = one-sample t; Holm on a known case ·
            F4-T05 MBB blocks never cross windows · F4-T06 bootstrap reproducible
Methodology: src/c17_statistics.py (verbatim).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

import _common as C
import _data as D
from _stage import run_stage

RESULTS_VERSION = 1


def main(ctx) -> None:
    from scipy import stats
    import c17_integrity as f1
    import c17_statistics as st
    from c17_statistics import ARBOLES, CLIM, PRINCIPAL_A, comparar, fmt_ic, fmt_p, holm, interpretar, nombre, \
        tabla_latex

    c = D.cfg()
    B = int(C.CONFIG["smoke"]["bootstrap_B"]) if ctx.smoke else st.ConfigF4().B
    c4 = st.ConfigF4(B=B)
    H = c.horizonte
    tramos = ["global"] + [f"{a:03d}-{b:03d}" for a, b in c.tramos_horizonte]
    T = ctx.out / "tables"
    T.mkdir(parents=True, exist_ok=True)
    ctx.log.info(f"B = {c4.B} · blocks {c4.bloques}")

    with ctx.step("inputs and consistency with 03 and 11"):
        f1.fijar_semilla(c4.semilla)
        pred = D.read_long(C.STEPS / "11_evaluation" / "predicciones_combinadas.parquet")
        art_json = C.read_json(C.STEPS / "03_training_artifacts" / "artefactos_entrenamiento.json")
        escala = float(art_json["escala_mase"]["m24"])
        serie = D.load_series()
        art = D.load_artifacts(serie, c)       # raises if it differs from 03
        ctx.check("F4-T00", "Training artifacts rebuilt from the stored series identical to 03_training_artifacts",
                  f1.sha256_artefactos(art) == art_json["sha256_artefactos"], f"MASE scale {escala:.6f} °C")
        paneles, control = st.construir_paneles(pred, H)
        modelos = sorted(set(pred["modelo"]))
        ctx.check("F4-T01", "Complete panels (12 x 720 per model and set) with the same target for every model",
                  control["y_identica_entre_modelos"] and control["filas_por_modelo_ok"]
                  and all(len(p.yhat) == len(modelos) and p.y.shape == (12, H) for p in paneles.values()),
                  f"{len(modelos)} models x {len(paneles)} sets")
        met11 = pd.read_csv(C.STEPS / "11_evaluation" / "metricas_puntuales_todas.csv")

    with ctx.step("point and probabilistic metrics with 95 % window-bootstrap intervals"):
        orden_mod = [CLIM, "REF|Persistencia_diaria", PRINCIPAL_A, *ARBOLES, "LSTM", "TFT", "TFT_sens_lr",
                     "LightGBM|W1|D1|anom|P2|C1"]
        met = pd.concat([st.metricas_con_ic(p, orden_mod, escala, tramos, c4) for p in paneles.values()],
                        ignore_index=True)
        chk = met.merge(met11, on=["modelo", "conjunto", "tramo"], suffixes=("", "_11"))
        ok = all(np.allclose(chk[k], chk[f"{k}_11"], rtol=1e-12, atol=1e-12) for k in ("MAE", "RMSE", "MBE", "MASE"))
        ctx.check("F4-T02", "Point metrics recomputed from the panels = 11_evaluation (tolerance 1e-12)",
                  ok and len(chk) == len(met), f"{len(chk)} rows compared")
        prob = pd.concat([st.probabilisticas_con_ic(p, tramos, c4) for p in paneles.values()], ignore_index=True)

    with ctx.step("validity of the tests (size, Wilcoxon, Holm)"):
        rng = st.rng_para("simulacion_tamano", c4.semilla)
        rech = 0
        for _ in range(c4.sims_tamano_dm):
            rech += st.dm_hln_ventanas(rng.standard_normal(12))["p_DM_HLN"] < 0.05
        tam = rech / c4.sims_tamano_dm
        ctx.check("F4-T03", "Empirical size of DM-HLN (K = 12, H0 true) close to 0.05", 0.04 <= tam <= 0.06,
                  f"{tam:.4f} over {c4.sims_tamano_dm} simulations")
        x = rng.standard_normal(12)
        t_ref = stats.ttest_1samp(x, 0.0)
        ctx.check("F4-T04", "DM-HLN (h = 1) equals the one-sample t test; Holm verified on a known case",
                  np.isclose(st.dm_hln_ventanas(x)["p_DM_HLN"], t_ref.pvalue, rtol=1e-12)
                  and np.allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02]))

    with ctx.step("main comparison LightGBM vs TFT"):
        verif: dict = {}
        comp_p = []
        for conj, p in paneles.items():
            for tramo in tramos:
                for b in ("TFT", "TFT_sens_lr"):
                    if b not in p.yhat:
                        continue
                    r = comparar(p, PRINCIPAL_A, b, tramo, c4, f"princ|{conj}|{b}|{tramo}", True, verif)
                    r["familia"] = "principal" if b == "TFT" else "sensibilidad TFT"
                    r["interpretacion"] = interpretar(r, "p_DM_HLN", c4.alfa)
                    comp_p.append(r)
        comp_p = pd.DataFrame(comp_p)
        ctx.check("F4-T05", "Moving blocks contiguous and always inside their window (none crosses a boundary)",
                  bool(verif.get("dentro_de_ventana", False)))
        r0 = comparar(paneles["prueba_corregido"], PRINCIPAL_A, "TFT", "global", c4,
                      "princ|prueba_corregido|TFT|global", True)
        ref0 = comp_p[(comp_p.conjunto == "prueba_corregido") & (comp_p.B == "TFT") & (comp_p.tramo == "global")].iloc[0]
        ctx.check("F4-T06", "Bootstrap reproducible: repeating with the same seed gives identical intervals",
                  all(r0[k] == ref0[k] for k in ("IC_cluster_inf", "IC_MBB24_inf", "IC_MBB168_sup")))
        pc = paneles["prueba_corregido"]
        D_ = np.abs(pc.error(PRINCIPAL_A)) - np.abs(pc.error("TFT"))
        curva = st.dm_hac_curva(D_).assign(B="TFT")
        if "TFT_sens_lr" in pc.yhat:
            D2 = np.abs(pc.error(PRINCIPAL_A)) - np.abs(pc.error("TFT_sens_lr"))
            curva = pd.concat([curva, st.dm_hac_curva(D2).assign(B="TFT_sens_lr")], ignore_index=True)
        N = int((~np.isnan(D_)).sum())
        L_nw = int(math.floor(4 * (N / 100) ** (2 / 9)))
        sel = curva[curva["L"].isin([0, L_nw, 24, 72, 168, H - 1])].copy()
        sel["etiqueta_L"] = sel["L"].map(lambda L: "Newey–West automático" if L == L_nw else f"L = {L} h")
        g = ref0
        ctx.log.info(f"ΔMAE = {g.dMAE:+.4f} °C · DM-HLN t = {g.DM_HLN:.3f} (p = {g.p_DM_HLN:.4f}) · Wilcoxon p = "
                     f"{g.p_Wilcoxon:.4f} · window CI [{g.IC_cluster_inf:+.4f}, {g.IC_cluster_sup:+.4f}]")
        src = "steps/15_statistical_inference/tables/T3_main_comparison.csv"
        ctx.result("main.dMAE_LightGBM_minus_TFT", float(g.dMAE), "°C",
                   "global MAE difference LightGBM - TFT, test 2025 corrected (negative favours LightGBM)", src,
                   rq="RQ3", ci95_windows=[float(g.IC_cluster_inf), float(g.IC_cluster_sup)],
                   p_DM_HLN=float(g.p_DM_HLN), p_Wilcoxon=float(g.p_Wilcoxon), MDE_80=float(g.MDE_80),
                   **{f"ci95_MBB{L}": [float(g[f"IC_MBB{L}_inf"]), float(g[f"IC_MBB{L}_sup"])] for L in c4.bloques})
        for _, r in comp_p[(comp_p.conjunto == "prueba_corregido") & (comp_p.B == "TFT")].iterrows():
            ctx.result(f"main_by_band.{r.tramo}", float(r.dMAE), "°C", f"LightGBM - TFT, band {r.tramo} (descriptive, "
                       "no multiplicity adjustment)", src, rq="RQ3", p_DM_HLN=float(r.p_DM_HLN),
                       ci95_windows=[float(r.IC_cluster_inf), float(r.IC_cluster_sup)])

    with ctx.step("secondary comparisons (Holm)"):
        pares = [(PRINCIPAL_A, b) for b in ("TFT_sens_lr", "LSTM", *ARBOLES) if b in pc.yhat] + \
                [(m, CLIM) for m in (PRINCIPAL_A, *ARBOLES, "LSTM", "TFT", "TFT_sens_lr") if m in pc.yhat]
        sec = []
        for conj, p in paneles.items():
            for tramo in tramos:
                for a, b in pares:
                    r = comparar(p, a, b, tramo, c4, f"sec|{conj}|{a}|{b}|{tramo}", mbb=False)
                    r["familia"] = "secundaria"
                    sec.append(r)
        sec = pd.DataFrame(sec)
        sec["p_Holm"] = np.nan
        for _, idx in sec.groupby(["conjunto", "tramo"]).groups.items():
            sec.loc[idx, "p_Holm"] = holm(sec.loc[idx, "p_DM_HLN"].to_numpy())
        sec["inferencia"] = np.where((sec["conjunto"] == "prueba_corregido") & (sec["tramo"] == "global"),
                                     f"confirmatory (Holm, {len(pares)} tests)", "descriptive")
        sec["interpretacion"] = [interpretar(r, "p_Holm", c4.alfa) for r in sec.to_dict("records")]
        for _, r in sec[(sec.conjunto == "prueba_corregido") & (sec.tramo == "global")].iterrows():
            ctx.result(f"secondary.{nombre(r.A)}_minus_{nombre(r.B)}", float(r.dMAE), "°C",
                       f"{r.A_nombre} - {r.B_nombre}, global MAE, test 2025 (Holm family)",
                       "steps/15_statistical_inference/tables/T4_secondary_comparisons.csv", rq="RQ3",
                       p_DM_HLN=float(r.p_DM_HLN), p_Holm=float(r.p_Holm),
                       ci95_windows=[float(r.IC_cluster_inf), float(r.IC_cluster_sup)])

    with ctx.step("rainfall policy and ablation with intervals"):
        prec = []
        for conj, p in paneles.items():
            for tramo in tramos:
                for pol in ("P0", "P1"):
                    a = f"LightGBM|W1|D1|anom|{pol}|C0"
                    if a in p.yhat:
                        r = comparar(p, a, PRINCIPAL_A, tramo, c4, f"prec|{conj}|{pol}|{tramo}", mbb=False)
                        r["politica"] = pol
                        prec.append(r)
        prec = pd.DataFrame(prec)
        if not prec.empty:
            prec["p_Holm"] = np.nan
            for _, idx in prec.groupby(["conjunto", "tramo"]).groups.items():
                prec.loc[idx, "p_Holm"] = holm(prec.loc[idx, "p_DM_HLN"].to_numpy())
            prec["interpretacion"] = [interpretar(r, "p_Holm", c4.alfa) for r in prec.to_dict("records")]
            for _, r in prec[(prec.conjunto == "prueba_corregido") & (prec.tramo == "global")].iterrows():
                ctx.result(f"rainfall.{r.politica}_minus_P2", float(r.dMAE), "°C",
                           f"LightGBM {r.politica} - P2, global MAE, test 2025",
                           "steps/15_statistical_inference/tables/T6_precipitation_CI.csv", rq="RQ5",
                           p_Holm=float(r.p_Holm), ci95_windows=[float(r.IC_cluster_inf), float(r.IC_cluster_sup)])
        abl = pd.concat([st.efectos_ablacion(p, tramos, c4) for p in paneles.values()], ignore_index=True)
        if not abl.empty:
            abl["p_Holm"] = np.nan
            for _, idx in abl.groupby(["conjunto", "tramo"]).groups.items():
                abl.loc[idx, "p_Holm"] = holm(abl.loc[idx, "p_HLN"].to_numpy())
            for _, r in abl[(abl.conjunto == "prueba_corregido")].iterrows():
                if r.efecto not in ("A_viento", "B_Tdep", "C_anomalia"):
                    continue
                ctx.result(f"ablation.{r.efecto}.{r.tramo}", float(r.estimacion), "°C",
                           f"factorial effect {r.efecto}, band {r.tramo}, test 2025 (negative = the '+' level helps)",
                           "steps/15_statistical_inference/tables/T5_ablation_effects_CI.csv",
                           rq="RQ1" if r.efecto == "C_anomalia" else "RQ2", p_HLN=float(r.p_HLN),
                           p_Holm=float(r.p_Holm), ci95_windows=[float(r.IC_inf), float(r.IC_sup)],
                           MDE_80=float(r.MDE_80))

    with ctx.step("tables (CSV + LaTeX)"):
        tabs: dict = {}
        m1 = met[met.conjunto == "prueba_corregido"].copy()
        t1 = m1.pivot_table(index="modelo_nombre", columns="tramo", values="MAE", aggfunc="first")
        t1_txt = pd.DataFrame(index=t1.index)
        for tr in tramos:
            s = m1[m1.tramo == tr].set_index("modelo_nombre")
            t1_txt[f"MAE {tr}"] = [fmt_ic(s.loc[i, "MAE"], s.loc[i, "MAE_IC_inf"], s.loc[i, "MAE_IC_sup"])
                                   for i in t1.index]
        sg = m1[m1.tramo == "global"].set_index("modelo_nombre")
        t1_txt["RMSE"] = [f"{sg.loc[i, 'RMSE']:.3f}" for i in t1.index]
        t1_txt["MBE"] = [f"{sg.loc[i, 'MBE']:+.3f}" for i in t1.index]
        t1_txt["MASE"] = [f"{sg.loc[i, 'MASE']:.3f}" for i in t1.index]
        orden_n = [nombre(m) for m in orden_mod if nombre(m) in t1_txt.index]
        t1_txt = t1_txt.reindex(orden_n).reset_index().rename(columns={"modelo_nombre": "Modelo"})
        tabs["T1_point_metrics_CI"] = met
        tabla_latex(t1_txt[["Modelo", "MAE global", "MAE 001-024", "MAE 025-072", "MAE 073-168", "MAE 169-336",
                            "MAE 337-720"]], T / "T1_MAE_by_band_CI.tex",
                    "MAE (°C) e IC95 % por bootstrap de ventanas, prueba 2025 (calendario corregido)", "tab:mae_tramos",
                    "l" + "c" * 6, f"IC95 percentil, B = {c4.B}, remuestreo de los 12 orígenes. Tramos en horas de "
                    "anticipación.")
        tabla_latex(t1_txt[["Modelo", "RMSE", "MBE", "MASE"]], T / "T1b_RMSE_MBE_MASE.tex",
                    "RMSE, MBE (°C) y MASE globales, prueba 2025 (calendario corregido)", "tab:metricas_globales",
                    nota=f"MASE: MAE dividido por el MAE in-sample del pronóstico ingenuo estacional (m = 24) en "
                         f"entrenamiento ({escala:.4f} °C).")
        tabs["T2_TFT_probabilistic_CI"] = prob
        p2 = prob[(prob.conjunto == "prueba_corregido")].copy()
        t2 = pd.DataFrame({"Modelo": p2["modelo_nombre"], "Tramo": p2["tramo"],
                           "PICP (nominal 0.80)": [fmt_ic(a, b, cc) for a, b, cc in zip(p2.PICP, p2.PICP_IC_inf, p2.PICP_IC_sup)],
                           "MPIW (°C)": [fmt_ic(a, b, cc, 2) for a, b, cc in zip(p2.MPIW, p2.MPIW_IC_inf, p2.MPIW_IC_sup)],
                           "y < P10": [f"{v:.3f}" for v in p2.frac_bajo_P10],
                           "y > P90": [f"{v:.3f}" for v in p2.frac_sobre_P90],
                           "QL media": [fmt_ic(a, b, cc) for a, b, cc in zip(p2.QL_media, p2.QL_media_IC_inf, p2.QL_media_IC_sup)]})
        tabla_latex(t2, T / "T2_TFT_probabilistic.tex", "Evaluación probabilística del TFT por tramo de horizonte "
                    "(prueba corregida)", "tab:tft_prob", "llccccc",
                    "PICP: cobertura empírica del intervalo P10–P90; MPIW: ancho medio; QL: pérdida cuantílica media de "
                    "P10, P50 y P90. IC95 por bootstrap de ventanas.")
        tabs["T3_main_comparison"] = comp_p
        gp = comp_p[(comp_p.conjunto == "prueba_corregido") & (comp_p.tramo == "global")]
        filas3 = []
        for _, r in gp.iterrows():
            filas3 += [
                {"Comparación": f"LightGBM − {r.B_nombre}", "Método": "DM-HLN, 12 ventanas (t11)",
                 "Estadístico": f"{r.DM_HLN:.3f}", "p": fmt_p(r.p_DM_HLN),
                 "ΔMAE / IC95 (°C)": fmt_ic(r.media_ventanas, r.IC_t_inf, r.IC_t_sup)},
                {"Comparación": "", "Método": "Wilcoxon exacta, 12 ventanas", "Estadístico": f"W = {r.W:.0f}",
                 "p": fmt_p(r.p_Wilcoxon), "ΔMAE / IC95 (°C)": f"{r.n_ventanas_A_mejor}/12 ventanas a favor de LightGBM"},
                {"Comparación": "", "Método": "Bootstrap por ventanas", "Estadístico": "—", "p": "—",
                 "ΔMAE / IC95 (°C)": fmt_ic(r.dMAE, r.IC_cluster_inf, r.IC_cluster_sup, 4)}]
            for L in c4.bloques:
                filas3.append({"Comparación": "", "Método": f"MBB dentro de ventanas, L = {L} h", "Estadístico": "—",
                               "p": "—", "ΔMAE / IC95 (°C)": fmt_ic(r.dMAE, r[f"IC_MBB{L}_inf"], r[f"IC_MBB{L}_sup"], 4)})
        tabla_latex(pd.DataFrame(filas3), T / "T3_LightGBM_vs_TFT.tex", "Comparación pareada LightGBM vs TFT, prueba "
                    "2025 (calendario corregido), pérdida d = |e_LightGBM| − |e_TFT|", "tab:lgbm_tft", "lllll",
                    f"d < 0 favorece a LightGBM. Unidad de inferencia: el origen (12 ventanas independientes de 720 h). "
                    f"Bootstrap pareado con B = {c4.B} e IC percentil; los bloques del MBB no cruzan ventanas. Un p ≥ 0.05 "
                    "no implica equivalencia.")
        tp = comp_p[(comp_p.conjunto == "prueba_corregido")]
        t3b = pd.DataFrame({"Comparación": "LightGBM − " + tp.B_nombre, "Tramo": tp.tramo,
                            "ΔMAE (°C)": tp.dMAE.map(lambda v: f"{v:+.4f}"),
                            "IC95 ventanas": [f"[{a:+.3f}, {b:+.3f}]" for a, b in zip(tp.IC_cluster_inf, tp.IC_cluster_sup)],
                            "t (DM-HLN)": tp.DM_HLN.map(lambda v: f"{v:.2f}"), "p DM": tp.p_DM_HLN.map(fmt_p),
                            "p Wilcoxon": tp.p_Wilcoxon.map(fmt_p)})
        tabla_latex(t3b, T / "T3b_LightGBM_vs_TFT_by_band.tex", "Comparación LightGBM vs TFT por tramo de horizonte",
                    "tab:lgbm_tft_tramos", "llrcccc", "Análisis por tramo descriptivo (sin ajuste por multiplicidad).")
        tabs["T4_secondary_comparisons"] = sec
        s4 = sec[(sec.conjunto == "prueba_corregido") & (sec.tramo == "global")]
        t4 = pd.DataFrame({"Comparación (A − B)": s4.A_nombre + " − " + s4.B_nombre,
                           "ΔMAE (°C)": s4.dMAE.map(lambda v: f"{v:+.4f}"),
                           "IC95 ventanas": [f"[{a:+.3f}, {b:+.3f}]" for a, b in zip(s4.IC_cluster_inf, s4.IC_cluster_sup)],
                           "t (DM-HLN)": s4.DM_HLN.map(lambda v: f"{v:.2f}"), "p": s4.p_DM_HLN.map(fmt_p),
                           "p Holm": s4.p_Holm.map(fmt_p), "p Wilcoxon": s4.p_Wilcoxon.map(fmt_p)})
        tabla_latex(t4, T / "T4_secondary_comparisons.tex", "Comparaciones secundarias, prueba 2025 (corregido), "
                    "MAE global", "tab:secundarias", "lrccccc",
                    f"Holm sobre las {len(pares)} pruebas DM-HLN de la familia.")
        tabs["T5_ablation_effects_CI"] = abl
        if not abl.empty:
            a5 = abl[(abl.conjunto == "prueba_corregido") & (abl.tramo == "global")]
            t5 = pd.DataFrame({"Efecto": a5.efecto, "Estimación (°C)": a5.estimacion.map(lambda v: f"{v:+.4f}"),
                               "IC95 ventanas": [f"[{a:+.4f}, {b:+.4f}]" for a, b in zip(a5.IC_inf, a5.IC_sup)],
                               "t (HLN)": a5.t_HLN.map(lambda v: f"{v:.2f}"), "p": a5.p_HLN.map(fmt_p),
                               "p Holm": a5.p_Holm.map(fmt_p), "MDE80 (°C)": a5.MDE_80.map(lambda v: f"{v:.4f}")})
            tabla_latex(t5, T / "T5_ablation_effects.tex", "Efectos factoriales de la ablación 2×2×2 en LightGBM "
                        "(MAE global, prueba corregida)", "tab:ablacion", "lrccccc",
                        "Efecto = MAE medio con el nivel '+' − MAE medio con el nivel '−' (A: viento, B: T_dep, C: "
                        "objetivo en anomalía). Negativo: el nivel '+' reduce el error.")
        tabs["T6_precipitation_CI"] = prec
        if not prec.empty:
            p6 = prec[(prec.tramo == "global")]
            t6 = pd.DataFrame({"Conjunto": p6.conjunto, "Política − P2": p6.politica,
                               "ΔMAE (°C)": p6.dMAE.map(lambda v: f"{v:+.4f}"),
                               "IC95 ventanas": [f"[{a:+.4f}, {b:+.4f}]" for a, b in zip(p6.IC_cluster_inf, p6.IC_cluster_sup)],
                               "p DM-HLN": p6.p_DM_HLN.map(fmt_p), "p Holm": p6.p_Holm.map(fmt_p),
                               "p Wilcoxon": p6.p_Wilcoxon.map(fmt_p)})
            tabla_latex(t6, T / "T6_precipitation.tex", "Sensibilidad a la política de precipitación (LightGBM, "
                        "mismos orígenes), MAE global", "tab:precipitacion", "llrcccc")
        tabs["T7_DM_HAC_bandwidth"] = curva
        t7 = sel.pivot_table(index="etiqueta_L", columns="B", values="z_DM_HAC", aggfunc="first")
        t7 = t7.reset_index().rename(columns={"etiqueta_L": "Ancho de banda"})
        orden_L = ["L = 0 h", "Newey–West automático", "L = 24 h", "L = 72 h", "L = 168 h", f"L = {H - 1} h"]
        t7["_o"] = t7["Ancho de banda"].map({k: i for i, k in enumerate(orden_L)})
        t7 = t7.sort_values("_o").drop(columns="_o")
        for col in t7.columns[1:]:
            t7[col] = t7[col].map(lambda v: f"{v:.2f}")
        tabla_latex(t7, T / "T7_DM_hourly_bandwidth.tex", "DM horario con varianza HAC dentro de ventanas: "
                    "sensibilidad al ancho de banda (estadístico z)", "tab:dm_hac", nota=
                    f"Newey–West automático: L = {L_nw} h. Las autocovarianzas no cruzan ventanas. Con L pequeño el "
                    "estadístico ignora la dependencia de los errores de un mismo origen y sobrestima la significancia.")
        rec = met[(met.conjunto == "prueba_original") & (met.tramo == "global")].copy()
        for v in (1.1680, 1.4255, 1.2935):
            rec[f"dif_vs_{v:.4f}"] = rec["MAE"] - v
        tabs["T8_reconciliation"] = rec
        t8 = pd.DataFrame({"Modelo": rec.modelo_nombre,
                           "MAE calendario original (°C)": [fmt_ic(a, b, cc) for a, b, cc in zip(rec.MAE, rec.MAE_IC_inf, rec.MAE_IC_sup)]})
        tabla_latex(t8, T / "T8_reconciliation.tex", "MAE en la prueba 2025 con el calendario original del "
                    "artículo, frente a las cifras previas (1.1680, 1.4255 y 1.2935 °C)", "tab:reconciliacion", "lc",
                    "LightGBM C1 usa exógenas observadas en la fecha válida: diagnóstico no operativo.")
        descr = {"T1_point_metrics_CI": "MAE, RMSE, MBE, MASE with 95 % window-bootstrap CI, every model, set and band",
                 "T2_TFT_probabilistic_CI": "TFT PICP, MPIW, tails and quantile loss with 95 % CI",
                 "T3_main_comparison": "LightGBM vs TFT (and TFT lr 1e-3): DM-HLN, Wilcoxon, window and block bootstrap",
                 "T4_secondary_comparisons": "Secondary pairwise comparisons with Holm-adjusted p-values",
                 "T5_ablation_effects_CI": "2x2x2 ablation effects with 95 % CI, HLN test, Holm and MDE",
                 "T6_precipitation_CI": "Rainfall policy P0/P1 minus P2 with CI and Holm",
                 "T7_DM_HAC_bandwidth": "Hourly DM statistic vs HAC bandwidth (why hourly tests overstate significance)",
                 "T8_reconciliation": "MAE on the original calendar vs the earlier figures"}
        for k, df in tabs.items():
            ctx.save_table(df, f"tables/{k}.csv", descr[k])
        ctx.save_table(pd.DataFrame([{"tabla": k, "filas": len(v), "archivo_csv": f"{k}.csv", "descripcion": descr[k]}
                                     for k, v in tabs.items()]), "tables/T00_index.csv", "Index of the inference tables")
        for p in sorted(T.glob("*.tex")):
            ctx.register(p, f"LaTeX (booktabs) version of {p.stem}")
        ctx.save_json({"B": c4.B, "bloques": list(c4.bloques), "nivel": c4.nivel, "alfa": c4.alfa,
                       "L_newey_west": L_nw, "escala_mase": escala, "semilla": c4.semilla},
                      "inferencia_meta.json", "Bootstrap replicates, block lengths, Newey-West bandwidth, MASE scale")


if __name__ == "__main__":
    raise SystemExit(run_stage("15_statistical_inference", main, RESULTS_VERSION))

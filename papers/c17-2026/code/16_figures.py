# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 16_figures — every figure of the paper, each with the CSV of the numbers it draws.

Why: a figure a reviewer cannot regenerate, or whose numbers cannot be read
back, is a weak claim. Every figure is written as PNG (300 dpi) and vector PDF
next to `<name>_data.csv` with the exact values plotted, so a reader (or an
LLM) can check a figure against the tables without reading pixels.

  Fig01-Fig04  data, climatology, forecast windows, anti-leakage audit (RQ0)
  Fig05-Fig14  accuracy by lead time, skill, ablation, reconciliation, rainfall,
               example windows, TFT calibration, training curves, interpretability,
               per-window MAE (RQ1-RQ5, descriptive)
  Fig15-Fig21  inference: main comparison, secondary tests, windows, CIs, DM vs
               bandwidth, ablation and rainfall effects (RQ1-RQ5)
  Fig22        calibration hierarchy (RQ4, NEW analysis of stage 12)
  Fig23-Fig25  SHAP: input groups by lead time (trees), LightGBM summary, network attributions and look-back (RQ6)
  Fig26-Fig28  robustness: 336 daily origins, seasons, random seeds (RQ3, RQ4)

Depends on: 10_leakage_audit_models, 12_calibration, 13_explainability, 14_robustness, 15_statistical_inference.
Writes    : steps/16_figures/figures/  FigNN_*.png, .pdf, _data.csv and four PDF booklets
Checks    : FIG-T01 every expected figure exists with its data CSV
Methodology: src/c17_figures.py, src/c17_figures_stats.py (styles and figures verbatim); Fig22 here; Fig23-Fig28 in _figures_xai.py.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import _common as C
import _data as D
import _figures_xai as XF
from _stage import run_stage

RESULTS_VERSION = 1
S = C.STEPS


def _csv(stage: str, name: str) -> pd.DataFrame:
    p = S / stage / name
    if not p.is_file():
        raise FileNotFoundError(f"missing {p}: run {stage} first")
    return pd.read_csv(p)


def fig22_calibration(W, jer: pd.DataFrame) -> None:
    """Fig22: PICP with 95 % CI (global) and mean quantile loss by lead-time band, test 2025."""
    import matplotlib.pyplot as plt
    import c17_figures as gr
    t = jer[jer["conjunto"] == "prueba_corregido"].copy()
    g = t[t["tramo"] == "global"].sort_values("QL_media", ascending=False)
    fig, (a, b) = plt.subplots(1, 2, figsize=(gr.ANCHO2, (30 + 6 * len(g)) * gr.MM), width_ratios=[1, 1.15],
                               gridspec_kw={"wspace": 0.25})
    y = np.arange(len(g))
    nativo = g["tipo"].eq("native quantiles").to_numpy()
    a.axvline(0.8, color=gr.TINTA3, lw=0.8, ls="--")
    a.errorbar(g["PICP"], y, xerr=[g["PICP"] - g["PICP_IC_inf"], g["PICP_IC_sup"] - g["PICP"]], fmt="none",
               ecolor=gr.TINTA2, elinewidth=0.8, capsize=2)
    a.scatter(g["PICP"][~nativo], y[~nativo], s=20, color="#2a78d6", zorder=3, label="Point model + residual quantiles")
    a.scatter(g["PICP"][nativo], y[nativo], s=26, marker="D", color="#b33a3a", zorder=3, label="Native quantiles (TFT)")
    a.set_yticks(y)
    a.set_yticklabels(g["modelo_nombre"], fontsize=6.2)
    a.set_xlabel("P10–P90 coverage (nominal 0.80)")
    a.grid(axis="y", visible=False)
    a.legend(fontsize=6, loc="upper left", frameon=False)
    gr.letra(a, "a")
    bands = [x for x in gr.TRAMOS]
    best_cal = g[g["tipo"] != "native quantiles"].sort_values("QL_media")["modelo"].iloc[0]
    first_other = True
    for _, r in g.iterrows():
        s = t[t["modelo"] == r["modelo"]].set_index("tramo").reindex(bands)
        nat = r["tipo"] == "native quantiles"
        best = r["modelo"] == best_cal
        if nat:
            kw = dict(marker="D", lw=1.2, color="#b33a3a", alpha=1, label=r["modelo_nombre"], zorder=3,
                      ls="--" if r["modelo"] == "TFT_sens_lr" else "-")
        elif best:
            kw = dict(marker="o", lw=1.2, color="#2a78d6", alpha=1, label=r["modelo_nombre"] + " (best, global)",
                      zorder=3)
        else:
            kw = dict(marker="o", lw=0.7, color=gr.TINTA3, alpha=0.5,
                      label="Other point models + residual quantiles" if first_other else None, zorder=2)
            first_other = False
        b.plot(range(len(bands)), s["QL_media"], ms=3, **kw)
    b.set_xticks(range(len(bands)))
    b.set_xticklabels([gr.TRAMOS_ETQ[x] for x in bands], fontsize=6.5)
    b.set_xlabel("Lead-time band (h)")
    b.set_ylabel("Mean quantile loss (°C)")
    b.legend(fontsize=5.6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    gr.letra(b, "b")
    W.guardar(fig, "Fig22_calibration_hierarchy", t,
              "Calibration on a common footing, test 2025 (corrected calendar). (a) Empirical coverage of the "
              "P10–P90 interval with 95 % window-bootstrap intervals; point models receive residual quantiles fitted "
              "on the 2024 validation windows (stage 12, new analysis); the TFT keeps its native quantiles. (b) Mean "
              "quantile loss of P10, P50 and P90 by lead-time band (lower is better).")


def Booklet(folder, filename):
    import c17_figures as gr

    class _B(gr.Escritor):
        def cuadernillo(self):
            from matplotlib.backends.backend_pdf import PdfPages
            import matplotlib.pyplot as plt
            p = self.carpeta / filename
            with PdfPages(p) as pdf:
                for nombre, leyenda, fig in self.figs:
                    txt = gr.pie_de_figura(fig, nombre.replace("_", " ") + ". " + leyenda)
                    pdf.savefig(fig, bbox_inches="tight")
                    txt.remove()
                    plt.close(fig)
            self.archivos.append(p)
            return p
    return _B(folder)


def main(ctx) -> None:
    import c17_figures as gr
    import c17_figures_stats as g4
    import c17_statistics as st

    c, serie, art, man = D.bundle()
    figs = ctx.out / "figures"
    shutil.rmtree(figs, ignore_errors=True)

    with ctx.step("load tables"):
        comb = D.read_long(S / "11_evaluation" / "predicciones_combinadas.parquet")
        met = _csv("11_evaluation", "metricas_puntuales_todas.csv")
        efe = _csv("06_ablation_anomaly_tdep", "ablacion_efectos_factoriales.csv")
        pre = _csv("07_exogenous_availability", "precipitacion_P0_P1_P2.csv")
        vrr = _csv("07_exogenous_availability", "precipitacion_ventanas_con_RR_faltante.csv")
        prob = _csv("09_tft", "metricas_probabilisticas_TFT.csv")
        hist = pd.concat([_csv("08_lstm", "historial_entrenamiento.csv"), _csv("09_tft", "historial_entrenamiento.csv")],
                         ignore_index=True)
        metas = pd.concat([_csv("08_lstm", "redes_entrenadas.csv"), _csv("09_tft", "redes_entrenadas.csv")],
                          ignore_index=True)
        vsn = _csv("09_tft", "tft_pesos_seleccion_variables.csv")
        atn = _csv("09_tft", "tft_atencion_por_rezago.csv")
        imp = _csv("05_trees_benchmark", "importancia_LightGBM_principal.csv")
        mv = _csv("11_evaluation", "mae_por_ventana_todas.csv")
        audit = pd.concat([_csv("04_operational_audit", "test_antifuga_referencias.csv"),
                           _csv("10_leakage_audit_models", "test_antifuga_modelos.csv")], ignore_index=True)
        T = S / "15_statistical_inference" / "tables"
        comp_p = pd.read_csv(T / "T3_main_comparison.csv")
        sec = pd.read_csv(T / "T4_secondary_comparisons.csv")
        met_ci = pd.read_csv(T / "T1_point_metrics_CI.csv")
        prob_ci = pd.read_csv(T / "T2_TFT_probabilistic_CI.csv")
        curva = pd.read_csv(T / "T7_DM_HAC_bandwidth.csv")
        abl = pd.read_csv(T / "T5_ablation_effects_CI.csv")
        prec = pd.read_csv(T / "T6_precipitation_CI.csv")
        meta = C.read_json(S / "15_statistical_inference" / "inferencia_meta.json")
        jer = _csv("12_calibration", "jerarquia_calibracion.csv")
        paneles, _ = st.construir_paneles(comb, c.horizonte)
        c4 = st.ConfigF4(B=int(meta["B"]))

    with ctx.step("Fig01-Fig14 (data, audit, accuracy, interpretability)"):
        gr.estilo_base()
        W = gr.Escritor(figs)
        gr.fig01_serie(W, serie, c)
        gr.fig02_climatologia(W, art)
        gr.fig03_ventanas(W, man)
        with tempfile.TemporaryDirectory() as tmp:     # fig04 reads the audit from a legacy folder layout
            (Path(tmp) / "01_integrity").mkdir()
            audit.to_csv(Path(tmp) / "01_integrity" / "test_antifuga_detalle.csv", index=False)
            gr.fig04_antifuga(W, Path(tmp), Path(tmp))
        gr.fig05_mae_horizonte(W, comb)
        gr.fig06_habilidad(W, met)
        gr.fig07_ablacion(W, met, efe)
        gr.fig08_reconciliacion(W, met)
        gr.fig09_precipitacion(W, pre, vrr)
        gr.fig10_ejemplos(W, comb)
        gr.fig11_probabilistico(W, prob)
        gr.fig12_curvas(W, hist, metas)
        tft_ref = "TFT"
        if "TFT_sens_lr" in set(metas["modelo"]):
            mm = metas.set_index("modelo")["mejor_perdida_val"]
            tft_ref = "TFT_sens_lr" if mm["TFT_sens_lr"] < mm["TFT"] else "TFT"
        gr.fig13_interpretabilidad(W, imp, vsn, atn, tft_ref)
        gr.fig14_ventanas(W, mv)
        W.cuadernillo()

    with ctx.step("Fig15-Fig21 (statistical inference)"):
        g4.generar(ctx.out, comp_p, sec, met_ci, prob_ci, curva, int(meta["L_newey_west"]), abl, prec, paneles, c4)

    with ctx.step("Fig22 (calibration hierarchy, new)"):
        gr.estilo_base()
        Wc = Booklet(figs, "figures_C17_calibration_EN.pdf")
        fig22_calibration(Wc, jer)
        Wc.cuadernillo()

    with ctx.step("Fig23-Fig28 (SHAP explanations and robustness)"):
        X = S / "13_explainability"
        R = S / "14_robustness"
        gr.estilo_base()
        Wx = Booklet(figs, "figures_C17_explain_robust_EN.pdf")
        XF.fig23_shap_trees(Wx, gr, pd.read_csv(X / "shap_grupos_arboles.csv"))
        XF.fig24_shap_beeswarm(Wx, gr, pd.read_parquet(X / "shap_valores_LightGBM.parquet"))
        XF.fig25_network_attribution(Wx, gr, pd.read_csv(X / "atribucion_redes_grupos.csv"),
                                     pd.read_csv(X / "atribucion_redes_rezagos.csv"),
                                     pd.read_csv(X / "shap_rezagos_arboles.csv"))
        XF.fig26_dense(Wx, gr, pd.read_csv(R / "habilidad_origenes_diarios.csv"),
                       pd.read_csv(R / "diferencias_origenes_diarios.csv"), pd.read_csv(R / "cobertura_origenes_diarios.csv"))
        XF.fig27_seasons(Wx, gr, pd.read_csv(R / "habilidad_por_estacion.csv"))
        g0 = comp_p[(comp_p["conjunto"] == "prueba_corregido") & (comp_p["B"] == "TFT") & (comp_p["tramo"] == "global")]
        XF.fig28_seeds(Wx, gr, pd.read_csv(R / "semillas_metricas.csv"), float(g0["dMAE"].iloc[0]) if len(g0) else np.nan)
        Wx.cuadernillo()

    with ctx.step("check and register"):
        esperadas = [f"Fig{i:02d}" for i in range(1, 29)]
        png = sorted(figs.glob("Fig*.png"))
        presentes = {p.name[:5] for p in png}
        faltan = [f for f in esperadas if f not in presentes]
        sin_csv = [p.name for p in png if not p.with_name(p.stem + "_data.csv").is_file()]
        booklets = ["figures_C17_steps1_3.pdf", "figures_C17_phase4_EN.pdf", "figures_C17_calibration_EN.pdf",
                    "figures_C17_explain_robust_EN.pdf"]
        sin_libro = [b for b in booklets if not (figs / b).is_file()]
        ctx.check("FIG-T01", "Every figure Fig01-Fig28 written as PNG + PDF with its data CSV, and the four booklets",
                  not faltan and not sin_csv and not sin_libro,
                  f"{len(png)} PNG · missing {faltan or 'none'} · without CSV {sin_csv or 'none'} · "
                  f"missing booklets {sin_libro or 'none'}")
        for p in sorted(figs.iterdir()):
            kind = {"png": "figure (PNG 300 dpi)", "pdf": "figure (vector PDF) or booklet",
                    "csv": "numbers drawn in the figure"}.get(p.suffix[1:], "file")
            ctx.register(p, f"{p.stem}: {kind}")
        ctx.result("figures", len(png), "figures", "figures written (PNG + PDF + data CSV each)",
                   "steps/16_figures/figures/")


if __name__ == "__main__":
    raise SystemExit(run_stage("16_figures", main, RESULTS_VERSION))

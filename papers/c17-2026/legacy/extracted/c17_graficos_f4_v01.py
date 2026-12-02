# -*- coding: utf-8 -*-
"""
==============================================================================
C17-2026 · Route C · Statistical figures of Phase 4 (Fig15-Fig21, English labels)
==============================================================================
Called at the end of Phase 4 (c17_fase4_v01.py). Writes PNG (300 dpi), vector
PDF and the plotted data (CSV) for each figure, plus the booklet
figures_C17_phase4_EN.pdf with English captions. Shares style, palette and
captions with c17_graficos_v01.py.
==============================================================================
"""
from __future__ import annotations

import textwrap
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import c17_graficos_v01 as g  # noqa: E402

TRAMOS = ["global", "001-024", "025-072", "073-168", "169-336", "337-720"]
TR_ETQ = {"global": "Global", "001-024": "1–24 h", "025-072": "25–72 h", "073-168": "73–168 h",
          "169-336": "169–336 h", "337-720": "337–720 h"}


class EscritorF4(g.Escritor):
    def cuadernillo(self) -> Path:
        p = self.carpeta / "figures_C17_phase4_EN.pdf"
        with PdfPages(p) as pdf:
            for nombre, leyenda, fig in self.figs:
                txt = fig.text(0.0, -0.02, "\n".join([nombre.replace("_", " ")] + textwrap.wrap(leyenda, 150)),
                               ha="left", va="top", fontsize=6.5, color=g.TINTA2, transform=fig.transFigure)
                pdf.savefig(fig, bbox_inches="tight")
                txt.remove()
                plt.close(fig)
        self.archivos.append(p)
        print(f"[FIG] cuadernillo {p.name} ({p.stat().st_size / 1024:.0f} KB)")
        return p


def _cero(ax, vertical=True):
    (ax.axvline if vertical else ax.axhline)(0, color=g.TINTA2, lw=0.8, zorder=1)


def fig15_principal(W, comp_p: pd.DataFrame, c4):
    r = comp_p[(comp_p.conjunto == "prueba_corregido") & (comp_p.tramo == "global") & (comp_p.B == "TFT")].iloc[0]
    filas = [("Student t on 12 windows\n(DM-HLN)", r.media_ventanas, r.IC_t_inf, r.IC_t_sup),
             ("Window bootstrap\n(cluster, 12 origins)", r.dMAE, r.IC_cluster_inf, r.IC_cluster_sup)]
    filas += [(f"Within-window MBB\nL = {L} h", r.dMAE, r[f"IC_MBB{L}_inf"], r[f"IC_MBB{L}_sup"]) for L in c4.bloques]
    fig, (a, b) = plt.subplots(1, 2, figsize=(g.ANCHO2, 84 * g.MM), width_ratios=[1, 1.1])
    for i, (et, v, lo, hi) in enumerate(filas):
        y = len(filas) - 1 - i
        a.plot([lo, hi], [y, y], color=g.TINTA, lw=1.4, solid_capstyle="butt")
        a.scatter([v], [y], s=34, color=g.TINTA, zorder=3)
        a.text(1.02, y, f"[{lo:+.3f}, {hi:+.3f}]", transform=a.get_yaxis_transform(), ha="left", va="center",
               fontsize=6.2, color=g.TINTA2)
    _cero(a)
    a.set_yticks(range(len(filas)))
    a.set_yticklabels([f[0] for f in filas][::-1], fontsize=6.6)
    a.set_xlabel("ΔMAE = MAE(LightGBM) − MAE(TFT) (°C)\n← LightGBM better  |  TFT better →")
    a.grid(axis="y", visible=False)
    a.set_title("95% CI of ΔMAE by method")
    a.text(-0.55, -0.40, f"DM-HLN: t₁₁ = {r.DM_HLN:.2f}, p = {r.p_DM_HLN:.3f} · exact Wilcoxon: p = {r.p_Wilcoxon:.3f}\n"
           f"{r.n_ventanas_A_mejor}/12 windows favour LightGBM", transform=a.transAxes, fontsize=6.3, color=g.TINTA2)
    g.letra(a, "a")
    s = comp_p[(comp_p.conjunto == "prueba_corregido")]
    datos = []
    for j, (bm, mk, fc) in enumerate((("TFT", "s", "#eb6834"), ("TFT_sens_lr", "s", "white"))):
        d = s[s.B == bm].set_index("tramo").reindex(TRAMOS)
        if d["dMAE"].isna().all():
            continue
        y = np.arange(len(TRAMOS))[::-1] + (0.16 if j == 0 else -0.16)
        b.hlines(y, d.IC_cluster_inf, d.IC_cluster_sup, color="#eb6834", lw=1.3, linestyles="-" if j == 0 else "--")
        b.scatter(d.dMAE, y, marker=mk, s=26, facecolor=fc, edgecolor="#eb6834", lw=1.0, zorder=3,
                  label="LightGBM − TFT" if j == 0 else "LightGBM − TFT (lr 1e-3)")
        datos.append(d.reset_index().assign(comparacion=bm))
    _cero(b)
    b.set_yticks(range(len(TRAMOS)))
    b.set_yticklabels([TR_ETQ[t] for t in TRAMOS][::-1])
    b.set_xlabel("ΔMAE (°C) · 95% window-bootstrap CI\n← LightGBM better  |  TFT better →")
    b.grid(axis="y", visible=False)
    b.set_title("By lead-time band")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2)
    g.letra(b, "b")
    fig.tight_layout()
    W.guardar(fig, "Fig15_LightGBM_vs_TFT", pd.concat(datos, ignore_index=True),
              "Comparación principal (Obs. 3 y 4), prueba 2025 con calendario corregido. (a) ΔMAE global con su IC95 % "
              "según cinco especificaciones: t sobre las 12 medias por ventana (equivalente al DM con corrección HLN), "
              "bootstrap por ventanas y block bootstrap pareado dentro de ventanas con bloques de 24, 72 y 168 h. "
              "(b) ΔMAE por tramo (IC por ventanas) para el TFT del manuscrito y la sensibilidad con lr 1e-3. "
              "Un intervalo que contiene el 0 indica falta de evidencia de diferencia, no equivalencia. El MBB condiciona en "
              "los 12 orígenes observados y por eso es más estrecho; con sólo 12 orígenes el IC percentil por ventanas "
              "también tiende a ser algo estrecho, por lo que la decisión principal se basa en DM-HLN (t con 11 g. l.).")


def fig16_secundarias(W, sec: pd.DataFrame):
    s = sec[(sec.conjunto == "prueba_corregido") & (sec.tramo == "global")].copy().reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(g.ANCHO2, (22 + 7 * len(s)) * g.MM))
    for i, r in s.iterrows():
        y = len(s) - 1 - i
        comp = r.B if r.B != "REF|Climatologia" else r.A
        col = g.ESTILO.get(comp, ("", g.TINTA2, "o", "-"))[1]
        mk = g.ESTILO.get(comp, ("", g.TINTA2, "o", "-"))[2] or "o"
        ax.plot([r.IC_cluster_inf, r.IC_cluster_sup], [y, y], color=col, lw=1.4)
        ax.scatter([r.dMAE], [y], marker=mk, s=28, color=col, edgecolor="white", lw=0.6, zorder=3)
        sig = "✓ " if r.p_Holm < 0.05 else ""
        ax.text(1.01, y, f"{sig}p = {r.p_DM_HLN:.3f}; p Holm = {('<0.001' if r.p_Holm < 0.001 else f'{r.p_Holm:.3f}')}",
                transform=ax.get_yaxis_transform(), va="center", fontsize=6.3, color=g.TINTA if r.p_Holm < 0.05 else g.TINTA3)
    _cero(ax)
    ax.axhline(len(s) - 0.5 - sum(s.B != "REF|Climatologia"), color=g.EJE, lw=0.6)
    ax.set_yticks(range(len(s)))
    en = {"Climatología": "Climatology", "Persistencia diaria": "Daily persistence"}
    ax.set_yticklabels((s.A_nombre.replace(en) + " − " + s.B_nombre.replace(en)).tolist()[::-1], fontsize=6.6)
    ax.set_xlabel("ΔMAE = MAE(A) − MAE(B) (°C) · 95% window-bootstrap CI")
    ax.grid(axis="y", visible=False)
    ax.set_title("Secondary comparisons (12 DM-HLN tests, Holm adjustment)")
    fig.tight_layout()
    W.guardar(fig, "Fig16_secondary_comparisons", s,
              "Comparaciones secundarias en la prueba corregida: LightGBM frente a los demás modelos (arriba) y cada "
              "modelo frente a la climatología (abajo). Punto: ΔMAE; segmento: IC95 % por bootstrap de ventanas. "
              "A la derecha, p ajustado por Holm sobre la familia de 12 pruebas (✓ = p < 0.05). Con 12 orígenes el IC "
              "percentil por ventanas puede excluir el 0 aunque la prueba t (DM-HLN) no sea significativa; la "
              "decisión se basa en la prueba.")


def fig17_ventanas(W, paneles, a="LightGBM|W1|D1|anom|P2|C0", bs=("TFT", "TFT_sens_lr")):
    p = paneles["prueba_corregido"]
    bs = [b for b in bs if b in p.yhat]
    fig, axs = plt.subplots(1, len(bs), figsize=(g.ANCHO2, 66 * g.MM), sharey=True)
    axs = np.atleast_1d(axs)
    datos = []
    for ax, b in zip(axs, bs):
        dk = np.nanmean(np.abs(p.error(a)) - np.abs(p.error(b)), axis=1)
        cols = ["#2a78d6" if v < 0 else "#eb6834" for v in dk]
        x = np.arange(len(dk))
        ax.bar(x, dk, color=cols, width=0.7)
        ax.axhline(np.mean(dk), color=g.TINTA, lw=0.9)
        ax.text(len(dk) - 0.55, np.mean(dk), f"mean {np.mean(dk):+.3f}", va="top", ha="right", fontsize=6.3,
                bbox=dict(fc="white", ec="none", pad=0.8), zorder=5)
        _cero(ax, vertical=False)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{o.day:02d}-{g.MESES_ES[o.month - 1]}" for o in p.origenes], rotation=60, ha="right",
                           fontsize=6.2)
        ax.set_title(f"LightGBM − {g.etq(b)}", fontsize=7.5)
        ax.grid(axis="x", visible=False)
        datos.append(pd.DataFrame({"comparacion": b, "ventana_k": x, "origen_t0": p.origenes, "d_media": dk}))
    axs[0].set_ylabel("Window mean of |e_A| − |e_B| (°C)")
    for i, ax in enumerate(axs):
        g.letra(ax, "ab"[i])
    fig.legend(handles=[matplotlib.patches.Patch(color="#2a78d6", label="window favours LightGBM"),
                        matplotlib.patches.Patch(color="#eb6834", label="window favours TFT")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    W.guardar(fig, "Fig17_window_differences", pd.concat(datos, ignore_index=True),
              "Diferencia media de pérdida por ventana de 720 h (unidad de inferencia de DM-HLN y Wilcoxon). Color: "
              "modelo con menor error en la ventana; línea negra: media de las 12 ventanas.")


def fig18_mae_ic(W, met: pd.DataFrame):
    mods = ["REF|Climatologia", "LightGBM|W1|D1|anom|P2|C0", "LSTM", "TFT", "TFT_sens_lr"]
    s = met[(met.conjunto == "prueba_corregido") & met.modelo.isin(mods)]
    fig, ax = plt.subplots(figsize=(g.ANCHO2, 72 * g.MM))
    x = np.arange(len(TRAMOS))
    for j, m in enumerate(mods):
        d = s[s.modelo == m].set_index("tramo").reindex(TRAMOS)
        nombre, col, mk, ls = g.ESTILO[m]
        off = (j - (len(mods) - 1) / 2) * 0.14
        ax.vlines(x + off, d.MAE_IC_inf, d.MAE_IC_sup, color=col, lw=1.3, linestyles=ls if ls != ":" else "-")
        ax.scatter(x + off, d.MAE, marker=mk or "_", s=26 if mk else 60, facecolor="white" if ls == "--" and mk else col,
                   edgecolor=col, lw=1.0, zorder=3, label=nombre)
    ax.set_xticks(x)
    ax.set_xticklabels([TR_ETQ[t] for t in TRAMOS])
    ax.set_xlabel("Lead-time band")
    ax.set_ylabel("MAE (°C) · 95% window-bootstrap CI")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=5)
    ax.set_title("MAE by lead-time band with between-origin uncertainty (corrected test)")
    W.guardar(fig, "Fig18_MAE_bands_CI", s,
              "MAE por tramo de horizonte con IC95 % por bootstrap de los 12 orígenes (B = 5000). La amplitud de los "
              "intervalos, comparable a las diferencias entre modelos, refleja la variabilidad entre orígenes.")


def fig19_prob_ic(W, prob: pd.DataFrame):
    s = prob[prob.conjunto == "prueba_corregido"]
    mods = [m for m in ("TFT", "TFT_sens_lr") if m in set(s.modelo)]
    fig, axs = plt.subplots(1, 2, figsize=(g.ANCHO2, 64 * g.MM))
    x = np.arange(len(TRAMOS))
    for j, m in enumerate(mods):
        d = s[s.modelo == m].set_index("tramo").reindex(TRAMOS)
        nombre, col, mk, ls = g.ESTILO[m]
        off = (j - 0.5) * 0.2
        for ax, k in zip(axs, ("PICP", "QL_media")):
            ax.vlines(x + off, d[f"{k}_IC_inf"], d[f"{k}_IC_sup"], color=col, lw=1.3, linestyles=ls)
            ax.scatter(x + off, d[k], marker=mk, s=26, facecolor="white" if ls == "--" else col, edgecolor=col,
                       lw=1.0, zorder=3, label=nombre)
    axs[0].axhline(0.80, color=g.TINTA, lw=0.8)
    axs[0].text(len(TRAMOS) - 0.5, 0.81, "nominal 0.80", ha="right", va="bottom", fontsize=6.3, color=g.TINTA2)
    axs[0].set_ylim(0, 1)
    axs[0].set_ylabel("PICP (P10–P90) · 95% CI")
    axs[1].set_ylabel("Mean quantile loss (°C) · 95% CI")
    axs[0].set_title("P10–P90 interval coverage")
    axs[1].set_title("Quantile loss (P10, P50, P90)")
    for i, ax in enumerate(axs):
        ax.set_xticks(x)
        ax.set_xticklabels([TR_ETQ[t] for t in TRAMOS], rotation=30, ha="right")
        ax.grid(axis="x", visible=False)
        g.letra(ax, "ab"[i])
    axs[1].legend(loc="upper right")
    fig.tight_layout()
    W.guardar(fig, "Fig19_TFT_probabilistic_CI", s,
              "Métricas probabilísticas del TFT por tramo (Obs. 8) con IC95 % por bootstrap de ventanas: (a) cobertura "
              "del intervalo P10–P90 frente al nominal 0.80; (b) pérdida cuantílica media.")


def fig20_dm_hac(W, curva: pd.DataFrame, comp_p: pd.DataFrame, L_nw: int):
    fig, ax = plt.subplots(figsize=(g.ANCHO2, 66 * g.MM))
    ax.axhspan(-1.96, 1.96, color="#f3f2ee", lw=0, zorder=0)
    ax.text(1.1, 1.85, "|z| < 1.96 (not significant at 5%)", fontsize=6.3, color=g.TINTA2, va="top")
    for b in curva.B.unique():
        d = curva[(curva.B == b) & (curva.L >= 1)]
        nombre, col, mk, ls = g.ESTILO[b]
        ax.plot(d.L, d.z_DM_HAC, color=col, ls=ls, lw=1.3, label=f"LightGBM − {nombre}")
        t = comp_p[(comp_p.conjunto == "prueba_corregido") & (comp_p.tramo == "global") & (comp_p.B == b)].iloc[0]
        ax.scatter([719], [t.DM_HLN], marker="*", s=70, color=col, edgecolor="white", zorder=4, clip_on=False)
    for L, et in ((L_nw, f"NW auto ({L_nw} h)"), (24, "24 h"), (72, "72 h"), (168, "168 h")):
        ax.axvline(L, color=g.EJE, lw=0.6, zorder=1)
        ax.text(L, ax.get_ylim()[1] if False else 1.0, et, transform=ax.get_xaxis_transform(), rotation=90, va="top",
                ha="right", fontsize=6, color=g.TINTA3)
    ax.axhline(0, color=g.TINTA2, lw=0.6)
    ax.set_xscale("log")
    ax.set_xlim(1, 800)
    ax.set_xlabel("HAC bandwidth L (h, log scale) · autocovariances within windows only")
    ax.set_ylabel("Hourly DM statistic (z)")
    ax.grid(axis="x", visible=False)
    ax.legend(handles=ax.get_legend_handles_labels()[0] +
              [Line2D([], [], marker="*", ls="", color=g.TINTA2, markersize=8, label="window-level t (DM-HLN)")],
              loc="lower left")
    ax.set_title("Sensitivity of the hourly DM test to serial dependence")
    W.guardar(fig, "Fig20_DM_bandwidth", curva,
              "Estadístico DM calculado sobre las 8640 pérdidas horarias con varianza HAC (Bartlett) en función del "
              "ancho de banda. Con anchos pequeños (p. ej., el automático de Newey–West) se ignora la dependencia de "
              "los errores de un mismo origen y el estadístico se infla; al crecer L se acerca al valor del DM-HLN "
              "por ventanas (estrella), la especificación principal, sin alcanzarlo, porque el núcleo de Bartlett "
              "pondera a la baja las autocovarianzas largas.")


def fig21_ablacion_precip(W, abl: pd.DataFrame, prec: pd.DataFrame):
    fig, (a, b) = plt.subplots(1, 2, figsize=(g.ANCHO2, 70 * g.MM))
    datos = []
    if not abl.empty:
        s = abl[(abl.conjunto == "prueba_corregido") & (abl.tramo == "global")].reset_index(drop=True)
        et = {"A_viento": "A wind", "B_Tdep": "B T_dep", "C_anomalia": "C anomaly", "AB": "A×B", "AC": "A×C",
              "BC": "B×C", "ABC": "A×B×C"}
        for i, r in s.iterrows():
            y = len(s) - 1 - i
            a.plot([r.IC_inf, r.IC_sup], [y, y], color=g.TINTA, lw=1.3)
            a.scatter([r.estimacion], [y], s=24, color=g.TINTA, zorder=3)
            a.text(1.01, y, f"p Holm {('<0.001' if r.p_Holm < 0.001 else f'{r.p_Holm:.2f}')}",
                   transform=a.get_yaxis_transform(), va="center", fontsize=6, color=g.TINTA2)
        _cero(a)
        a.set_yticks(range(len(s)))
        a.set_yticklabels([et[e] for e in s.efecto][::-1])
        a.set_xlabel("Effect on MAE (°C) · 95% window-bootstrap CI")
        a.grid(axis="y", visible=False)
        datos.append(s.assign(panel="a_ablacion"))
    a.set_title("2×2×2 ablation (LightGBM), overall MAE")
    g.letra(a, "a")
    if not prec.empty:
        s = prec[prec.conjunto == "prueba_corregido"]
        for j, (pol, fc) in enumerate((("P0", "white"), ("P1", g.TINTA))):
            d = s[s.politica == pol].set_index("tramo").reindex(TRAMOS)
            y = np.arange(len(TRAMOS))[::-1] + (0.14 if j == 0 else -0.14)
            b.hlines(y, d.IC_cluster_inf, d.IC_cluster_sup, color=g.TINTA, lw=1.2, linestyles="--" if j == 0 else "-")
            b.scatter(d.dMAE, y, s=24, facecolor=fc, edgecolor=g.TINTA, lw=1.0, zorder=3, label=f"{pol} − P2")
            datos.append(d.reset_index().assign(panel=f"b_{pol}"))
        _cero(b)
        b.set_yticks(range(len(TRAMOS)))
        b.set_yticklabels([TR_ETQ[t] for t in TRAMOS][::-1])
        b.set_xlabel("ΔMAE vs. P2 (°C) · 95% window-bootstrap CI")
        b.grid(axis="y", visible=False)
        b.legend(loc="lower right")
    b.set_title("Precipitation policy")
    g.letra(b, "b")
    fig.tight_layout()
    W.guardar(fig, "Fig21_ablation_precipitation_CI", pd.concat(datos, ignore_index=True) if datos else pd.DataFrame(),
              "(a) Efectos de Yates de la ablación factorial (Obs. 7) con IC95 % por bootstrap de ventanas y p ajustado "
              "por Holm (7 efectos). (b) Diferencia de MAE de P0 (sin RR) y P1 (cero + máscara) frente a P2 "
              "(climatología + máscara), por tramo (Obs. 6).")


def generar(out: Path, comp_p, sec, met, prob, curva, L_nw, abl, prec, paneles, c4) -> List[Path]:
    g.estilo_base()
    W = EscritorF4(out / "figuras")
    fig15_principal(W, comp_p, c4)
    fig16_secundarias(W, sec)
    fig17_ventanas(W, paneles)
    fig18_mae_ic(W, met)
    fig19_prob_ic(W, prob)
    fig20_dm_hac(W, curva, comp_p, L_nw)
    fig21_ablacion_precip(W, abl, prec)
    W.cuadernillo()
    return W.archivos

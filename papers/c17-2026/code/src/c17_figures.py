# -*- coding: utf-8 -*-
"""
Step 03 figure module of the c17-2026 pipeline (was `c17_graficos_v01.py`).
Generates the 14 publication figures of steps 01-03 into `<03_deep_models>/figures/`.
Every label, title, legend and file name is English; Spanish identifiers are
kept verbatim and only string literals were translated.

==============================================================================
C17-2026 · Ruta C · Publication figures (steps 01-03)
==============================================================================
Writes 14 figures into <dir_f3>/figures/:
  FigNN_name.png  (300 dpi)  ·  FigNN_name.pdf (vector, embedded TrueType fonts)
  ·  FigNN_name_data.csv (the exact plotted data)
and a booklet figures_C17_steps1_3.pdf with every figure and its caption.

Visual conventions (fixed across all figures)
---------------------------------------------
* Each model keeps its colour and marker in every figure (categorical palette
  validated for colour blindness: adjacent separation ΔE ≥ 9.1 under
  protanopia; light shades carry marker + legend + CSV as a fallback).
* References (climatology, persistence) in neutral ink; C1 (non-operational)
  in violet with hatching, always labelled as diagnostic.
* Magnitude heatmaps: sequential blue ramp; signed heatmaps (skill, effects):
  diverging blue ↔ red ramp with a grey midpoint.
* Grid and axes in thin continuous lines; a single y axis per panel.
Widths: 190 mm (Elsevier double column) or 90 mm (single column).
==============================================================================
"""
from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle  # noqa: E402



MM = 1 / 25.4
ANCHO2, ANCHO1 = 190 * MM, 90 * MM

TINTA, TINTA2, TINTA3 = "#0b0b0b", "#52514e", "#898781"
REJILLA, EJE = "#e1e0d9", "#c3c2b7"
BIEN, CRITICO = "#0ca30c", "#d03b3b"
AZUL_RAMPA = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIVERGENTE = ["#184f95", "#3987e5", "#9ec5f4", "#f0efec", "#f2b8b5", "#e66767", "#b33a3a"]

# entity → (label, colour, marker, line style)
ESTILO: Dict[str, Tuple[str, str, str, str]] = {
    "LightGBM|W1|D1|anom|P2|C0": ("LightGBM", "#2a78d6", "o", "-"),
    "TFT": ("TFT", "#eb6834", "s", "-"),
    "LSTM": ("LSTM", "#1baf7a", "^", "-"),
    "XGBoost|W1|D1|anom|P2|C0": ("XGBoost", "#eda100", "D", "-"),
    "CatBoost|W1|D1|anom|P2|C0": ("CatBoost", "#e87ba4", "v", "-"),
    "RandomForest|W1|D1|anom|P2|C0": ("Random Forest", "#008300", "P", "-"),
    "TFT_sens_lr": ("TFT (lr 1e-3, sensitivity)", "#eb6834", "s", "--"),
    "REF|Climatologia": ("Month–hour climatology", TINTA2, "", "--"),
    "REF|Persistencia_diaria": ("Daily persistence", TINTA3, "", ":"),
    "LightGBM|W1|D1|anom|P2|C1": ("LightGBM C1 (oracle, non-operational)", "#6250d6", "X", "-"),
}
CONJUNTOS = {"validacion_corregido": "Validation 2024", "prueba_corregido": "Test 2025 (corrected)",
             "prueba_original": "Test 2025 (original calendar)"}
TRAMOS = ["001-024", "025-072", "073-168", "169-336", "337-720"]
TRAMOS_ETQ = {"global": "Global", "001-024": "1–24", "025-072": "25–72", "073-168": "73–168",
              "169-336": "169–336", "337-720": "337–720"}


MESES_ES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def fmt_fecha_es(ax, cada_dias: int) -> None:
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=cada_dias))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda x, _: (lambda d: f"{d.day:02d}-{MESES_ES[d.month - 1]}")(mdates.num2date(x))))


def estilo_base() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8.5, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "legend.frameon": False, "axes.edgecolor": EJE, "axes.linewidth": 0.7,
        "axes.grid": True, "grid.color": REJILLA, "grid.linewidth": 0.5, "grid.linestyle": "-",
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": TINTA2, "xtick.color": TINTA2, "ytick.color": TINTA2, "text.color": TINTA,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "lines.linewidth": 1.3, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 300,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def etq(m: str) -> str:
    return ESTILO.get(m, (m, TINTA2, "", "-"))[0]


def pad_titulo(ax) -> float:
    """The title pad (points) currently set on `ax`.

    Matplotlib keeps it only in the title offset transform (Text objects have no
    `_pad`), so reading `ax.title._pad` silently returned the 6-pt default and
    every call of `letra` reset a larger pad: the cause of titles overlapping the
    labels placed above some axes (Fig01, Fig07)."""
    try:
        return float(ax.titleOffsetTrans._t[1]) * 72.0
    except (AttributeError, IndexError, TypeError):
        return 6.0


def letra(ax, s: str, pad: Optional[float] = None) -> None:
    p = pad if pad is not None else pad_titulo(ax)
    ax.set_title(f"({s})  " + ax.get_title(loc="left"), loc="left", pad=p)


def pie_de_figura(fig, texto: str, ancho: int = 150):
    """Caption placed BELOW everything drawn in `fig` (legends under the axes included).

    The booklets used a fixed y = -0.02, so a legend placed under an axis (Fig07,
    Fig22, ...) was printed on top of the caption."""
    fig.canvas.draw()
    w, h = fig.get_size_inches()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())          # inches
    return fig.text(bb.x0 / w, bb.y0 / h - 0.04 * (62 * MM) / h, "\n".join(textwrap.wrap(texto, ancho)),
                    ha="left", va="top", fontsize=6.5, color=TINTA2, transform=fig.transFigure)


def cmap_secuencial():
    return LinearSegmentedColormap.from_list("blue", AZUL_RAMPA)


def cmap_divergente():
    return LinearSegmentedColormap.from_list("div", DIVERGENTE)


def texto_sobre(color_rgba) -> str:
    r, g, b = color_rgba[:3]
    return "white" if (0.2126 * r + 0.7152 * g + 0.0722 * b) < 0.5 else TINTA


class Escritor:
    def __init__(self, carpeta: Path):
        self.carpeta = carpeta
        carpeta.mkdir(parents=True, exist_ok=True)
        self.archivos: List[Path] = []
        self.figs: List[Tuple[str, str, plt.Figure]] = []

    def guardar(self, fig, nombre: str, datos: pd.DataFrame, leyenda: str) -> None:
        for ext in ("png", "pdf"):
            p = self.carpeta / f"{nombre}.{ext}"
            fig.savefig(p, metadata={"Creator": "C17-2026 pipeline"} if ext == "pdf" else None)
            self.archivos.append(p)
        p = self.carpeta / f"{nombre}_data.csv"
        datos.to_csv(p, index=False)
        self.archivos.append(p)
        self.figs.append((nombre, leyenda, fig))
        print(f"[FIG] {nombre} ({(self.carpeta / (nombre + '.png')).stat().st_size / 1024:.0f} KB png)")

    def cuadernillo(self) -> Path:
        p = self.carpeta / "figures_C17_steps1_3.pdf"
        with PdfPages(p) as pdf:
            for nombre, leyenda, fig in self.figs:
                txt = pie_de_figura(fig, nombre.replace("_", " ") + ". " + leyenda)
                pdf.savefig(fig, bbox_inches="tight")
                txt.remove()
                plt.close(fig)
        self.archivos.append(p)
        print(f"[FIG] booklet {p.name} ({p.stat().st_size / 1024:.0f} KB)")
        return p


# ==============================================================================
# LOADING
# ==============================================================================
def _leer(p: Path) -> Optional[pd.DataFrame]:
    return pd.read_csv(p) if p.is_file() else None


def _leer_largo(base: Path) -> Optional[pd.DataFrame]:
    for ext in (".parquet", ".csv.gz"):
        p = base.with_name(base.name + ext)
        if p.is_file():
            # round_trip: the default fast reader can be off by 1 ulp on text→float
            d = pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p, float_precision="round_trip")
            d["origen_t0"] = pd.to_datetime(d["origen_t0"])
            d["fecha_valida"] = pd.to_datetime(d["fecha_valida"])
            return d
    return None


# ==============================================================================
# FIGURES
# ==============================================================================
def fig01_serie(W: Escritor, serie, cfg):
    d = serie["TT"].resample("D").agg(["mean", "min", "max"])
    falt = serie["TT"].isna().resample("MS").sum()
    fig, (a, b) = plt.subplots(2, 1, figsize=(ANCHO2, 88 * MM), height_ratios=[3.2, 1], sharex=True, gridspec_kw={"hspace": 0.36})
    tramos = [(cfg.inicio_entrenamiento, cfg.fin_entrenamiento, "Training\n2018–2023"),
              (cfg.inicio_validacion, "2024-12-31 23:00", "Validation\n2024"),
              (cfg.inicio_prueba, cfg.fin_serie, "Test\n2025")]
    for i, (x0, x1, t) in enumerate(tramos):
        for ax in (a, b):
            ax.axvspan(pd.Timestamp(x0), pd.Timestamp(x1), color=["#ffffff", "#f3f2ee", "#e9e8e2"][i], lw=0, zorder=0)
        a.text(pd.Timestamp(x0) + (pd.Timestamp(x1) - pd.Timestamp(x0)) / 2, 1.02, t, transform=a.get_xaxis_transform(),
               ha="center", va="bottom", fontsize=7, color=TINTA2)
    a.fill_between(d.index, d["min"], d["max"], color="#2a78d6", alpha=0.12, lw=0, label="Daily range (min–max)")
    a.plot(d.index, d["mean"], color="#2a78d6", lw=0.8, label="Daily mean")
    a.set_ylabel("Air temperature (°C)")
    a.legend(loc="lower left", ncol=2)
    a.set_title("Hourly TT series at Huayao (3329 m a.s.l.) and temporal split", pad=30)
    letra(a, "a")
    b.bar(falt.index, falt.values, width=24, color=TINTA3, align="edge")
    b.set_ylabel("Hours without\nrecord / month")
    b.set_title("Missing hours (logger outages: all six variables at once)")
    letra(b, "b")
    b.set_xlim(pd.Timestamp(cfg.inicio_serie), pd.Timestamp(cfg.fin_serie))
    datos = d.reset_index().rename(columns={"ts": "fecha", "mean": "TT_media", "min": "TT_min", "max": "TT_max"})
    datos = datos.merge(falt.rename("horas_faltantes_mes").reset_index().rename(columns={"ts": "fecha"}), on="fecha", how="left")
    W.guardar(fig, "Fig01_series_and_split", datos,
              "Hourly air temperature (TT) series of the Huayao AWS 2018–2025: daily mean and daily range; "
              "shading: training, validation and test blocks. (b) Hours without record per month; all of them "
              "correspond to simultaneous outages of the six variables.")


def fig02_climatologia(W: Escritor, art):
    m = art.clim["TT"]
    fig, ax = plt.subplots(figsize=(120 * MM, 62 * MM))
    im = ax.imshow(m, aspect="auto", cmap=cmap_secuencial(), origin="upper")
    ax.set_xticks(range(0, 24, 3))
    ax.set_xticklabels([f"{h:02d}" for h in range(0, 24, 3)])
    meses = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    ax.set_yticks(range(12))
    ax.set_yticklabels(meses)
    ax.set_xlabel("Local hour (UTC−5)")
    ax.grid(False)
    i_max, i_min = np.unravel_index(np.argmax(m), m.shape), np.unravel_index(np.argmin(m), m.shape)
    for (r, c), t in ((i_max, "max"), (i_min, "min")):
        ax.text(c, r, f"{m[r, c]:.1f}", ha="center", va="center", fontsize=6,
                color=texto_sobre(im.cmap(im.norm(m[r, c]))))
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Mean TT (°C)")
    cb.outline.set_linewidth(0.4)
    ax.set_title("Month–hour TT climatology (training 2018–2023 only)")
    datos = pd.DataFrame(m, index=meses, columns=[f"h{h:02d}" for h in range(24)]).reset_index(names="mes")
    W.guardar(fig, "Fig02_month_hour_climatology", datos,
              "Month–hour temperature climatology fitted exclusively on the training block; it is the basis of the "
              "thermal-anomaly decomposition, of the climatological reference model and of the TFT decoder inputs. "
              "The maximum and the minimum are labelled.")


def fig03_ventanas(W: Escritor, manifiestos):
    filas = [("validacion_corregido", "Validation 2024\n(every 30 days)", "#2a78d6"),
             ("prueba_corregido", "Test 2025\n(every 30 days)", "#eb6834"),
             ("prueba_original", "Test 2025\n(day 1 of each month)", TINTA3)]
    fig, ax = plt.subplots(figsize=(ANCHO2, 58 * MM))
    datos = []
    for r, (clave, nombre, color) in enumerate(filas):
        vent = manifiestos[clave][0]
        y = len(filas) - 1 - r
        for _, w in vent.iterrows():
            t0 = pd.Timestamp(w["origen_t0"])
            x0 = (t0 - pd.Timestamp(year=t0.year, month=1, day=1)) / pd.Timedelta(days=1)
            ancho = 30.0
            tono = color if w["ventana_k"] % 2 == 0 else color
            ax.add_patch(FancyBboxPatch((x0 + 0.15, y - 0.28), ancho - 0.3, 0.56, boxstyle="round,pad=0,rounding_size=0.8",
                                        lw=0, fc=tono, alpha=0.85 if w["ventana_k"] % 2 == 0 else 0.55))
            datos.append({"calendario": clave, "ventana_k": int(w["ventana_k"]), "origen_t0": t0,
                          "dia_inicio": x0, "dia_fin": x0 + ancho,
                          "solape_previo_h": int(w["solape_con_ventanas_previas_h"]),
                          "objetivos_validos": int(w["n_objetivo_valido"])})
        largo = manifiestos[clave][1]
        fv = pd.DatetimeIndex(largo["fecha_valida"]).unique()
        anio = fv[0].year
        todo = pd.date_range(f"{anio}-01-01", f"{anio}-12-31 23:00", freq="h")
        sin = todo.difference(fv)
        if len(sin):
            dias = np.unique((sin - pd.Timestamp(f"{anio}-01-01")) / pd.Timedelta(days=1) // 1)
            ax.scatter(dias + 0.5, np.full(len(dias), y - 0.42), marker="|", s=18, color=CRITICO, lw=0.9, zorder=3)
        sol = int(manifiestos[clave][0]["solape_con_ventanas_previas_h"].sum())
        txt = f"{len(fv):,} unique h · " + (f"{sol} h overlapped" if sol else "no overlap")
        ax.text(367, y, txt.replace(",", " "), va="center", ha="left", fontsize=6.8, color=TINTA2)
    v = manifiestos["prueba_original"][0]
    k2 = v[v["solape_con_ventanas_previas_h"] > 0]
    for _, w in k2.iterrows():
        t0 = pd.Timestamp(w["origen_t0"])
        x0 = (t0 - pd.Timestamp(year=t0.year, month=1, day=1)) / pd.Timedelta(days=1)
        ax.add_patch(Rectangle((x0, -0.3), 2, 0.6, fc="none", ec=CRITICO, lw=1.0, hatch="////", zorder=4))
        # One line in the white gap between the two test rows (two lines ran over the orange bars).
        ax.annotate("48 overlapped h (Feb → Mar)", xy=(x0 + 1, 0.3), xytext=(x0 + 10, 0.5), fontsize=6.3,
                    va="center", color=TINTA2, arrowprops=dict(arrowstyle="-", lw=0.6, color=TINTA2))
    ax.set_yticks(range(len(filas)))
    ax.set_yticklabels([f[1] for f in filas][::-1])
    meses = pd.date_range("2025-01-01", periods=12, freq="MS")
    ax.set_xticks([(m - pd.Timestamp("2025-01-01")).days for m in meses])
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_xlim(0, 366)
    ax.set_ylim(-0.7, len(filas) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_title("Evaluation design: 12 origins × 720 h per set")
    ax.legend(handles=[Line2D([], [], marker="|", ls="", color=CRITICO, markersize=7, label="days not covered")],
              loc="upper left", bbox_to_anchor=(0.0, -0.12), ncol=1)
    W.guardar(fig, "Fig03_window_design", pd.DataFrame(datos),
              "Evaluation calendars. Each bar is a 720 h window (h = 1 at origin t0; last allowed observation "
              "t0 − 1 h). The corrected calendar (origins every 30 days) covers 8640 unique hours without overlap; "
              "the original calendar (day 1 of each month), used only to contrast with the paper, covers 8592 "
              "unique hours with 48 h repeated between February and March and leaves days unevaluated (red marks).")


def fig04_antifuga(W: Escritor, raiz: Path, dir_f3: Path):
    partes = []
    for p in (raiz / "01_integrity" / "test_antifuga_detalle.csv", raiz / "02_boosted_trees" / "test_antifuga_arboles.csv",
              dir_f3 / "test_antifuga_redes.csv"):
        t = _leer(p)
        if t is not None:
            partes.append(t)
    t = pd.concat(partes, ignore_index=True)
    nombres = {"Climatologia_mes_hora": "Climatology", "Persistencia_diaria": "Daily persistence",
               "Oraculo_control": "Oracle (reads future TT)"}
    t["fila"] = t.apply(lambda r: (nombres.get(r["modelo"], etq(r["modelo"])) +
                                   (" · leak at t0" if r["modo_contexto"] == "fuga_t0" else "")), axis=1)
    t["control"] = t["modo_contexto"] != "causal"
    corr = ["nulos", "aleatorio_plausible", "extremo", "permutacion", "truncado"]
    corr_etq = ["Nulls", "Plausible\nrandom", "Extreme\n(9999)", "Permutation", "Truncated"]
    agg = (t.groupby(["fila", "control", "corrupcion"])
           .agg(n=("predicciones_identicas", "size"), iguales=("predicciones_identicas", "sum"),
                maxdif=("max_abs_dif", "max")).reset_index())
    operativos = list(dict.fromkeys(t.loc[~t["control"], "fila"]))
    controles = list(dict.fromkeys(t.loc[t["control"], "fila"]))
    filas = ([("hdr", "Operational C0 models — expected: identical forecast")] + [("f", f) for f in operativos] +
             [("hdr", "Negative controls with deliberate leakage — expected: leak detected")] + [("f", f) for f in controles])
    n = len(filas)
    fig, ax = plt.subplots(figsize=(ANCHO2, (20 + 5.6 * n) * MM))
    etiquetas_y = []
    for i, (tipo, fila) in enumerate(filas):
        y = n - 1 - i
        if tipo == "hdr":
            ax.text(-0.02, y - 0.05, fila, ha="left", va="center", fontsize=6.8, fontweight="bold", color=TINTA2,
                    transform=ax.transData)
            etiquetas_y.append("")
            continue
        etiquetas_y.append(fila)
        for j, c in enumerate(corr):
            r = agg[(agg["fila"] == fila) & (agg["corrupcion"] == c)]
            if r.empty:
                continue
            r = r.iloc[0]
            if not r["control"]:
                ok = r["iguales"] == r["n"]
                txt = f"{'✓' if ok else '✗'} {int(r['iguales'])}/{int(r['n'])} identical"
            else:
                det = r["n"] - r["iguales"]
                ok = det == r["n"]
                txt = f"{'✓' if ok else '✗'} {int(det)}/{int(r['n'])} detected"
            ax.add_patch(FancyBboxPatch((j + 0.04, y - 0.36), 0.92, 0.72, boxstyle="round,pad=0,rounding_size=0.08",
                                        fc=BIEN if ok else CRITICO, alpha=0.13, lw=0))
            ax.text(j + 0.5, y, txt, ha="center", va="center", fontsize=6.2, color=TINTA)
        md = agg[agg["fila"] == fila]["maxdif"].max()
        ax.text(len(corr) + 0.08, y, "0 (bitwise)" if md == 0 else f"{md:.2g} °C", va="center", fontsize=6.4,
                color=TINTA2)
    ax.set_xlim(0, len(corr) + 0.9)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xticks(np.arange(len(corr)) + 0.5)
    ax.set_xticklabels(corr_etq)
    ax.xaxis.tick_top()
    ax.set_yticks(range(n))
    ax.set_yticklabels(etiquetas_y[::-1])
    ax.text(len(corr) + 0.08, n - 0.4, "max |Δŷ|", fontsize=6.5, color=TINTA2, va="bottom")
    ax.grid(False)
    for sp in ("left", "bottom", "top"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Anti-leakage test: data with ts ≥ t0 replaced before forecasting", pad=24)
    W.guardar(fig, "Fig04_anti_leakage_test", agg,
              "Information-leakage test over 33 origins (validation, corrected and original test). For each "
              "corruption of the data with ts ≥ t0 the 720 h forecast is compared bitwise with the one obtained from "
              "clean data. All operational (C0) models produce identical forecasts; the three negative controls "
              "(off-by-one error at t0, oracle and LightGBM C1 with future exogenous variables) are detected in every "
              "case, which demonstrates the power of the test.")


def _mae_por_dia(comb: pd.DataFrame, conjunto: str, modelos: List[str]) -> pd.DataFrame:
    s = comb[(comb["conjunto"] == conjunto) & comb["modelo"].isin(modelos)].dropna(subset=["y"]).copy()
    s["dia"] = (s["h"] - 1) // 24 + 1
    s["ae"] = (s["yhat"] - s["y"]).abs()
    return s.groupby(["modelo", "dia"])["ae"].mean().rename("MAE").reset_index()


def _bandas_horizonte(ax):
    # Only the first label carries the unit: with it on all five, the last two ran into each other.
    limites = [(0.7, 1.5, "1–24 h"), (1.5, 3.5, "25–72"), (3.5, 7.5, "73–168"), (7.5, 14.5, "169–336"),
               (14.5, 32, "337–720")]
    for i, (a, b, t) in enumerate(limites):
        if i % 2 == 1:
            ax.axvspan(a, b, color="#f3f2ee", lw=0, zorder=0)
        ax.text(np.sqrt(a * b), 1.0, t, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6,
                color=TINTA3)


def fig05_mae_horizonte(W: Escritor, comb: pd.DataFrame):
    pa = ["REF|Climatologia", "REF|Persistencia_diaria", "LightGBM|W1|D1|anom|P2|C0", "LSTM", "TFT", "TFT_sens_lr"]
    pb = ["REF|Climatologia", "LightGBM|W1|D1|anom|P2|C0", "XGBoost|W1|D1|anom|P2|C0", "CatBoost|W1|D1|anom|P2|C0",
          "RandomForest|W1|D1|anom|P2|C0"]
    d = _mae_por_dia(comb, "prueba_corregido", list(dict.fromkeys(pa + pb)))
    fig, axs = plt.subplots(1, 2, figsize=(ANCHO2, 80 * MM), sharey=False, gridspec_kw={"wspace": 0.24})
    for ax, lista, titulo in ((axs[0], pa, "Networks vs. LightGBM and references"),
                              (axs[1], pb, "Tree family")):
        _bandas_horizonte(ax)
        for m in lista:
            s = d[d["modelo"] == m]
            if s.empty:
                continue
            nombre, col, mk, ls = ESTILO.get(m, (m, TINTA2, "", "-"))
            ax.plot(s["dia"], s["MAE"], color=col, ls=ls, marker=mk or None, markersize=2.4,
                    markerfacecolor="white" if ls == "--" and mk else col, markeredgewidth=0.7,
                    lw=1.1 if m.startswith("REF") else 1.3, label=nombre, zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(0.7, 32)
        ax.set_xticks([1, 2, 3, 5, 7, 10, 14, 21, 30])
        ax.set_xticklabels(["1", "2", "3", "5", "7", "10", "14", "21", "30"])
        ax.minorticks_off()
        ax.set_xlabel("Lead day (log scale; each day groups 24 h)")
        ax.set_title(titulo, pad=20)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    axs[0].set_ylabel("MAE (°C)")
    letra(axs[0], "a")
    letra(axs[1], "b")
    W.guardar(fig, "Fig05_MAE_by_lead_day", d.assign(modelo_etiqueta=d["modelo"].map(etq)),
              "Mean absolute error by lead day in the 2025 test (corrected calendar, 12 windows; each point "
              "aggregates 24 hours × 12 valid windows). Shaded bands delimit the lead-time bands used in the tables. "
              "(a) LSTM and TFT against LightGBM and the references; (b) tree models. Operational scenario C0.")


def fig06_habilidad(W: Escritor, met: pd.DataFrame):
    mods = ["LightGBM|W1|D1|anom|P2|C0", "XGBoost|W1|D1|anom|P2|C0", "CatBoost|W1|D1|anom|P2|C0",
            "RandomForest|W1|D1|anom|P2|C0", "LSTM", "TFT", "TFT_sens_lr", "REF|Persistencia_diaria"]
    mods = [m for m in mods if m in set(met["modelo"])]
    cols = ["global"] + TRAMOS
    fig, axs = plt.subplots(1, 2, figsize=(ANCHO2, (26 + 6.5 * len(mods)) * MM), sharey=True)
    filas = []
    mats = {}
    for conj in ("validacion_corregido", "prueba_corregido"):
        ref = met[(met["modelo"] == "REF|Climatologia") & (met["conjunto"] == conj)].set_index("tramo")["MAE"]
        M = np.full((len(mods), len(cols)), np.nan)
        for i, m in enumerate(mods):
            r = met[(met["modelo"] == m) & (met["conjunto"] == conj)].set_index("tramo")["MAE"]
            for j, c in enumerate(cols):
                M[i, j] = 100 * (1 - r[c] / ref[c])
                filas.append({"conjunto": conj, "modelo": m, "tramo": c, "MAE": r[c], "MAE_clim": ref[c],
                              "habilidad_pct": M[i, j]})
        mats[conj] = M
    lim = np.nanmax(np.abs(np.clip(np.concatenate([m.ravel() for m in mats.values()]), -30, 30)))
    norm = TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim)
    for ax, conj in zip(axs, ("validacion_corregido", "prueba_corregido")):
        M = mats[conj]
        im = ax.imshow(np.clip(M, -lim, lim), cmap=cmap_divergente().reversed(), norm=norm, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=6.3,
                        color=texto_sobre(im.cmap(norm(np.clip(M[i, j], -lim, lim)))))
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([TRAMOS_ETQ[c] for c in cols], rotation=0, fontsize=6.0)
        ax.set_xlabel("Lead-time band (h)")
        ax.set_yticks(range(len(mods)))
        ax.set_yticklabels([etq(m) for m in mods])
        ax.grid(False)
        ax.set_title(CONJUNTOS[conj])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    letra(axs[0], "a")
    letra(axs[1], "b")
    cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.015)
    cb.set_label("Skill vs. climatology (%)\nblue = better; red = worse")
    cb.outline.set_linewidth(0.4)
    W.guardar(fig, "Fig06_skill_vs_climatology", pd.DataFrame(filas),
              "Skill relative to the month–hour climatology, 100·(1 − MAE_model / MAE_climatology), by lead-time "
              "band. Blue: better than climatology; red: worse. The scale saturates at ±30 % so as not to hide "
              "small differences (the exact value is labelled in every cell).")


def fig07_ablacion(W: Escritor, met2: pd.DataFrame, efectos: pd.DataFrame):
    ids = [m for m in met2["modelo"].unique() if m.startswith("LightGBM|") and m.endswith("|P2|C0")]
    def desc(m):
        p = m.split("|")
        return f"{'+' if p[1] == 'W1' else '−'}wind  {'+' if p[2] == 'D1' else '−'}T_dep  " \
               f"{'anomaly' if p[3] == 'anom' else 'absolute'}"
    g = met2[(met2["tramo"] == "global") & met2["modelo"].isin(ids)]
    orden = g[g["conjunto"] == "prueba_corregido"].sort_values("MAE")["modelo"].tolist()
    fig, (a, b) = plt.subplots(1, 2, figsize=(ANCHO2, 78 * MM), width_ratios=[1.05, 1], gridspec_kw={"wspace": 0.44})
    marcas = {"validacion_corregido": ("o", "white", TINTA2), "prueba_corregido": ("o", TINTA, TINTA),
              "prueba_original": ("D", TINTA3, TINTA3)}
    for c, (mk, fc, ec) in marcas.items():
        s = g[g["conjunto"] == c].set_index("modelo").reindex(orden)
        a.scatter(s["MAE"], range(len(orden))[::-1], marker=mk, s=22, facecolor=fc, edgecolor=ec, lw=0.9,
                  label=CONJUNTOS[c], zorder=3)
    a.set_yticks(range(len(orden)))
    a.set_yticklabels([desc(m) for m in orden][::-1], fontsize=6.6)
    a.set_xlabel("Overall MAE (°C)")
    a.margins(x=0.10)
    a.set_title("MAE of the 8 configurations\n(LightGBM, C0, P2)", pad=8)
    a.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=3, handletextpad=0.2, columnspacing=0.8)
    letra(a, "a")
    e = efectos[efectos["conjunto"] == "prueba_corregido"].set_index("tramo")
    fil = ["A_viento", "B_Tdep", "C_anomalia", "AB", "AC", "BC", "ABC"]
    fil_etq = ["A wind", "B T_dep", "C anomaly", "A×B", "A×C", "B×C", "A×B×C"]
    cols = ["global"] + TRAMOS
    M = np.array([[e.loc[c, f] for c in cols] for f in fil])
    lim = np.max(np.abs(M))
    norm = TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim)
    im = b.imshow(M, cmap=cmap_divergente(), norm=norm, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            b.text(j, i, f"{M[i, j]:+.3f}", ha="center", va="center", fontsize=6, color=texto_sobre(im.cmap(norm(M[i, j]))))
    b.set_xticks(range(len(cols)))
    b.set_xticklabels([TRAMOS_ETQ[c] for c in cols], fontsize=6.0, rotation=40, ha="right", rotation_mode="anchor")
    b.set_xlabel("Lead-time band (h)")
    b.set_yticks(range(len(fil)))
    b.set_yticklabels(fil_etq)
    b.grid(False)
    b.tick_params(length=0)
    for s in b.spines.values():
        s.set_visible(False)
    b.set_title("Factorial effects on MAE (°C)\ncorrected test", pad=8)
    letra(b, "b")
    cb = fig.colorbar(im, ax=b, fraction=0.04, pad=0.02)
    cb.set_label("ΔMAE (°C)\nblue: the '+' level reduces the error")
    cb.outline.set_linewidth(0.4)
    datos = g.assign(configuracion=g["modelo"].map(desc))
    W.guardar(fig, "Fig07_factorial_ablation", datos,
              "2×2×2 factorial ablation in LightGBM (operational scenario C0, precipitation policy P2). "
              "(a) Overall MAE of each configuration in the three sets. (b) Yates effects on the MAE of the "
              "corrected test, overall and by band: effect = mean MAE with the '+' level − mean MAE with the '−' level.")


def fig08_reconciliacion(W: Escritor, met: pd.DataFrame, previos=(1.1680, 1.4255, 1.2935)):
    g = met[(met["tramo"] == "global") & (met["conjunto"] == "prueba_original")].set_index("modelo")["MAE"]
    abl = [m for m in g.index if m.startswith("LightGBM|") and m.endswith("|P2|C0")]
    filas = ["REF|Persistencia_diaria", "REF|Climatologia", "RandomForest|W1|D1|anom|P2|C0", "CatBoost|W1|D1|anom|P2|C0",
             "XGBoost|W1|D1|anom|P2|C0", "LightGBM|W1|D1|anom|P2|C0", "LSTM", "TFT", "TFT_sens_lr",
             "LightGBM|W1|D1|anom|P2|C1"]
    filas = [f for f in filas if f in g.index]
    fig, ax = plt.subplots(figsize=(ANCHO2, (20 + 6.5 * len(filas)) * MM))
    for i, m in enumerate(filas):
        nombre, col, mk, ls = ESTILO.get(m, (m, TINTA2, "o", "-"))
        y = len(filas) - 1 - i
        es_c1 = m.endswith("|C1")
        ax.barh(y, g[m], height=0.55, color=col if not m.startswith("REF") else "#d9d8d2",
                hatch="////" if (es_c1 or ls == "--") and not m.startswith("REF") else None,
                edgecolor="white" if (es_c1 or ls == "--") else "none", lw=0)
        ax.text(g[m] + 0.01, y, f"{g[m]:.3f}", va="center", fontsize=6.6, color=TINTA)
        if m == "LightGBM|W1|D1|anom|P2|C0" and abl:
            lo, hi = g[abl].min(), g[abl].max()
            ax.plot([lo, hi], [y + 0.38, y + 0.38], color=TINTA, lw=0.8)
            ax.plot([lo, lo], [y + 0.33, y + 0.43], color=TINTA, lw=0.8)
            ax.plot([hi, hi], [y + 0.33, y + 0.43], color=TINTA, lw=0.8)
    orden_v = sorted(range(len(previos)), key=lambda k: previos[k])
    for nivel, k in enumerate(orden_v):
        v = previos[k]
        ax.axvline(v, color=CRITICO, lw=0.8, zorder=4)
        ax.text(v, len(filas) - 0.5 + 0.55 * nivel, f"previous {k + 1}: {v:.4f}", ha="center", va="bottom",
                fontsize=6.2, color=CRITICO, bbox=dict(fc="white", ec="none", pad=0.6), zorder=6)
    ax.set_yticks(range(len(filas)))
    ax.set_yticklabels([etq(m) for m in filas][::-1])
    ax.set_xlabel("Overall MAE in the 2025 test with the paper's original calendar (°C)")
    ax.set_xlim(0, max(g[filas].max(), max(previos)) * 1.12)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.6, len(filas) + 1.35)
    ax.set_title("Reconciliation with previous figures (MAE 1.1680, 1.4255, 1.2935 °C)", pad=4)
    datos = pd.DataFrame({"modelo": filas, "etiqueta": [etq(m) for m in filas], "MAE_prueba_original": g[filas].values})
    datos.attrs = {}
    W.guardar(fig, "Fig08_reconciliation_previous_figures", datos,
              "Overall MAE in the 2025 test with the original calendar (day 1 of each month). The segment over "
              "LightGBM indicates the range of the 8 ablation configurations. Red lines: previous figures of the "
              "manuscript. Only the C1 diagnostic, which uses HR, wind and T_dep observed at the valid time (not "
              "available when issuing the forecast), reaches the order of magnitude of those figures; no operational "
              "C0 configuration does.")


def fig09_precipitacion(W: Escritor, pre: pd.DataFrame, vent_rr: Optional[pd.DataFrame]):
    fig, axs = plt.subplots(1, 3, figsize=(ANCHO2, 66 * MM), sharey=True, gridspec_kw={"wspace": 0.12})
    cols = ["global"] + TRAMOS
    for ax, conj in zip(axs, CONJUNTOS):
        s = pre[pre["conjunto"] == conj]
        for pol, mk, fc in (("P0", "o", "white"), ("P1", "o", TINTA)):
            r = s[s["politica_rr"] == pol].set_index("tramo").reindex(cols)
            ax.scatter(range(len(cols)), r["delta_MAE_vs_P2"], marker=mk, s=20, facecolor=fc, edgecolor=TINTA, lw=0.9,
                       zorder=3, label=f"{pol} − P2")
            ax.vlines(range(len(cols)), 0, r["delta_MAE_vs_P2"], color=EJE, lw=0.8, zorder=2)
        ax.axhline(0, color=TINTA2, lw=0.8)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([TRAMOS_ETQ[c] for c in cols], rotation=40, ha="right", rotation_mode="anchor",
                           fontsize=6.2)
        ax.set_xlabel("Lead-time band (h)")
        n = None
        if vent_rr is not None:
            n = int((vent_rr[vent_rr["conjunto"] == conj]["horas_RR_faltante_en_lookback"] > 0).sum())
        ax.set_title(CONJUNTOS[conj].replace(" (", "\n("), fontsize=7.5)
        if n is not None:   # below the axis label: as a third title line it ran into the next panel's title
            ax.text(0.5, -0.33, f"{n}/12 windows with missing RR", transform=ax.transAxes, ha="center", va="top",
                    fontsize=6.3, color=TINTA2)
    axs[0].set_ylabel("ΔMAE against P2 (°C)")
    axs[0].legend(loc="upper left")
    for i, ax in enumerate(axs):
        letra(ax, "abc"[i])
    W.guardar(fig, "Fig09_precipitation_sensitivity", pre,
              "Sensitivity to the precipitation policy (main LightGBM, same origins): MAE difference of P0 (no RR) "
              "and P1 (missing = 0 + mask) with respect to P2 (training month–hour climatology + mask). Negative "
              "values: the policy improves on P2. The differences are thousandths of a degree because RR is missing "
              "only during complete logger outages.")


def fig10_ejemplos(W: Escritor, comb: pd.DataFrame, ventanas=(0, 6)):
    mods = [("REF|Climatologia", 0.9), ("LightGBM|W1|D1|anom|P2|C0", 1.1), ("LSTM", 1.1), ("TFT", 1.2)]
    fig, axs = plt.subplots(len(ventanas), 2, figsize=(ANCHO2, 52 * MM * len(ventanas)), width_ratios=[1, 1.5])
    datos = []
    for r, k in enumerate(ventanas):
        s = comb[(comb["conjunto"] == "prueba_corregido") & (comb["ventana_k"] == k)]
        if s.empty:
            continue
        t0 = s["origen_t0"].iloc[0]
        obs = s[s["modelo"] == "REF|Climatologia"].set_index("fecha_valida")["y"]
        tft = s[s["modelo"] == "TFT"].set_index("fecha_valida")
        for c, (ax, horas) in enumerate(((axs[r, 0], 168), (axs[r, 1], 720))):
            sl = slice(None, t0 + pd.Timedelta(hours=horas - 1))
            agr = (lambda x: x) if horas == 168 else (lambda x: x.resample("D").mean())
            if not tft.empty and tft["q10"].notna().any():
                lo, hi = agr(tft["q10"].loc[sl]), agr(tft["q90"].loc[sl])
                ax.fill_between(lo.index, lo, hi, color="#eb6834", alpha=0.14, lw=0, label="TFT P10–P90")
            ax.plot(agr(obs.loc[sl]).index, agr(obs.loc[sl]).values, color=TINTA, lw=0.9, label="Observed")
            for m, lw in mods:
                p = s[s["modelo"] == m].set_index("fecha_valida")["yhat"].loc[sl]
                if p.empty:
                    continue
                nombre, col, mk, ls = ESTILO[m]
                ax.plot(agr(p).index, agr(p).values, color=col, ls=ls, lw=lw, label=nombre if m != "TFT" else "TFT (P50)")
            fecha = f"{t0.day:02d}-{MESES_ES[t0.month - 1]}-{t0.year}"
            ax.set_title(f"t0 = {fecha} · " + ("168 hourly h" if horas == 168 else "720 h, daily means"),
                         fontsize=7.5)
            fmt_fecha_es(ax, 2 if horas == 168 else 5)
            ax.set_ylabel("TT (°C)" if c == 0 else "")
            letra(ax, "abcd"[2 * r + c])
        datos.append(s[s["modelo"].isin([m for m, _ in mods])][["modelo", "ventana_k", "origen_t0", "h", "fecha_valida",
                                                                 "y", "yhat", "q10", "q90"]])
    h, l = axs[0, 1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    W.guardar(fig, "Fig10_forecast_examples", pd.concat(datos, ignore_index=True),
              "Forecasts for two windows of the corrected test chosen a priori by season (January: wet; July: dry), "
              "not by their error. Left: first 168 h at hourly resolution; right: 720 h as daily means. Shading: "
              "TFT P10–P90 interval.")


def fig11_probabilistico(W: Escritor, prob: pd.DataFrame):
    s = prob[prob["conjunto"] == "prueba_corregido"]
    mods = [m for m in ("TFT", "TFT_sens_lr") if m in set(s["modelo"])]
    cols = ["global"] + TRAMOS
    fig, axs = plt.subplots(1, 3, figsize=(ANCHO2, 62 * MM))
    x = np.arange(len(cols))
    w = 0.36 if len(mods) == 2 else 0.6
    for i, m in enumerate(mods):
        r = s[s["modelo"] == m].set_index("tramo").reindex(cols)
        off = (i - (len(mods) - 1) / 2) * w
        kw = dict(width=w * 0.92, color=ESTILO[m][1], hatch="////" if ESTILO[m][3] == "--" else None,
                  edgecolor="white", lw=0, label=etq(m))
        axs[0].bar(x + off, r["PICP"], **kw)
        axs[1].bar(x + off, r["MPIW"], **kw)
        axs[2].plot(x, r["frac_bajo_P10"], color=ESTILO[m][1], marker="v", ls=ESTILO[m][3], markersize=4)
        axs[2].plot(x, r["frac_sobre_P90"], color=ESTILO[m][1], marker="^", ls=ESTILO[m][3], markersize=4,
                    markerfacecolor="white")
    axs[0].axhline(0.80, color=TINTA, lw=0.8)
    axs[0].text(len(cols) - 0.5, 0.81, "nominal 0.80", ha="right", va="bottom", fontsize=6.3, color=TINTA2)
    axs[0].set_ylim(0, 1)
    axs[0].set_ylabel("PICP (P10–P90)")
    axs[1].set_ylabel("MPIW (°C)")
    axs[2].axhline(0.10, color=TINTA, lw=0.8)
    axs[2].set_ylabel("Fraction outside the interval")
    titulos = ("P10–P90 coverage", "Mean width (MPIW)", "Exceedances (nominal 0.10)")
    for i, ax in enumerate(axs):
        ax.set_xticks(x)
        ax.set_xticklabels([TRAMOS_ETQ[c] for c in cols], rotation=45, ha="right", fontsize=6.2)
        ax.set_xlabel("Lead-time band (h)")
        ax.set_title(titulos[i], fontsize=7.5)
        letra(ax, "abc"[i])
    h, l = axs[0].get_legend_handles_labels()
    h += [Line2D([], [], color=TINTA2, marker="v", ls="", markersize=4),
          Line2D([], [], color=TINTA2, marker="^", ls="", markersize=4, markerfacecolor="white"),
          Line2D([], [], color=TINTA2, ls="--")]
    l += ["(c) y < P10", "(c) y > P90", "(c) dashed = lr 1e-3"]
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0), fontsize=6.3)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    W.guardar(fig, "Fig11_TFT_calibration", s,
              "Probabilistic evaluation of the TFT on the corrected test: (a) empirical coverage of the P10–P90 "
              "interval (nominal 0.80); (b) mean interval width; (c) fraction of observations below P10 and above P90 "
              "(nominal 0.10 each).")


def fig12_curvas(W: Escritor, hist: pd.DataFrame, metas: pd.DataFrame):
    fig, axs = plt.subplots(1, 2, figsize=(ANCHO2, 60 * MM))
    grupos = (("LSTM", ["LSTM"], "MSE loss (standardised anomaly)"),
              ("TFT", [m for m in ("TFT", "TFT_sens_lr") if m in set(hist["modelo"])], "Mean quantile loss"))
    for ax, (tit, mods, ylab) in zip(axs, grupos):
        for m in mods:
            s = hist[hist["modelo"] == m]
            nombre, col, mk, ls = ESTILO[m]
            ax.plot(s["epoca"], s["perdida_ent"], color=col, ls=ls, lw=0.9, alpha=0.45, label=f"{nombre} · training")
            e = int(metas.set_index("modelo").loc[m, "mejor_epoca"])
            v = float(s.set_index("epoca").loc[e, "perdida_val"])
            # The chosen epoch goes in the legend: a text label next to the star ran over the curves.
            ax.plot(s["epoca"], s["perdida_val"], color=col, ls=ls, lw=1.4, marker=mk, markersize=3,
                    label=f"{nombre} · validation 2024 (★ epoch {e})")
            ax.scatter([e], [v], s=60, marker="*", color=col, edgecolor="white", lw=0.8, zorder=5)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylab)
        ax.set_title(tit + " (★ = epoch chosen on validation)", fontsize=7.5)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=6, ncol=1)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    letra(axs[0], "a")
    letra(axs[1], "b")
    W.guardar(fig, "Fig12_training_curves", hist,
              "Learning curves: training loss (faint line) and 2024 validation loss (solid line). The epoch is "
              "selected by the minimum validation loss; 2025 takes no part. With the manuscript's learning rate "
              "(1.1e-5) the TFT barely moves from its initialisation.")


def fig13_interpretabilidad(W: Escritor, imp: Optional[pd.DataFrame], vsn: Optional[pd.DataFrame],
                            atn: Optional[pd.DataFrame], tft_ref: str):
    fig, axs = plt.subplots(1, 3, figsize=(ANCHO2, 82 * MM), width_ratios=[1.05, 1.05, 1.1])
    datos = []
    if imp is not None:
        top = imp.head(15).iloc[::-1]
        axs[0].barh(range(len(top)), 100 * top["ganancia_rel"], height=0.6, color="#2a78d6")
        axs[0].set_yticks(range(len(top)))
        axs[0].set_yticklabels(top["variable"], fontsize=6.2)
        axs[0].set_xlabel("Relative gain (%)")
        axs[0].grid(axis="y", visible=False)
        datos.append(imp.assign(panel="a_LightGBM_ganancia"))
    axs[0].set_title("LightGBM\ngain (top 15)", fontsize=7.5)
    if vsn is not None:
        s = vsn[(vsn["modelo"] == tft_ref)].copy()
        s["etq"] = s["bloque"].map({"codificador": "enc.", "decodificador": "dec."}) + " · " + s["variable"]
        s = s.sort_values(["bloque", "peso_medio"], ascending=[False, True])
        cols = [("#eb6834" if b == "codificador" else "#f5b79d") for b in s["bloque"]]
        axs[1].barh(range(len(s)), s["peso_medio"], height=0.6, color=cols)
        axs[1].set_yticks(range(len(s)))
        axs[1].set_yticklabels(s["etq"], fontsize=6.0)
        axs[1].set_xlabel("Mean selection weight")
        axs[1].grid(axis="y", visible=False)
        axs[1].legend(handles=[Patch(color="#eb6834", label="encoder (past)"),
                               Patch(color="#f5b79d", label="decoder (known future)")],
                      loc="upper center", bbox_to_anchor=(0.4, -0.16), fontsize=6)
        datos.append(s.assign(panel="b_TFT_seleccion_variables"))
    axs[1].set_title(f"{etq(tft_ref).replace(' (', chr(10) + '(')}\nvariable selection", fontsize=7.5)
    if atn is not None:
        s = atn[atn["modelo"] == tft_ref].sort_values("rezago_h")
        axs[2].plot(s["rezago_h"], s["atencion_media"], color="#eb6834", lw=1.0)
        for k in range(24, 361, 24):
            axs[2].axvline(k, color=REJILLA, lw=0.5, zorder=0)
        axs[2].set_xlim(1, 360)
        axs[2].set_xticks([24, 72, 168, 240, 360])
        axs[2].set_xlabel("Lag relative to t0 (h)")
        axs[2].set_ylabel("Mean attention")
        axs[2].grid(axis="x", visible=False)
        datos.append(s.assign(panel="c_TFT_atencion"))
    axs[2].set_title(f"{etq(tft_ref).replace(' (', chr(10) + '(')}\nattention over the past 360 h", fontsize=7.5)
    for i, ax in enumerate(axs):
        letra(ax, "abc"[i])
    fig.tight_layout()
    W.guardar(fig, "Fig13_interpretability", pd.concat(datos, ignore_index=True) if datos else pd.DataFrame(),
              "Interpretability. (a) LightGBM gain importance (main configuration). (b) Mean weights of the TFT "
              "variable-selection networks on the corrected test: encoder (observed and known past only) and decoder "
              "(calendar, climatology and h only). (c) Mean attention of the 720 decoder queries over the 360 "
              "encoder hours; vertical lines every 24 h.")


def fig14_ventanas(W: Escritor, mvent: pd.DataFrame):
    mods = ["REF|Climatologia", "LightGBM|W1|D1|anom|P2|C0", "LSTM", "TFT"]
    s = mvent[(mvent["conjunto"] == "prueba_corregido") & mvent["modelo"].isin(mods)].copy()
    s["origen_t0"] = pd.to_datetime(s["origen_t0"])
    ks = sorted(s["ventana_k"].unique())
    fig, ax = plt.subplots(figsize=(ANCHO2, 80 * MM))
    for k in ks:
        r = s[s["ventana_k"] == k]
        ax.hlines(len(ks) - 1 - k, r["MAE"].min(), r["MAE"].max(), color=EJE, lw=0.8, zorder=1)
    off = {m: (i - 1.5) * 0.12 for i, m in enumerate(mods)}
    for m in mods:
        r = s[s["modelo"] == m].sort_values("ventana_k")
        nombre, col, mk, ls = ESTILO[m]
        ax.scatter(r["MAE"], len(ks) - 1 - r["ventana_k"] + off[m], marker=mk or "|", s=24 if mk else 40,
                   color=col if mk else TINTA2, edgecolor="white" if mk else None, lw=0.6 if mk else 1.4,
                   label=nombre, zorder=3)
    orig = s.drop_duplicates("ventana_k").sort_values("ventana_k")
    ax.set_yticks(range(len(ks)))
    ax.set_yticklabels([f"k={k:02d} · {t:%d-%b}" for k, t in zip(orig["ventana_k"], orig["origen_t0"])][::-1], fontsize=6.4)
    ax.set_xlabel("Window MAE (°C)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4)
    ax.set_title("MAE per 720 h window in the corrected test (paired units of step 04)")
    W.guardar(fig, "Fig14_MAE_per_window", s,
              "MAE of each of the 12 windows of the corrected test. The between-window variability often exceeds the "
              "difference between models, which motivates the paired comparison (Diebold–Mariano, Wilcoxon and block "
              "bootstrap) of step 04.")


# ==============================================================================
# ORCHESTRATOR
# ==============================================================================
def generar_todo(raiz: Path, dir_f3: Path, serie, art, manifiestos, cfg) -> List[Path]:
    estilo_base()
    W = Escritor(dir_f3 / "figures")
    d2 = raiz / "02_boosted_trees"
    comb = _leer_largo(dir_f3 / "predicciones_combinadas_fases2_3")
    met = _leer(dir_f3 / "metricas_puntuales_todas.csv")
    fig01_serie(W, serie, cfg)
    fig02_climatologia(W, art)
    fig03_ventanas(W, manifiestos)
    fig04_antifuga(W, raiz, dir_f3)
    if comb is not None:
        fig05_mae_horizonte(W, comb)
    if met is not None:
        fig06_habilidad(W, met)
    met2, efe, pre = _leer(d2 / "metricas_todas.csv"), _leer(d2 / "ablacion_efectos_factoriales.csv"), \
        _leer(d2 / "precipitacion_P0_P1_P2.csv")
    if met2 is not None and efe is not None:
        fig07_ablacion(W, met2, efe)
    if met is not None:
        fig08_reconciliacion(W, met)
    if pre is not None:
        fig09_precipitacion(W, pre, _leer(d2 / "precipitacion_ventanas_con_RR_faltante.csv"))
    if comb is not None:
        fig10_ejemplos(W, comb)
    prob = _leer(dir_f3 / "metricas_probabilisticas_TFT.csv")
    if prob is not None:
        fig11_probabilistico(W, prob)
    hist, metas = _leer(dir_f3 / "historial_entrenamiento.csv"), _leer(dir_f3 / "redes_entrenadas.csv")
    if hist is not None and metas is not None:
        fig12_curvas(W, hist, metas)
    vsn = _leer(dir_f3 / "tft_pesos_seleccion_variables.csv")
    atn = _leer(dir_f3 / "tft_atencion_por_rezago.csv")
    tft_ref = "TFT"
    if metas is not None and "TFT_sens_lr" in set(metas["modelo"]):
        mm = metas.set_index("modelo")["mejor_perdida_val"]
        tft_ref = "TFT_sens_lr" if mm["TFT_sens_lr"] < mm["TFT"] else "TFT"
    fig13_interpretabilidad(W, _leer(d2 / "importancia_LightGBM_principal.csv"), vsn, atn, tft_ref)
    mv = _leer(dir_f3 / "mae_por_ventana_todas.csv")
    if mv is not None:
        fig14_ventanas(W, mv)
    W.cuadernillo()
    return W.archivos

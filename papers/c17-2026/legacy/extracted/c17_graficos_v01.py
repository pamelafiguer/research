# -*- coding: utf-8 -*-
"""
==============================================================================
C17-2026 · Ruta C · Figuras de publicación (fases 1-3)
==============================================================================
Genera 14 figuras en <dir_f3>/figuras/:
  FigNN_nombre.png  (300 ppp)  ·  FigNN_nombre.pdf (vectorial, fuentes TrueType
  incrustadas)  ·  FigNN_nombre_datos.csv (los datos exactos de la figura)
y un cuadernillo figuras_C17_fases1-3.pdf con todas las figuras y sus leyendas.

Convenciones visuales (fijas en todas las figuras)
--------------------------------------------------
* Cada modelo conserva su color y su marcador en todas las figuras (paleta
  categórica validada para daltonismo: separación adyacente ΔE ≥ 9.1 bajo
  protanopía; los tonos claros llevan marcador + leyenda + CSV como relevo).
* Referencias (climatología, persistencia) en tinta neutra; C1 (no operativo)
  en violeta con trama, siempre rotulado como diagnóstico.
* Mapas de calor de magnitud: rampa secuencial azul; de signo (habilidad,
  efectos): rampa divergente azul ↔ rojo con punto medio gris.
* Rejilla y ejes en líneas finas continuas; un solo eje y por panel.
Anchos: 190 mm (doble columna Elsevier) o 90 mm (columna simple).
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

# entidad → (etiqueta, color, marcador, estilo de línea)
ESTILO: Dict[str, Tuple[str, str, str, str]] = {
    "LightGBM|W1|D1|anom|P2|C0": ("LightGBM", "#2a78d6", "o", "-"),
    "TFT": ("TFT", "#eb6834", "s", "-"),
    "LSTM": ("LSTM", "#1baf7a", "^", "-"),
    "XGBoost|W1|D1|anom|P2|C0": ("XGBoost", "#eda100", "D", "-"),
    "CatBoost|W1|D1|anom|P2|C0": ("CatBoost", "#e87ba4", "v", "-"),
    "RandomForest|W1|D1|anom|P2|C0": ("Random Forest", "#008300", "P", "-"),
    "TFT_sens_lr": ("TFT (lr 1e-3, sensibilidad)", "#eb6834", "s", "--"),
    "REF|Climatologia": ("Climatología mes-hora", TINTA2, "", "--"),
    "REF|Persistencia_diaria": ("Persistencia diaria", TINTA3, "", ":"),
    "LightGBM|W1|D1|anom|P2|C1": ("LightGBM C1 (oráculo, no operativo)", "#6250d6", "X", "-"),
}
CONJUNTOS = {"validacion_corregido": "Validación 2024", "prueba_corregido": "Prueba 2025 (corregido)",
             "prueba_original": "Prueba 2025 (calendario original)"}
TRAMOS = ["001-024", "025-072", "073-168", "169-336", "337-720"]
TRAMOS_ETQ = {"global": "Global", "001-024": "1–24", "025-072": "25–72", "073-168": "73–168",
              "169-336": "169–336", "337-720": "337–720"}


MESES_ES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]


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


def letra(ax, s: str, pad: Optional[float] = None) -> None:
    p = pad if pad is not None else getattr(ax.title, "_pad", 6.0)
    ax.set_title(f"({s})  " + ax.get_title(loc="left"), loc="left", pad=p)


def cmap_secuencial():
    return LinearSegmentedColormap.from_list("azul", AZUL_RAMPA)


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
            fig.savefig(p, metadata={"Creator": "C17-2026 Ruta C"} if ext == "pdf" else None)
            self.archivos.append(p)
        p = self.carpeta / f"{nombre}_datos.csv"
        datos.to_csv(p, index=False)
        self.archivos.append(p)
        self.figs.append((nombre, leyenda, fig))
        print(f"[FIG] {nombre} ({(self.carpeta / (nombre + '.png')).stat().st_size / 1024:.0f} KB png)")

    def cuadernillo(self) -> Path:
        p = self.carpeta / "figuras_C17_fases1-3.pdf"
        with PdfPages(p) as pdf:
            for nombre, leyenda, fig in self.figs:
                w, h = fig.get_size_inches()
                lineas = textwrap.wrap(leyenda, 150)
                fig.subplots_adjust(bottom=None)
                txt = fig.text(0.0, -0.02, "\n".join([nombre.replace("_", " ")] + lineas), ha="left", va="top",
                               fontsize=6.5, color=TINTA2, transform=fig.transFigure)
                pdf.savefig(fig, bbox_inches="tight")
                txt.remove()
                plt.close(fig)
        self.archivos.append(p)
        print(f"[FIG] cuadernillo {p.name} ({p.stat().st_size / 1024:.0f} KB)")
        return p


# ==============================================================================
# CARGA
# ==============================================================================
def _leer(p: Path) -> Optional[pd.DataFrame]:
    return pd.read_csv(p) if p.is_file() else None


def _leer_largo(base: Path) -> Optional[pd.DataFrame]:
    for ext in (".parquet", ".csv.gz"):
        p = base.with_name(base.name + ext)
        if p.is_file():
            # round_trip: el lector rápido por defecto puede errar en 1 ulp al convertir texto a float
            d = pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p, float_precision="round_trip")
            d["origen_t0"] = pd.to_datetime(d["origen_t0"])
            d["fecha_valida"] = pd.to_datetime(d["fecha_valida"])
            return d
    return None


# ==============================================================================
# FIGURAS
# ==============================================================================
def fig01_serie(W: Escritor, serie, cfg):
    d = serie["TT"].resample("D").agg(["mean", "min", "max"])
    falt = serie["TT"].isna().resample("MS").sum()
    fig, (a, b) = plt.subplots(2, 1, figsize=(ANCHO2, 88 * MM), height_ratios=[3.2, 1], sharex=True, gridspec_kw={"hspace": 0.36})
    tramos = [(cfg.inicio_entrenamiento, cfg.fin_entrenamiento, "Entrenamiento\n2018–2023"),
              (cfg.inicio_validacion, "2024-12-31 23:00", "Validación\n2024"),
              (cfg.inicio_prueba, cfg.fin_serie, "Prueba\n2025")]
    for i, (x0, x1, t) in enumerate(tramos):
        for ax in (a, b):
            ax.axvspan(pd.Timestamp(x0), pd.Timestamp(x1), color=["#ffffff", "#f3f2ee", "#e9e8e2"][i], lw=0, zorder=0)
        a.text(pd.Timestamp(x0) + (pd.Timestamp(x1) - pd.Timestamp(x0)) / 2, 1.02, t, transform=a.get_xaxis_transform(),
               ha="center", va="bottom", fontsize=7, color=TINTA2)
    a.fill_between(d.index, d["min"], d["max"], color="#2a78d6", alpha=0.12, lw=0, label="Rango diario (mín–máx)")
    a.plot(d.index, d["mean"], color="#2a78d6", lw=0.8, label="Media diaria")
    a.set_ylabel("Temperatura del aire (°C)")
    a.legend(loc="lower left", ncol=2)
    a.set_title("Serie horaria de TT en Huayao (3329 m s. n. m.) y partición temporal", pad=28)
    letra(a, "a")
    b.bar(falt.index, falt.values, width=24, color=TINTA3, align="edge")
    b.set_ylabel("Horas sin\nregistro / mes")
    b.set_title("Horas faltantes (caídas del registrador: las seis variables a la vez)")
    letra(b, "b")
    b.set_xlim(pd.Timestamp(cfg.inicio_serie), pd.Timestamp(cfg.fin_serie))
    datos = d.reset_index().rename(columns={"ts": "fecha", "mean": "TT_media", "min": "TT_min", "max": "TT_max"})
    datos = datos.merge(falt.rename("horas_faltantes_mes").reset_index().rename(columns={"ts": "fecha"}), on="fecha", how="left")
    W.guardar(fig, "Fig01_serie_y_particion", datos,
              "Serie horaria de temperatura del aire (TT) de la EMA Huayao 2018–2025: media diaria y rango diario; "
              "sombreado: bloques de entrenamiento, validación y prueba. (b) Horas sin registro por mes; todas "
              "corresponden a caídas simultáneas de las seis variables.")


def fig02_climatologia(W: Escritor, art):
    m = art.clim["TT"]
    fig, ax = plt.subplots(figsize=(120 * MM, 62 * MM))
    im = ax.imshow(m, aspect="auto", cmap=cmap_secuencial(), origin="upper")
    ax.set_xticks(range(0, 24, 3))
    ax.set_xticklabels([f"{h:02d}" for h in range(0, 24, 3)])
    meses = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
    ax.set_yticks(range(12))
    ax.set_yticklabels(meses)
    ax.set_xlabel("Hora local (UTC−5)")
    ax.grid(False)
    i_max, i_min = np.unravel_index(np.argmax(m), m.shape), np.unravel_index(np.argmin(m), m.shape)
    for (r, c), t in ((i_max, "máx"), (i_min, "mín")):
        ax.text(c, r, f"{m[r, c]:.1f}", ha="center", va="center", fontsize=6,
                color=texto_sobre(im.cmap(im.norm(m[r, c]))))
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("TT media (°C)")
    cb.outline.set_linewidth(0.4)
    ax.set_title("Climatología mes-hora de TT (sólo entrenamiento 2018–2023)")
    datos = pd.DataFrame(m, index=meses, columns=[f"h{h:02d}" for h in range(24)]).reset_index(names="mes")
    W.guardar(fig, "Fig02_climatologia_mes_hora", datos,
              "Climatología mes-hora de la temperatura ajustada exclusivamente con el bloque de entrenamiento; "
              "es la base de la descomposición en anomalía térmica, del modelo de referencia climatológico y de "
              "las entradas del decodificador del TFT. Se rotulan el máximo y el mínimo.")


def fig03_ventanas(W: Escritor, manifiestos):
    filas = [("validacion_corregido", "Validación 2024\n(cada 30 días)", "#2a78d6"),
             ("prueba_corregido", "Prueba 2025\n(cada 30 días)", "#eb6834"),
             ("prueba_original", "Prueba 2025\n(día 1 de cada mes)", TINTA3)]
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
        txt = f"{len(fv):,} h únicas · " + (f"{sol} h solapadas" if sol else "sin solape")
        ax.text(367, y, txt.replace(",", " "), va="center", ha="left", fontsize=6.8, color=TINTA2)
    v = manifiestos["prueba_original"][0]
    k2 = v[v["solape_con_ventanas_previas_h"] > 0]
    for _, w in k2.iterrows():
        t0 = pd.Timestamp(w["origen_t0"])
        x0 = (t0 - pd.Timestamp(year=t0.year, month=1, day=1)) / pd.Timedelta(days=1)
        ax.add_patch(Rectangle((x0, -0.3), 2, 0.6, fc="none", ec=CRITICO, lw=1.0, hatch="////", zorder=4))
        ax.annotate("48 h solapadas\n(feb → mar)", xy=(x0 + 1, 0.3), xytext=(x0 + 12, 0.75), fontsize=6.5,
                    color=TINTA2, arrowprops=dict(arrowstyle="-", lw=0.6, color=TINTA2))
    ax.set_yticks(range(len(filas)))
    ax.set_yticklabels([f[1] for f in filas][::-1])
    meses = pd.date_range("2025-01-01", periods=12, freq="MS")
    ax.set_xticks([(m - pd.Timestamp("2025-01-01")).days for m in meses])
    ax.set_xticklabels(["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"])
    ax.set_xlim(0, 366)
    ax.set_ylim(-0.7, len(filas) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_title("Diseño de evaluación: 12 orígenes × 720 h por conjunto")
    ax.legend(handles=[Line2D([], [], marker="|", ls="", color=CRITICO, markersize=7, label="días no cubiertos")],
              loc="upper left", bbox_to_anchor=(0.0, -0.12), ncol=1)
    W.guardar(fig, "Fig03_diseno_de_ventanas", pd.DataFrame(datos),
              "Calendarios de evaluación. Cada barra es una ventana de 720 h (h = 1 en el origen t0; última "
              "observación permitida t0 − 1 h). El calendario corregido (orígenes cada 30 días) cubre 8640 h únicas "
              "sin solape; el calendario original (día 1 de cada mes), usado sólo para contrastar con el artículo, "
              "cubre 8592 h únicas con 48 h repetidas entre febrero y marzo y deja días sin evaluar (marcas rojas).")


def fig04_antifuga(W: Escritor, raiz: Path, dir_f3: Path):
    partes = []
    for p in (raiz / "fase1_v01" / "test_antifuga_detalle.csv", raiz / "fase2_v01" / "test_antifuga_arboles.csv",
              dir_f3 / "test_antifuga_redes.csv"):
        t = _leer(p)
        if t is not None:
            partes.append(t)
    t = pd.concat(partes, ignore_index=True)
    nombres = {"Climatologia_mes_hora": "Climatología", "Persistencia_diaria": "Persistencia diaria",
               "Oraculo_control": "Oráculo (lee TT futura)"}
    t["fila"] = t.apply(lambda r: (nombres.get(r["modelo"], etq(r["modelo"])) +
                                   (" · fuga en t0" if r["modo_contexto"] == "fuga_t0" else "")), axis=1)
    t["control"] = t["modo_contexto"] != "causal"
    corr = ["nulos", "aleatorio_plausible", "extremo", "permutacion", "truncado"]
    corr_etq = ["Nulos", "Aleatorio\nplausible", "Extremo\n(9999)", "Permutación", "Truncado"]
    agg = (t.groupby(["fila", "control", "corrupcion"])
           .agg(n=("predicciones_identicas", "size"), iguales=("predicciones_identicas", "sum"),
                maxdif=("max_abs_dif", "max")).reset_index())
    operativos = list(dict.fromkeys(t.loc[~t["control"], "fila"]))
    controles = list(dict.fromkeys(t.loc[t["control"], "fila"]))
    filas = ([("hdr", "Modelos operativos C0 — esperado: pronóstico idéntico")] + [("f", f) for f in operativos] +
             [("hdr", "Controles negativos con fuga deliberada — esperado: fuga detectada")] + [("f", f) for f in controles])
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
                txt = f"{'✓' if ok else '✗'} {int(r['iguales'])}/{int(r['n'])} idénticas"
            else:
                det = r["n"] - r["iguales"]
                ok = det == r["n"]
                txt = f"{'✓' if ok else '✗'} {int(det)}/{int(r['n'])} detectada"
            ax.add_patch(FancyBboxPatch((j + 0.04, y - 0.36), 0.92, 0.72, boxstyle="round,pad=0,rounding_size=0.08",
                                        fc=BIEN if ok else CRITICO, alpha=0.13, lw=0))
            ax.text(j + 0.5, y, txt, ha="center", va="center", fontsize=6.2, color=TINTA)
        md = agg[agg["fila"] == fila]["maxdif"].max()
        ax.text(len(corr) + 0.08, y, "0 (bit a bit)" if md == 0 else f"{md:.2g} °C", va="center", fontsize=6.4,
                color=TINTA2)
    ax.set_xlim(0, len(corr) + 0.9)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xticks(np.arange(len(corr)) + 0.5)
    ax.set_xticklabels(corr_etq)
    ax.xaxis.tick_top()
    ax.set_yticks(range(n))
    ax.set_yticklabels(etiquetas_y[::-1])
    ax.text(len(corr) + 0.08, n - 0.4, "máx |Δŷ|", fontsize=6.5, color=TINTA2, va="bottom")
    ax.grid(False)
    for sp in ("left", "bottom", "top"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Test antifuga: datos con ts ≥ t0 reemplazados antes de predecir", pad=24)
    W.guardar(fig, "Fig04_test_antifuga", agg,
              "Prueba de ausencia de fuga de información sobre 33 orígenes (validación, prueba corregida y "
              "original). Para cada corrupción de los datos con ts ≥ t0 se compara bit a bit el pronóstico de 720 h "
              "con el obtenido con datos limpios. Todos los modelos operativos (C0) producen pronósticos idénticos; "
              "los tres controles negativos (error off-by-one en t0, oráculo y LightGBM C1 con exógenas futuras) "
              "son detectados en todos los casos, lo que demuestra la potencia de la prueba.")


def _mae_por_dia(comb: pd.DataFrame, conjunto: str, modelos: List[str]) -> pd.DataFrame:
    s = comb[(comb["conjunto"] == conjunto) & comb["modelo"].isin(modelos)].dropna(subset=["y"]).copy()
    s["dia"] = (s["h"] - 1) // 24 + 1
    s["ae"] = (s["yhat"] - s["y"]).abs()
    return s.groupby(["modelo", "dia"])["ae"].mean().rename("MAE").reset_index()


def _bandas_horizonte(ax):
    limites = [(0.7, 1.5, "1–24 h"), (1.5, 3.5, "25–72 h"), (3.5, 7.5, "73–168 h"), (7.5, 14.5, "169–336 h"),
               (14.5, 32, "337–720 h")]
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
    for ax, lista, titulo in ((axs[0], pa, "Redes vs. LightGBM y referencias"),
                              (axs[1], pb, "Familia de árboles")):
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
        ax.set_xlabel("Día de anticipación (escala log.; cada día agrupa 24 h)")
        ax.set_title(titulo, pad=20)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    axs[0].set_ylabel("MAE (°C)")
    letra(axs[0], "a")
    letra(axs[1], "b")
    W.guardar(fig, "Fig05_MAE_por_horizonte", d.assign(modelo_etiqueta=d["modelo"].map(etq)),
              "Error absoluto medio por día de anticipación en la prueba 2025 (calendario corregido, 12 ventanas; "
              "cada punto agrega 24 horas × 12 ventanas válidas). Las bandas sombreadas delimitan los tramos de "
              "horizonte usados en las tablas. (a) LSTM y TFT frente a LightGBM y las referencias; (b) modelos de "
              "árboles. Escenario operativo C0.")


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
        ax.set_xlabel("Tramo de horizonte (h)")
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
    cb.set_label("Habilidad vs. climatología (%)\nazul = mejor; rojo = peor")
    cb.outline.set_linewidth(0.4)
    W.guardar(fig, "Fig06_habilidad_vs_climatologia", pd.DataFrame(filas),
              "Habilidad relativa a la climatología mes-hora, 100·(1 − MAE_modelo / MAE_climatología), por tramo de "
              "horizonte. Azul: mejor que la climatología; rojo: peor. La escala se satura en ±30 % para no "
              "ocultar diferencias pequeñas (el valor exacto se rotula en cada celda).")


def fig07_ablacion(W: Escritor, met2: pd.DataFrame, efectos: pd.DataFrame):
    ids = [m for m in met2["modelo"].unique() if m.startswith("LightGBM|") and m.endswith("|P2|C0")]
    def desc(m):
        p = m.split("|")
        return f"{'+' if p[1] == 'W1' else '−'}viento  {'+' if p[2] == 'D1' else '−'}T_dep  " \
               f"{'anomalía' if p[3] == 'anom' else 'absoluto'}"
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
    a.set_xlabel("MAE global (°C)")
    a.margins(x=0.10)
    a.set_title("MAE de las 8 configuraciones\\n(LightGBM, C0, P2)", pad=8)
    a.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=3, handletextpad=0.2, columnspacing=0.8)
    letra(a, "a")
    e = efectos[efectos["conjunto"] == "prueba_corregido"].set_index("tramo")
    fil = ["A_viento", "B_Tdep", "C_anomalia", "AB", "AC", "BC", "ABC"]
    fil_etq = ["A viento", "B T_dep", "C anomalía", "A×B", "A×C", "B×C", "A×B×C"]
    cols = ["global"] + TRAMOS
    M = np.array([[e.loc[c, f] for c in cols] for f in fil])
    lim = np.max(np.abs(M))
    norm = TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim)
    im = b.imshow(M, cmap=cmap_divergente(), norm=norm, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            b.text(j, i, f"{M[i, j]:+.3f}", ha="center", va="center", fontsize=6, color=texto_sobre(im.cmap(norm(M[i, j]))))
    b.set_xticks(range(len(cols)))
    b.set_xticklabels([TRAMOS_ETQ[c] for c in cols], fontsize=6.0)
    b.set_xlabel("Tramo de horizonte (h)")
    b.set_yticks(range(len(fil)))
    b.set_yticklabels(fil_etq)
    b.grid(False)
    b.tick_params(length=0)
    for s in b.spines.values():
        s.set_visible(False)
    b.set_title("Efectos factoriales sobre el MAE (°C),\\nprueba corregida", pad=8)
    letra(b, "b")
    cb = fig.colorbar(im, ax=b, fraction=0.04, pad=0.02)
    cb.set_label("ΔMAE (°C)\nazul: el nivel '+' reduce el error")
    cb.outline.set_linewidth(0.4)
    datos = g.assign(configuracion=g["modelo"].map(desc))
    W.guardar(fig, "Fig07_ablacion_factorial", datos,
              "Ablación factorial 2×2×2 en LightGBM (escenario operativo C0, política de precipitación P2). "
              "(a) MAE global de cada configuración en los tres conjuntos. (b) Efectos de Yates sobre el MAE de la "
              "prueba corregida, global y por tramo: efecto = MAE medio con el nivel '+' − MAE medio con el nivel '−'.")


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
        ax.text(v, len(filas) - 0.5 + 0.55 * nivel, f"previo {k + 1}: {v:.4f}", ha="center", va="bottom",
                fontsize=6.2, color=CRITICO, bbox=dict(fc="white", ec="none", pad=0.6), zorder=6)
    ax.set_yticks(range(len(filas)))
    ax.set_yticklabels([etq(m) for m in filas][::-1])
    ax.set_xlabel("MAE global en la prueba 2025 con el calendario original del artículo (°C)")
    ax.set_xlim(0, max(g[filas].max(), max(previos)) * 1.12)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.6, len(filas) + 1.35)
    ax.set_title("Reconciliación con las cifras previas (MAE 1.1680, 1.4255, 1.2935 °C)", pad=4)
    datos = pd.DataFrame({"modelo": filas, "etiqueta": [etq(m) for m in filas], "MAE_prueba_original": g[filas].values})
    datos.attrs = {}
    W.guardar(fig, "Fig08_reconciliacion_cifras_previas", datos,
              "MAE global en la prueba 2025 con el calendario original (día 1 de cada mes). El segmento sobre "
              "LightGBM indica el rango de las 8 configuraciones de la ablación. Líneas rojas: cifras previas del "
              "manuscrito. Sólo el diagnóstico C1, que usa HR, viento y T_dep observados en la fecha válida (no "
              "disponibles al emitir el pronóstico), alcanza el orden de magnitud de esas cifras; ninguna "
              "configuración operativa C0 lo hace.")


def fig09_precipitacion(W: Escritor, pre: pd.DataFrame, vent_rr: Optional[pd.DataFrame]):
    fig, axs = plt.subplots(1, 3, figsize=(ANCHO2, 62 * MM), sharey=True)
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
        ax.set_xticklabels([TRAMOS_ETQ[c] for c in cols], rotation=0, fontsize=6.2)
        ax.set_xlabel("Tramo de horizonte (h)")
        n = None
        if vent_rr is not None:
            n = int((vent_rr[vent_rr["conjunto"] == conj]["horas_RR_faltante_en_lookback"] > 0).sum())
        ax.set_title(CONJUNTOS[conj] + (f"\n{n}/12 ventanas con RR faltante" if n is not None else ""), fontsize=7.5)
    axs[0].set_ylabel("ΔMAE frente a P2 (°C)")
    axs[0].legend(loc="upper left")
    for i, ax in enumerate(axs):
        letra(ax, "abc"[i])
    W.guardar(fig, "Fig09_sensibilidad_precipitacion", pre,
              "Sensibilidad a la política de precipitación (LightGBM principal, mismos orígenes): diferencia de MAE "
              "de P0 (sin RR) y P1 (faltantes = 0 + máscara) respecto de P2 (climatología mes-hora de entrenamiento + "
              "máscara). Valores negativos: la política mejora a P2. Las diferencias son de milésimas de grado porque "
              "la RR falta sólo durante caídas completas del registrador.")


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
            ax.plot(agr(obs.loc[sl]).index, agr(obs.loc[sl]).values, color=TINTA, lw=0.9, label="Observado")
            for m, lw in mods:
                p = s[s["modelo"] == m].set_index("fecha_valida")["yhat"].loc[sl]
                if p.empty:
                    continue
                nombre, col, mk, ls = ESTILO[m]
                ax.plot(agr(p).index, agr(p).values, color=col, ls=ls, lw=lw, label=nombre if m != "TFT" else "TFT (P50)")
            fecha = f"{t0.day:02d}-{MESES_ES[t0.month - 1]}-{t0.year}"
            ax.set_title(f"t0 = {fecha} · " + ("168 h horarias" if horas == 168 else "720 h, medias diarias"),
                         fontsize=7.5)
            fmt_fecha_es(ax, 2 if horas == 168 else 5)
            ax.set_ylabel("TT (°C)" if c == 0 else "")
            letra(ax, "abcd"[2 * r + c])
        datos.append(s[s["modelo"].isin([m for m, _ in mods])][["modelo", "ventana_k", "origen_t0", "h", "fecha_valida",
                                                                "y", "yhat", "q10", "q90"]])
    h, l = axs[0, 1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    W.guardar(fig, "Fig10_ejemplos_de_pronostico", pd.concat(datos, ignore_index=True),
              "Pronósticos para dos ventanas de la prueba corregida elegidas a priori por estación (enero: lluviosa; "
              "julio: seca), no por su error. Izquierda: primeras 168 h en resolución horaria; derecha: 720 h en "
              "medias diarias. Sombreado: intervalo P10–P90 del TFT.")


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
    axs[2].set_ylabel("Fracción fuera del intervalo")
    titulos = ("Cobertura P10–P90", "Ancho medio (MPIW)", "Excedencias (nominal 0.10)")
    for i, ax in enumerate(axs):
        ax.set_xticks(x)
        ax.set_xticklabels([TRAMOS_ETQ[c] for c in cols], rotation=45, ha="right", fontsize=6.2)
        ax.set_xlabel("Tramo de horizonte (h)")
        ax.set_title(titulos[i], fontsize=7.5)
        letra(ax, "abc"[i])
    h, l = axs[0].get_legend_handles_labels()
    h += [Line2D([], [], color=TINTA2, marker="v", ls="", markersize=4),
          Line2D([], [], color=TINTA2, marker="^", ls="", markersize=4, markerfacecolor="white"),
          Line2D([], [], color=TINTA2, ls="--")]
    l += ["(c) y < P10", "(c) y > P90", "(c) trazo discontinuo = lr 1e-3"]
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0), fontsize=6.3)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    W.guardar(fig, "Fig11_calibracion_TFT", s,
              "Evaluación probabilística del TFT en la prueba corregida: (a) cobertura empírica del intervalo "
              "P10–P90 (nominal 0.80); (b) ancho medio del intervalo; (c) fracción de observaciones por debajo de P10 "
              "y por encima de P90 (nominal 0.10 cada una).")


def fig12_curvas(W: Escritor, hist: pd.DataFrame, metas: pd.DataFrame):
    fig, axs = plt.subplots(1, 2, figsize=(ANCHO2, 60 * MM))
    grupos = (("LSTM", ["LSTM"], "Pérdida MSE (anomalía estandarizada)"),
              ("TFT", [m for m in ("TFT", "TFT_sens_lr") if m in set(hist["modelo"])], "Pérdida cuantílica media"))
    for ax, (tit, mods, ylab) in zip(axs, grupos):
        for m in mods:
            s = hist[hist["modelo"] == m]
            nombre, col, mk, ls = ESTILO[m]
            ax.plot(s["epoca"], s["perdida_ent"], color=col, ls=ls, lw=0.9, alpha=0.45, label=f"{nombre} · entrenamiento")
            ax.plot(s["epoca"], s["perdida_val"], color=col, ls=ls, lw=1.4, marker=mk, markersize=3,
                    label=f"{nombre} · validación 2024")
            e = int(metas.set_index("modelo").loc[m, "mejor_epoca"])
            v = float(s.set_index("epoca").loc[e, "perdida_val"])
            ax.scatter([e], [v], s=60, marker="*", color=col, edgecolor="white", lw=0.8, zorder=5)
            ax.annotate(f"época {e}", (e, v), xytext=(0, -13), textcoords="offset points", fontsize=6.3,
                        color=TINTA2, ha="center")
        ax.set_xlabel("Época")
        ax.set_ylabel(ylab)
        ax.set_title(tit + " (★ = época elegida en validación)", fontsize=7.5)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=6, ncol=2)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    letra(axs[0], "a")
    letra(axs[1], "b")
    W.guardar(fig, "Fig12_curvas_de_entrenamiento", hist,
              "Curvas de aprendizaje: pérdida de entrenamiento (trazo tenue) y de validación 2024 (trazo pleno). La "
              "época se selecciona por la mínima pérdida de validación; 2025 no interviene. Con la tasa de "
              "aprendizaje del manuscrito (1.1e-5) el TFT apenas se desplaza de su inicialización.")


def fig13_interpretabilidad(W: Escritor, imp: Optional[pd.DataFrame], vsn: Optional[pd.DataFrame],
                            atn: Optional[pd.DataFrame], tft_ref: str):
    fig, axs = plt.subplots(1, 3, figsize=(ANCHO2, 82 * MM), width_ratios=[1.05, 1.05, 1.1])
    datos = []
    if imp is not None:
        top = imp.head(15).iloc[::-1]
        axs[0].barh(range(len(top)), 100 * top["ganancia_rel"], height=0.6, color="#2a78d6")
        axs[0].set_yticks(range(len(top)))
        axs[0].set_yticklabels(top["variable"], fontsize=6.2)
        axs[0].set_xlabel("Ganancia relativa (%)")
        axs[0].grid(axis="y", visible=False)
        datos.append(imp.assign(panel="a_LightGBM_ganancia"))
    axs[0].set_title("LightGBM\nganancia (15 principales)", fontsize=7.5)
    if vsn is not None:
        s = vsn[(vsn["modelo"] == tft_ref)].copy()
        s["etq"] = s["bloque"].map({"codificador": "cod.", "decodificador": "dec."}) + " · " + s["variable"]
        s = s.sort_values(["bloque", "peso_medio"], ascending=[False, True])
        cols = [("#eb6834" if b == "codificador" else "#f5b79d") for b in s["bloque"]]
        axs[1].barh(range(len(s)), s["peso_medio"], height=0.6, color=cols)
        axs[1].set_yticks(range(len(s)))
        axs[1].set_yticklabels(s["etq"], fontsize=6.0)
        axs[1].set_xlabel("Peso medio de selección")
        axs[1].grid(axis="y", visible=False)
        axs[1].legend(handles=[Patch(color="#eb6834", label="codificador (pasado)"),
                               Patch(color="#f5b79d", label="decodificador (futuro conocido)")],
                      loc="upper center", bbox_to_anchor=(0.4, -0.16), fontsize=6)
        datos.append(s.assign(panel="b_TFT_seleccion_variables"))
    axs[1].set_title(f"{etq(tft_ref).replace(' (', chr(10) + '(')}\nselección de variables", fontsize=7.5)
    if atn is not None:
        s = atn[atn["modelo"] == tft_ref].sort_values("rezago_h")
        axs[2].plot(s["rezago_h"], s["atencion_media"], color="#eb6834", lw=1.0)
        for k in range(24, 361, 24):
            axs[2].axvline(k, color=REJILLA, lw=0.5, zorder=0)
        axs[2].set_xlim(1, 360)
        axs[2].set_xticks([24, 72, 168, 240, 360])
        axs[2].set_xlabel("Rezago respecto de t0 (h)")
        axs[2].set_ylabel("Atención media")
        axs[2].grid(axis="x", visible=False)
        datos.append(s.assign(panel="c_TFT_atencion"))
    axs[2].set_title(f"{etq(tft_ref).replace(' (', chr(10) + '(')}\natención sobre las 360 h pasadas", fontsize=7.5)
    for i, ax in enumerate(axs):
        letra(ax, "abc"[i])
    fig.tight_layout()
    W.guardar(fig, "Fig13_interpretabilidad", pd.concat(datos, ignore_index=True) if datos else pd.DataFrame(),
              "Interpretabilidad. (a) Importancia por ganancia de LightGBM (configuración principal). (b) Pesos medios "
              "de las redes de selección de variables del TFT en la prueba corregida: codificador (sólo pasado "
              "observado y conocido) y decodificador (sólo calendario, climatología y h). (c) Atención media de las "
              "720 consultas del decodificador sobre las 360 h del codificador; líneas verticales cada 24 h.")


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
    ax.set_xlabel("MAE de la ventana (°C)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4)
    ax.set_title("MAE por ventana de 720 h en la prueba corregida (unidades apareadas de la Fase 4)")
    W.guardar(fig, "Fig14_MAE_por_ventana", s,
              "MAE de cada una de las 12 ventanas de la prueba corregida. La variabilidad entre ventanas supera a "
              "menudo la diferencia entre modelos, lo que motiva la comparación apareada (Diebold–Mariano, Wilcoxon "
              "y block bootstrap) de la Fase 4.")


# ==============================================================================
# ORQUESTADOR
# ==============================================================================
def generar_todo(raiz: Path, dir_f3: Path, serie, art, manifiestos, cfg) -> List[Path]:
    estilo_base()
    W = Escritor(dir_f3 / "figuras")
    d2 = raiz / "fase2_v01"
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
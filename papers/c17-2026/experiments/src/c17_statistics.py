# -*- coding: utf-8 -*-
"""
Step 04_statistics of the c17-2026 pipeline (was `c17_fase4_v01.py`).
Verbatim methodology and Spanish identifiers; the only changes are the module
name, the output root taken from `--salida`, the figure module name, and
`#PROG` progress emission.

==============================================================================
C17-2026 · Ruta C (Evaluación Corregida) · FASE 4
Evaluación estadística, block bootstrap pareado y tablas reproducibles
==============================================================================
Entradas: salidas de las fases 1-3 en la misma carpeta (--salida):
  03_deep_models/predicciones_combinadas_fases2_3.(parquet|csv.gz)   ← todas las predicciones
  01_integrity/artefactos_entrenamiento.json                       ← escala MASE
  03_deep_models/metricas_puntuales_todas.csv                      ← control de consistencia
y el CSV del IGP (para reconstruir y verificar los artefactos con la Fase 1).

Especificación estadística (fijada antes de mirar resultados de esta fase)
------------------------------------------------------------------------
Pérdida pareada  d = |e_A| − |e_B|  (A = LightGBM, B = TFT en la comparación
principal; d < 0 ⇒ A tiene menor error).

Unidad de inferencia: el ORIGEN de pronóstico. Las 720 pérdidas horarias de una
ventana provienen del mismo origen y están correlacionadas a lo largo de todo el
horizonte; los 12 orígenes están separados 30 días y sus ventanas no se solapan.
  · DM-HLN por ventanas (principal): d̄_k = media de d en la ventana k;
    DM = d̄ / sqrt(γ̂0 / K) con la corrección de Harvey, Leybourne y Newbold
    (1997) para h = 1 y referencia t_{K−1}. Con h = 1 coincide exactamente con
    la prueba t de una muestra sobre los K = 12 valores d̄_k.
  · Wilcoxon de rangos con signo, exacta, sobre los mismos 12 d̄_k (no sobre
    las 8640 horas, que no son independientes).
  · Efecto mínimo detectable con potencia 0.80 (α = 0.05, bilateral).
Sensibilidad: DM horario con varianza HAC (Bartlett) cuyas autocovarianzas se
calculan sólo dentro de cada ventana, para anchos de banda L = 0…719 h; se
reportan L = 0, Newey–West automático, 24, 72, 168 y 719 h.

Bootstrap pareado (B = 5000, IC percentil 95 %), siempre sobre d (pareado):
  · MBB dentro de ventanas: bloques móviles de L ∈ {24, 72, 168} h que nunca
    cruzan la frontera de una ventana; cada réplica reconstruye las 12 ventanas
    con bloques de la propia ventana. Condiciona en los 12 orígenes observados.
  · Bootstrap por ventanas (clúster): remuestrea los 12 orígenes con
    reemplazo; incorpora la variabilidad entre orígenes (más conservador).
  · Por tramo de horizonte: clúster siempre; MBB sólo si el tramo mide ≥ 2L.

Familias y multiplicidad:
  principal  : LightGBM vs TFT (manuscrito), prueba corregida, sin ajuste.
  secundaria : LightGBM vs {TFT lr 1e-3, LSTM, XGBoost, CatBoost, RF} y cada
               modelo vs climatología (12 pruebas) → Holm.
  precipitación (P0, P1 vs P2) → Holm.   ablación (7 efectos de Yates) → Holm.
Lectura de resultados: un p ≥ 0.05 se informa como «sin evidencia suficiente de
diferencia»; nunca como equivalencia. Siempre se acompaña del IC de ΔMAE.
==============================================================================
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

import c17_integrity as f1  # noqa: E402
from _progress import prog  # noqa: E402

VERSION = "04_statistics"
PRINCIPAL_A, PRINCIPAL_B = "LightGBM|W1|D1|anom|P2|C0", "TFT"
CLIM = "REF|Climatologia"
ARBOLES = ("XGBoost|W1|D1|anom|P2|C0", "CatBoost|W1|D1|anom|P2|C0", "RandomForest|W1|D1|anom|P2|C0")
NOMBRE = {"LightGBM|W1|D1|anom|P2|C0": "LightGBM", "XGBoost|W1|D1|anom|P2|C0": "XGBoost",
          "CatBoost|W1|D1|anom|P2|C0": "CatBoost", "RandomForest|W1|D1|anom|P2|C0": "Random Forest",
          "LSTM": "LSTM", "TFT": "TFT", "TFT_sens_lr": "TFT (lr 1e-3)", CLIM: "Climatología",
          "REF|Persistencia_diaria": "Persistencia diaria", "LightGBM|W1|D1|anom|P2|C1": "LightGBM C1 (oráculo)",
          "LightGBM|W1|D1|anom|P0|C0": "LightGBM P0", "LightGBM|W1|D1|anom|P1|C0": "LightGBM P1",
          "LightGBM|W1|D1|anom|P2|C0#P2": "LightGBM P2"}


@dataclass(frozen=True)
class ConfigF4:
    B: int = 5000
    bloques: Tuple[int, ...] = (24, 72, 168)
    nivel: float = 0.95
    alfa: float = 0.05
    potencia_mde: float = 0.80
    semilla: int = 42
    lote_bootstrap: int = 500
    sims_tamano_dm: int = 4000


def nombre(m: str) -> str:
    return NOMBRE.get(m, m)


def rng_para(clave: str, semilla: int) -> np.random.Generator:
    """Generador independiente por análisis: el resultado no depende del orden de ejecución."""
    return np.random.default_rng(np.random.SeedSequence([semilla, zlib.crc32(clave.encode())]))


# ==============================================================================
# 1. PANELES DE ERRORES (ventana × horizonte)
# ==============================================================================
@dataclass
class Panel:
    conjunto: str
    origenes: List[pd.Timestamp]
    y: np.ndarray                         # (K, H)
    yhat: Dict[str, np.ndarray]           # modelo → (K, H)
    q: Dict[str, Dict[str, np.ndarray]]   # modelo TFT → {q10, q50, q90}

    def error(self, m: str) -> np.ndarray:
        return self.yhat[m] - self.y


def construir_paneles(pred: pd.DataFrame, H: int) -> Tuple[Dict[str, Panel], Dict[str, object]]:
    paneles, control = {}, {"y_identica_entre_modelos": True, "filas_por_modelo_ok": True}
    for conj, g in pred.groupby("conjunto", sort=False):
        ks = sorted(g["ventana_k"].unique())
        K = len(ks)
        origenes = [pd.Timestamp(g[g["ventana_k"] == k]["origen_t0"].iloc[0]) for k in ks]
        y_ref, yhat, q = None, {}, {}
        for m, gm in g.groupby("modelo", sort=False):
            gm = gm.sort_values(["ventana_k", "h"])
            if len(gm) != K * H:
                control["filas_por_modelo_ok"] = False
                continue
            y = gm["y"].to_numpy(dtype="float64").reshape(K, H)
            if y_ref is None:
                y_ref = y
            elif not np.array_equal(y, y_ref, equal_nan=True):
                control["y_identica_entre_modelos"] = False
            yhat[m] = gm["yhat"].to_numpy(dtype="float64").reshape(K, H)
            if "q10" in gm and gm["q10"].notna().any():
                q[m] = {c: gm[c].to_numpy(dtype="float64").reshape(K, H) for c in ("q10", "q50", "q90")}
        paneles[conj] = Panel(conj, origenes, y_ref, yhat, q)
    return paneles, control


def columnas_tramo(tramo: str, H: int) -> Tuple[int, int]:
    if tramo == "global":
        return 0, H - 1
    a, b = (int(x) for x in tramo.split("-"))
    return a - 1, b - 1


# ==============================================================================
# 2. PRUEBAS
# ==============================================================================
def dm_hln_ventanas(dk: np.ndarray) -> Dict[str, float]:
    """DM con corrección HLN (h = 1) sobre medias por ventana; equivale a t de una muestra."""
    dk = dk[~np.isnan(dk)]
    K = len(dk)
    g0 = np.mean((dk - dk.mean()) ** 2)
    dm = dk.mean() / math.sqrt(g0 / K)
    dm_hln = dm * math.sqrt((K + 1 - 2 * 1 + 1 * 0 / K) / K)
    p = 2 * stats.t.sf(abs(dm_hln), df=K - 1)
    s = dk.std(ddof=1)
    tcrit = stats.t.ppf(0.975, K - 1)
    mde = (tcrit + stats.t.ppf(0.80, K - 1)) * s / math.sqrt(K)
    return {"K": K, "media_ventanas": float(dk.mean()), "DM": float(dm), "DM_HLN": float(dm_hln),
            "p_DM_HLN": float(p), "IC_t_inf": float(dk.mean() - tcrit * s / math.sqrt(K)),
            "IC_t_sup": float(dk.mean() + tcrit * s / math.sqrt(K)), "MDE_80": float(mde)}


def wilcoxon_ventanas(dk: np.ndarray) -> Dict[str, float]:
    dk = dk[~np.isnan(dk)]
    r = stats.wilcoxon(dk, alternative="two-sided", method="exact", zero_method="wilcox")
    return {"W": float(r.statistic), "p_Wilcoxon": float(r.pvalue),
            "n_ventanas_A_mejor": int((dk < 0).sum()), "n_ventanas_B_mejor": int((dk > 0).sum())}


def autocov_dentro(D: np.ndarray, media: float) -> Tuple[np.ndarray, int]:
    """Σ_k Σ_t x_{k,t} x_{k,t+j} para j = 0..H-1, sin cruzar ventanas (x = d - media, NaN → 0)."""
    X = np.where(np.isnan(D), 0.0, D - media)
    K, n = X.shape
    F = np.fft.rfft(X, n=2 * n, axis=1)
    G = np.fft.irfft(F * np.conj(F), n=2 * n, axis=1)[:, :n].sum(axis=0)
    return G, int((~np.isnan(D)).sum())


def dm_hac_curva(D: np.ndarray) -> pd.DataFrame:
    media = float(np.nanmean(D))
    G, N = autocov_dentro(D, media)
    n = D.shape[1]
    filas = []
    for L in range(0, n):
        j = np.arange(1, L + 1)
        v = (G[0] + 2 * np.sum((1 - j / (L + 1)) * G[1:L + 1])) / N ** 2
        z = media / math.sqrt(v) if v > 0 else np.nan
        filas.append({"L": L, "z_DM_HAC": z, "p": 2 * stats.norm.sf(abs(z)) if np.isfinite(z) else np.nan})
    return pd.DataFrame(filas)


def bootstrap_cluster(SA: np.ndarray, SB: np.ndarray, N: np.ndarray, rng, B: int) -> Dict[str, np.ndarray]:
    """Remuestreo de ventanas con reemplazo usando sumas por ventana (exacto y vectorizado)."""
    K = len(N)
    C = rng.multinomial(K, np.full(K, 1 / K), size=B).astype("float64")
    n = C @ N
    mA, mB = (C @ SA) / n, (C @ SB) / n
    return {"dMAE": mA - mB, "ratio": mA / mB}


def bootstrap_mbb(A: np.ndarray, Bm: np.ndarray, L: int, rng, B: int, lote: int,
                  verificar: Optional[Dict[str, bool]] = None) -> Dict[str, np.ndarray]:
    """MBB pareado dentro de cada ventana: bloques de L horas que no cruzan fronteras."""
    K, n = A.shape
    nb = math.ceil(n / L)
    filas = np.arange(K)[None, :, None]
    dm, rt = np.empty(B), np.empty(B)
    n_lotes = math.ceil(B / lote)
    for j, i0 in enumerate(range(0, B, lote), 1):
        prog("bootstrap", j, n_lotes, f"MBB L={L}")
        b = min(lote, B - i0)
        ini = rng.integers(0, n - L + 1, size=(b, K, nb))
        idx = (ini[..., None] + np.arange(L)).reshape(b, K, nb * L)[:, :, :n]
        if verificar is not None:
            bloques_ok = bool(idx.min() >= 0 and idx.max() <= n - 1)
            contiguos = bool(np.all(np.diff(idx.reshape(b, K, -1)[:, :, :L], axis=2) == 1))
            verificar["dentro_de_ventana"] = verificar.get("dentro_de_ventana", True) and bloques_ok and contiguos
        a, bb = A[filas, idx], Bm[filas, idx]
        ok = ~(np.isnan(a) | np.isnan(bb))
        cnt = ok.sum(axis=(1, 2))
        sa = np.where(ok, a, 0.0).sum(axis=(1, 2)) / cnt
        sb = np.where(ok, bb, 0.0).sum(axis=(1, 2)) / cnt
        dm[i0:i0 + b], rt[i0:i0 + b] = sa - sb, sa / sb
    return {"dMAE": dm, "ratio": rt}


def ic(x: np.ndarray, nivel: float) -> Tuple[float, float]:
    a = (1 - nivel) / 2
    return float(np.quantile(x, a)), float(np.quantile(x, 1 - a))


def holm(p: Sequence[float]) -> np.ndarray:
    p = np.asarray(p, dtype="float64")
    m = len(p)
    orden = np.argsort(p)
    aj = np.empty(m)
    acum = 0.0
    for r, i in enumerate(orden):
        acum = max(acum, (m - r) * p[i])
        aj[i] = min(1.0, acum)
    return aj


def comparar(panel: Panel, a: str, b: str, tramo: str, c4: ConfigF4, clave: str,
             mbb: bool = True, verificar: Optional[Dict[str, bool]] = None) -> Dict[str, object]:
    h0, h1 = columnas_tramo(tramo, panel.y.shape[1])
    A = np.abs(panel.error(a))[:, h0:h1 + 1]
    Bm = np.abs(panel.error(b))[:, h0:h1 + 1]
    ok = ~(np.isnan(A) | np.isnan(Bm))
    A, Bm = np.where(ok, A, np.nan), np.where(ok, Bm, np.nan)
    D = A - Bm
    mae_a, mae_b = float(np.nanmean(A)), float(np.nanmean(Bm))
    dk = np.nanmean(D, axis=1)
    r = {"conjunto": panel.conjunto, "tramo": tramo, "A": a, "B": b, "A_nombre": nombre(a), "B_nombre": nombre(b),
         "n_horas": int(ok.sum()), "MAE_A": mae_a, "MAE_B": mae_b, "dMAE": mae_a - mae_b,
         "dMAE_pct": 100 * (mae_a - mae_b) / mae_b}
    r.update(dm_hln_ventanas(dk))
    r.update(wilcoxon_ventanas(dk))
    SA, SB, N = np.nansum(A, axis=1), np.nansum(Bm, axis=1), ok.sum(axis=1).astype("float64")
    bc = bootstrap_cluster(SA, SB, N, rng_para(clave + "|cluster", c4.semilla), c4.B)
    r["IC_cluster_inf"], r["IC_cluster_sup"] = ic(bc["dMAE"], c4.nivel)
    r["IC_ratio_cluster_inf"], r["IC_ratio_cluster_sup"] = ic(bc["ratio"], c4.nivel)
    r["IC_cluster_excluye_0"] = not (r["IC_cluster_inf"] <= 0 <= r["IC_cluster_sup"])
    n = h1 - h0 + 1
    for L in c4.bloques:
        if mbb and n >= 2 * L:
            bm = bootstrap_mbb(A, Bm, L, rng_para(f"{clave}|mbb{L}", c4.semilla), c4.B, c4.lote_bootstrap, verificar)
            r[f"IC_MBB{L}_inf"], r[f"IC_MBB{L}_sup"] = ic(bm["dMAE"], c4.nivel)
            r[f"IC_MBB{L}_excluye_0"] = not (r[f"IC_MBB{L}_inf"] <= 0 <= r[f"IC_MBB{L}_sup"])
        else:
            r[f"IC_MBB{L}_inf"] = r[f"IC_MBB{L}_sup"] = np.nan
            r[f"IC_MBB{L}_excluye_0"] = None
    return r


def interpretar(r: Dict[str, object], p_col: str, alfa: float) -> str:
    p = r[p_col]
    lo, hi = r["IC_cluster_inf"], r["IC_cluster_sup"]
    if p < alfa:
        mejor = r["A_nombre"] if r["dMAE"] < 0 else r["B_nombre"]
        return (f"Diferencia significativa: {mejor} tiene menor MAE (ΔMAE = {r['dMAE']:+.4f} °C; "
                f"IC95 por ventanas [{lo:+.4f}, {hi:+.4f}] °C).")
    return (f"Sin evidencia suficiente de diferencia (p = {p:.3f}). No implica equivalencia: el IC95 por "
            f"ventanas [{lo:+.4f}, {hi:+.4f}] °C es compatible con diferencias de hasta "
            f"{max(abs(lo), abs(hi)):.3f} °C; efecto mínimo detectable (potencia 0.80) ≈ {r['MDE_80']:.3f} °C.")


# ==============================================================================
# 3. MÉTRICAS CON IC (bootstrap por ventanas)
# ==============================================================================
def metricas_con_ic(panel: Panel, modelos: Sequence[str], escala: float, tramos: Sequence[str],
                    c4: ConfigF4) -> pd.DataFrame:
    filas = []
    K = panel.y.shape[0]
    for m in modelos:
        if m not in panel.yhat:
            continue
        for tramo in tramos:
            h0, h1 = columnas_tramo(tramo, panel.y.shape[1])
            e = panel.error(m)[:, h0:h1 + 1]
            ok = ~np.isnan(e)
            N = ok.sum(1).astype("float64")
            sabs, scuad, s = (np.nansum(np.abs(e), 1), np.nansum(e ** 2, 1), np.nansum(e, 1))
            C = rng_para(f"met|{panel.conjunto}|{m}|{tramo}", c4.semilla).multinomial(
                K, np.full(K, 1 / K), size=c4.B).astype("float64")
            n = C @ N
            boot = {"MAE": (C @ sabs) / n, "RMSE": np.sqrt((C @ scuad) / n), "MBE": (C @ s) / n}
            boot["MASE"] = boot["MAE"] / escala
            pt = {"MAE": sabs.sum() / N.sum(), "RMSE": math.sqrt(scuad.sum() / N.sum()), "MBE": s.sum() / N.sum()}
            pt["MASE"] = pt["MAE"] / escala
            fila = {"conjunto": panel.conjunto, "modelo": m, "modelo_nombre": nombre(m), "tramo": tramo,
                    "n": int(N.sum())}
            for k, v in pt.items():
                fila[k] = v
                fila[f"{k}_IC_inf"], fila[f"{k}_IC_sup"] = ic(boot[k], c4.nivel)
            filas.append(fila)
    return pd.DataFrame(filas)


def probabilisticas_con_ic(panel: Panel, tramos: Sequence[str], c4: ConfigF4,
                           cuantiles=(0.1, 0.5, 0.9)) -> pd.DataFrame:
    filas = []
    K = panel.y.shape[0]
    for m, q in panel.q.items():
        for tramo in tramos:
            h0, h1 = columnas_tramo(tramo, panel.y.shape[1])
            y = panel.y[:, h0:h1 + 1]
            Q = {c: q[c][:, h0:h1 + 1] for c in q}
            ok = ~np.isnan(y)
            N = ok.sum(1).astype("float64")
            sumas = {"PICP": np.nansum(np.where(ok, (y >= Q["q10"]) & (y <= Q["q90"]), np.nan), 1),
                     "MPIW": np.nansum(np.where(ok, Q["q90"] - Q["q10"], np.nan), 1),
                     "frac_bajo_P10": np.nansum(np.where(ok, y < Q["q10"], np.nan), 1),
                     "frac_sobre_P90": np.nansum(np.where(ok, y > Q["q90"], np.nan), 1)}
            for qq, c in zip(cuantiles, ("q10", "q50", "q90")):
                e = y - Q[c]
                sumas[f"QL_{c}"] = np.nansum(np.maximum(qq * e, (qq - 1) * e), 1)
            C = rng_para(f"prob|{panel.conjunto}|{m}|{tramo}", c4.semilla).multinomial(
                K, np.full(K, 1 / K), size=c4.B).astype("float64")
            n = C @ N
            fila = {"conjunto": panel.conjunto, "modelo": m, "modelo_nombre": nombre(m), "tramo": tramo,
                    "n": int(N.sum()), "nominal_PICP": cuantiles[2] - cuantiles[0]}
            boot_ql = 0
            for k, s in sumas.items():
                fila[k] = float(s.sum() / N.sum())
                bk = (C @ s) / n
                fila[f"{k}_IC_inf"], fila[f"{k}_IC_sup"] = ic(bk, c4.nivel)
                if k.startswith("QL_"):
                    boot_ql = boot_ql + bk / 3
            fila["QL_media"] = float(np.mean([fila["QL_q10"], fila["QL_q50"], fila["QL_q90"]]))
            fila["QL_media_IC_inf"], fila["QL_media_IC_sup"] = ic(boot_ql, c4.nivel)
            fila["nominal_dentro_IC"] = bool(fila["PICP_IC_inf"] <= fila["nominal_PICP"] <= fila["PICP_IC_sup"])
            filas.append(fila)
    return pd.DataFrame(filas)


def efectos_ablacion(panel: Panel, tramos: Sequence[str], c4: ConfigF4) -> pd.DataFrame:
    """Efectos de Yates del 2^3 con IC por ventanas y prueba t (HLN) por ventanas."""
    ids = {}
    for w in (0, 1):
        for d in (0, 1):
            for o in ("abs", "anom"):
                m = f"LightGBM|W{w}|D{d}|{o}|P2|C0"
                if m in panel.yhat:
                    ids[m] = (2 * w - 1, 2 * d - 1, 1 if o == "anom" else -1)
    if len(ids) != 8:
        return pd.DataFrame()
    contrastes = {"A_viento": (1, 0, 0), "B_Tdep": (0, 1, 0), "C_anomalia": (0, 0, 1), "AB": (1, 1, 0),
                  "AC": (1, 0, 1), "BC": (0, 1, 1), "ABC": (1, 1, 1)}
    K = panel.y.shape[0]
    filas = []
    for tramo in tramos:
        h0, h1 = columnas_tramo(tramo, panel.y.shape[1])
        S, Nn = {}, {}
        ok_comun = np.ones((K, h1 - h0 + 1), bool)
        for m in ids:
            ok_comun &= ~np.isnan(panel.error(m)[:, h0:h1 + 1])
        for m in ids:
            ae = np.where(ok_comun, np.abs(panel.error(m)[:, h0:h1 + 1]), 0.0)
            S[m], Nn[m] = ae.sum(1), ok_comun.sum(1).astype("float64")
        C = rng_para(f"abl|{panel.conjunto}|{tramo}", c4.semilla).multinomial(K, np.full(K, 1 / K),
                                                                            size=c4.B).astype("float64")
        for nombre_e, usa in contrastes.items():
            signo = {m: np.prod([s[i] for i in range(3) if usa[i]]) for m, s in ids.items()}
            pt = sum(signo[m] * S[m].sum() / Nn[m].sum() for m in ids) / 4
            bt = sum(signo[m] * (C @ S[m]) / (C @ Nn[m]) for m in ids) / 4
            ek = sum(signo[m] * S[m] / Nn[m] for m in ids) / 4
            fila = {"conjunto": panel.conjunto, "tramo": tramo, "efecto": nombre_e, "estimacion": float(pt)}
            fila["IC_inf"], fila["IC_sup"] = ic(bt, c4.nivel)
            dm = dm_hln_ventanas(ek)
            fila.update({"t_HLN": dm["DM_HLN"], "p_HLN": dm["p_DM_HLN"], "MDE_80": dm["MDE_80"]})
            filas.append(fila)
    return pd.DataFrame(filas)


# ==============================================================================
# 4. EXPORTACIÓN DE TABLAS (CSV + LaTeX booktabs)
# ==============================================================================
def _tex(s: object) -> str:
    t = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("Δ", r"$\Delta$"), ("≥", r"$\geq$"), ("≤", r"$\leq$"), ("×", r"$\times$"), ("°C", r"\textdegree{}C"),
                 ("−", "--"), ("–", "--"), ("<", "$<$"), (">", "$>$"), ("|", "$|$"), ("→", r"$\rightarrow$"),
                 ("←", r"$\leftarrow$")):
        t = t.replace(a, b)
    return t


def tabla_latex(df: pd.DataFrame, ruta: Path, titulo: str, etiqueta: str, alineacion: Optional[str] = None,
                nota: str = "") -> Path:
    al = alineacion or ("l" + "r" * (df.shape[1] - 1))
    lineas = [r"% Generated by src/c17_statistics.py — requires \usepackage{booktabs}",
              r"\begin{table}[htbp]", r"\centering", r"\footnotesize", rf"\caption{{{_tex(titulo)}}}",
              rf"\label{{{etiqueta}}}", rf"\begin{{tabular}}{{{al}}}", r"\toprule",
              " & ".join(_tex(c) for c in df.columns) + r" \\", r"\midrule"]
    for _, fila in df.iterrows():
        lineas.append(" & ".join(_tex(v) for v in fila.values) + r" \\")
    lineas += [r"\bottomrule", r"\end{tabular}"]
    if nota:
        lineas.append(rf"\par\smallskip\parbox{{\linewidth}}{{\scriptsize {_tex(nota)}}}")
    lineas.append(r"\end{table}")
    ruta.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    return ruta


def fmt_ic(v, lo, hi, dec=3) -> str:
    return f"{v:.{dec}f} [{lo:.{dec}f}, {hi:.{dec}f}]"


def fmt_p(p) -> str:
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "—"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


# ==============================================================================
# 5. PRINCIPAL
# ==============================================================================
def _leer_largo(base: Path) -> pd.DataFrame:
    for ext in (".parquet", ".csv.gz"):
        p = base.with_name(base.name + ext)
        if p.is_file():
            d = pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p, float_precision="round_trip")
            d["origen_t0"] = pd.to_datetime(d["origen_t0"])
            d["fecha_valida"] = pd.to_datetime(d["fecha_valida"])
            return d
    raise FileNotFoundError(f"No se encontró {base}.parquet|.csv.gz: ejecuta antes la Fase 3")


class Registro(f1.RegistroTests):
    def omitir(self, codigo, nombre_t, detalle):
        self.resultados.append({"codigo": codigo, "test": nombre_t, "estado": "OMITIDO", "detalle": detalle})
        print(f"  [OMITIDO] {codigo} {nombre_t} · {detalle}")

    @property
    def todos_pasan(self):
        return all(r["estado"] in ("PASA", "OMITIDO") for r in self.resultados)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="C17-2026 Ruta C · Fase 4")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--salida", default="outputs/steps")
    ap.add_argument("--B", type=int, default=None, help="réplicas bootstrap (por defecto 5000)")
    ap.add_argument("--sin_figuras", action="store_true")
    args, _ = ap.parse_known_args(argv)
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    f1.T_INICIO_GLOBAL = time.perf_counter()
    cfg = f1.Config()
    c4 = ConfigF4(B=args.B) if args.B else ConfigF4()
    crono, reg = f1.Cronometro(), Registro()
    raiz = Path(args.salida)
    out = raiz / VERSION  # one folder per step: smoke and full share it
    (out / "tables").mkdir(parents=True, exist_ok=True)
    H = cfg.horizonte
    tramos = ["global"] + [f"{a:03d}-{b:03d}" for a, b in cfg.tramos_horizonte]
    print("=" * 78 + f"\nC17-2026 · Ruta C · {VERSION} · B = {c4.B} · bloques {c4.bloques}\n" + "=" * 78)

    with crono.etapa("0. Entradas y consistencia con las fases 1-3"):
        f1.fijar_semilla(c4.semilla)
        pred = _leer_largo(raiz / "03_deep_models" / "predicciones_combinadas_fases2_3")
        art_json = json.loads((raiz / f1.VERSION / "artefactos_entrenamiento.json").read_text(encoding="utf-8"))
        escala = float(art_json["escala_mase"]["m24"])
        try:
            ruta_csv = f1.localizar_csv(args.csv)
            serie, _ = f1.preparar_serie(f1.leer_csv(ruta_csv), cfg)
            art = f1.ajustar_artefactos_entrenamiento(serie, cfg)
            reg.check("F4-T00", "Artefactos reconstruidos desde el CSV idénticos a los de la Fase 1",
                      f1.sha256_artefactos(art) == art_json["sha256_artefactos"], f"escala MASE {escala:.6f} °C")
        except FileNotFoundError:
            reg.omitir("F4-T00", "Artefactos idénticos a la Fase 1", "CSV no disponible; se usa la escala del JSON")
        paneles, control = construir_paneles(pred, H)
        modelos = sorted(set(pred["modelo"]))
        reg.check("F4-T01", "Paneles completos (12 × 720 por modelo y conjunto) con el mismo objetivo y para todos "
                  "los modelos", control["y_identica_entre_modelos"] and control["filas_por_modelo_ok"]
                  and all(len(p.yhat) == len(modelos) and p.y.shape == (12, H) for p in paneles.values()),
                  f"{len(modelos)} modelos × {len(paneles)} conjuntos")
        met3 = pd.read_csv(raiz / "03_deep_models" / "metricas_puntuales_todas.csv")

    with crono.etapa("1. Métricas puntuales y probabilísticas con IC95 (bootstrap por ventanas)"):
        orden_mod = [CLIM, "REF|Persistencia_diaria", PRINCIPAL_A, *ARBOLES, "LSTM", "TFT", "TFT_sens_lr",
                     "LightGBM|W1|D1|anom|P2|C1"]
        met = pd.concat([metricas_con_ic(p, orden_mod, escala, tramos, c4) for p in paneles.values()],
                        ignore_index=True)
        chk = met.merge(met3, on=["modelo", "conjunto", "tramo"], suffixes=("", "_f3"))
        ok = all(np.allclose(chk[c], chk[f"{c}_f3"], rtol=1e-12, atol=1e-12) for c in ("MAE", "RMSE", "MBE", "MASE"))
        reg.check("F4-T02", "Métricas puntuales recalculadas = Fase 3 (tolerancia 1e-12)", ok and len(chk) == len(met),
                  f"{len(chk)} filas comparadas")
        prob = pd.concat([probabilisticas_con_ic(p, tramos, c4) for p in paneles.values()], ignore_index=True)

    with crono.etapa("2. Validación de las pruebas (tamaño, Wilcoxon, Holm, bootstrap reproducible)"):
        rng = rng_para("simulacion_tamano", c4.semilla)
        rech = 0
        for _ in range(c4.sims_tamano_dm):
            rech += dm_hln_ventanas(rng.standard_normal(12))["p_DM_HLN"] < 0.05
        tam = rech / c4.sims_tamano_dm
        reg.check("F4-T03", "Tamaño empírico del DM-HLN (K = 12, H0 cierta) ≈ 0.05",
                  0.04 <= tam <= 0.06, f"{tam:.4f} en {c4.sims_tamano_dm} simulaciones")
        x = rng.standard_normal(12)
        t_ref = stats.ttest_1samp(x, 0.0)
        reg.check("F4-T04", "DM-HLN (h = 1) = prueba t de una muestra; Holm verificado con un caso conocido",
                  np.isclose(dm_hln_ventanas(x)["p_DM_HLN"], t_ref.pvalue, rtol=1e-12)
                  and np.allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02]))

    with crono.etapa("3. Comparación principal LightGBM vs TFT (Obs. 3 y 4)"):
        verif: Dict[str, bool] = {}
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
        reg.check("F4-T05", "Bloques del MBB contiguos y siempre dentro de su ventana (ninguno cruza fronteras)",
                  bool(verif.get("dentro_de_ventana", False)))
        r0 = comparar(paneles["prueba_corregido"], PRINCIPAL_A, "TFT", "global", c4,
                      "princ|prueba_corregido|TFT|global", True)
        reg.check("F4-T06", "Bootstrap reproducible: repetir con la misma semilla da IC idénticos",
                  all(r0[k] == comp_p[(comp_p.conjunto == "prueba_corregido") & (comp_p.B == "TFT")
                                      & (comp_p.tramo == "global")].iloc[0][k]
                      for k in ("IC_cluster_inf", "IC_MBB24_inf", "IC_MBB168_sup")))
        D = (np.abs(paneles["prueba_corregido"].error(PRINCIPAL_A)) - np.abs(paneles["prueba_corregido"].error("TFT")))
        curva = dm_hac_curva(D).assign(B="TFT")
        if "TFT_sens_lr" in paneles["prueba_corregido"].yhat:
            D2 = (np.abs(paneles["prueba_corregido"].error(PRINCIPAL_A))
                  - np.abs(paneles["prueba_corregido"].error("TFT_sens_lr")))
            curva = pd.concat([curva, dm_hac_curva(D2).assign(B="TFT_sens_lr")], ignore_index=True)
        N = int((~np.isnan(D)).sum())
        L_nw = int(math.floor(4 * (N / 100) ** (2 / 9)))
        sel = curva[curva["L"].isin([0, L_nw, 24, 72, 168, H - 1])].copy()
        sel["etiqueta_L"] = sel["L"].map(lambda L: "Newey–West automático" if L == L_nw else f"L = {L} h")
        g = comp_p[(comp_p.conjunto == "prueba_corregido") & (comp_p.tramo == "global") & (comp_p.B == "TFT")].iloc[0]
        print(f"  ΔMAE = {g.dMAE:+.4f} °C · DM-HLN t = {g.DM_HLN:.3f} (p = {g.p_DM_HLN:.4f}) · "
              f"Wilcoxon p = {g.p_Wilcoxon:.4f} · IC clúster [{g.IC_cluster_inf:+.4f}, {g.IC_cluster_sup:+.4f}]")
        for L in c4.bloques:
            print(f"    MBB L={L}: [{g[f'IC_MBB{L}_inf']:+.4f}, {g[f'IC_MBB{L}_sup']:+.4f}]")
        print("  " + g.interpretacion)

    with crono.etapa("4. Comparaciones secundarias (Holm)"):
        pc = paneles["prueba_corregido"]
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
        for (conj, tramo), idx in sec.groupby(["conjunto", "tramo"]).groups.items():
            sec.loc[idx, "p_Holm"] = holm(sec.loc[idx, "p_DM_HLN"].to_numpy())
        sec["inferencia"] = np.where((sec["conjunto"] == "prueba_corregido") & (sec["tramo"] == "global"),
                                     "confirmatoria (Holm, 12 pruebas)", "descriptiva")
        sec["interpretacion"] = [interpretar(r, "p_Holm", c4.alfa) for r in sec.to_dict("records")]

    with crono.etapa("5. Precipitación (Obs. 6) y ablación (Obs. 7) con IC"):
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
        abl = pd.concat([efectos_ablacion(p, tramos, c4) for p in paneles.values()], ignore_index=True)
        if not abl.empty:
            abl["p_Holm"] = np.nan
            for _, idx in abl.groupby(["conjunto", "tramo"]).groups.items():
                abl.loc[idx, "p_Holm"] = holm(abl.loc[idx, "p_HLN"].to_numpy())

    with crono.etapa("6. Tablas reproducibles (CSV + LaTeX)"):
        T = out / "tables"
        tabs: Dict[str, pd.DataFrame] = {}
        # T1 métricas puntuales con IC, prueba corregida
        m1 = met[met.conjunto == "prueba_corregido"].copy()
        t1 = m1.pivot_table(index="modelo_nombre", columns="tramo", values="MAE", aggfunc="first")
        t1_txt = pd.DataFrame(index=t1.index)
        for tr in tramos:
            s = m1[m1.tramo == tr].set_index("modelo_nombre")
            t1_txt[f"MAE {tr if tr != 'global' else 'global'}"] = [fmt_ic(s.loc[i, "MAE"], s.loc[i, "MAE_IC_inf"],
                                                                         s.loc[i, "MAE_IC_sup"]) for i in t1.index]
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
                    "l" + "c" * 6, "IC95 percentil, B = 5000, remuestreo de los 12 orígenes. Tramos en horas de anticipación.")
        tabla_latex(t1_txt[["Modelo", "RMSE", "MBE", "MASE"]], T / "T1b_RMSE_MBE_MASE.tex",
                    "RMSE, MBE (°C) y MASE globales, prueba 2025 (calendario corregido)", "tab:metricas_globales",
                    nota=f"MASE: MAE dividido por el MAE in-sample del pronóstico ingenuo estacional (m = 24) en "
                         f"entrenamiento ({escala:.4f} °C).")
        # T2 probabilísticas
        tabs["T2_TFT_probabilistic_CI"] = prob
        p2 = prob[(prob.conjunto == "prueba_corregido")].copy()
        t2 = pd.DataFrame({"Modelo": p2["modelo_nombre"], "Tramo": p2["tramo"],
                           "PICP (nominal 0.80)": [fmt_ic(a, b, c) for a, b, c in zip(p2.PICP, p2.PICP_IC_inf, p2.PICP_IC_sup)],
                           "MPIW (°C)": [fmt_ic(a, b, c, 2) for a, b, c in zip(p2.MPIW, p2.MPIW_IC_inf, p2.MPIW_IC_sup)],
                           "y < P10": [f"{v:.3f}" for v in p2.frac_bajo_P10],
                           "y > P90": [f"{v:.3f}" for v in p2.frac_sobre_P90],
                           "QL media": [fmt_ic(a, b, c) for a, b, c in zip(p2.QL_media, p2.QL_media_IC_inf, p2.QL_media_IC_sup)]})
        tabla_latex(t2, T / "T2_TFT_probabilistic.tex", "Evaluación probabilística del TFT por tramo de horizonte "
                    "(prueba corregida)", "tab:tft_prob", "llccccc",
                    "PICP: cobertura empírica del intervalo P10–P90; MPIW: ancho medio; QL: pérdida cuantílica media de "
                    "P10, P50 y P90. IC95 por bootstrap de ventanas.")
        # T3 principal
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
        t3 = pd.DataFrame(filas3)
        tabla_latex(t3, T / "T3_LightGBM_vs_TFT.tex", "Comparación pareada LightGBM vs TFT, prueba 2025 (calendario "
                    "corregido), pérdida d = |e_LightGBM| − |e_TFT|", "tab:lgbm_tft", "lllll",
                    "d < 0 favorece a LightGBM. Unidad de inferencia: el origen (12 ventanas independientes de 720 h). "
                    "Bootstrap pareado con B = 5000 e IC percentil; los bloques del MBB no cruzan ventanas. Un p ≥ 0.05 "
                    "no implica equivalencia.")
        # T3b por tramo
        tp = comp_p[(comp_p.conjunto == "prueba_corregido")]
        t3b = pd.DataFrame({"Comparación": "LightGBM − " + tp.B_nombre, "Tramo": tp.tramo,
                            "ΔMAE (°C)": tp.dMAE.map(lambda v: f"{v:+.4f}"),
                            "IC95 ventanas": [f"[{a:+.3f}, {b:+.3f}]" for a, b in zip(tp.IC_cluster_inf, tp.IC_cluster_sup)],
                            "t (DM-HLN)": tp.DM_HLN.map(lambda v: f"{v:.2f}"), "p DM": tp.p_DM_HLN.map(fmt_p),
                            "p Wilcoxon": tp.p_Wilcoxon.map(fmt_p)})
        tabla_latex(t3b, T / "T3b_LightGBM_vs_TFT_by_band.tex", "Comparación LightGBM vs TFT por tramo de horizonte",
                    "tab:lgbm_tft_tramos", "llrcccc", "Análisis por tramo descriptivo (sin ajuste por multiplicidad).")
        # T4 secundarias
        tabs["T4_secondary_comparisons"] = sec
        s4 = sec[(sec.conjunto == "prueba_corregido") & (sec.tramo == "global")]
        t4 = pd.DataFrame({"Comparación (A − B)": s4.A_nombre + " − " + s4.B_nombre,
                           "ΔMAE (°C)": s4.dMAE.map(lambda v: f"{v:+.4f}"),
                           "IC95 ventanas": [f"[{a:+.3f}, {b:+.3f}]" for a, b in zip(s4.IC_cluster_inf, s4.IC_cluster_sup)],
                           "t (DM-HLN)": s4.DM_HLN.map(lambda v: f"{v:.2f}"), "p": s4.p_DM_HLN.map(fmt_p),
                           "p Holm": s4.p_Holm.map(fmt_p), "p Wilcoxon": s4.p_Wilcoxon.map(fmt_p)})
        tabla_latex(t4, T / "T4_secondary_comparisons.tex", "Comparaciones secundarias, prueba 2025 (corregido), "
                    "MAE global", "tab:secundarias", "lrccccc", "Holm sobre las 12 pruebas DM-HLN de la familia.")
        # T5 ablación
        tabs["T5_ablation_effects_CI"] = abl
        if not abl.empty:
            a5 = abl[(abl.conjunto == "prueba_corregido") & (abl.tramo == "global")]
            t5 = pd.DataFrame({"Efecto": a5.efecto, "Estimación (°C)": a5.estimacion.map(lambda v: f"{v:+.4f}"),
                               "IC95 ventanas": [f"[{a:+.4f}, {b:+.4f}]" for a, b in zip(a5.IC_inf, a5.IC_sup)],
                               "t (HLN)": a5.t_HLN.map(lambda v: f"{v:.2f}"), "p": a5.p_HLN.map(fmt_p),
                               "p Holm": a5.p_Holm.map(fmt_p), "MDE80 (°C)": a5.MDE_80.map(lambda v: f"{v:.4f}")})
            tabla_latex(t5, T / "T5_ablation_effects.tex", "Efectos factoriales de la ablación 2×2×2 en LightGBM "
                        "(MAE global, prueba corregida)", "tab:ablacion", "lrccccc",
                        "Efecto = MAE medio con el nivel '+' − MAE medio con el nivel '−' (A: viento, B: T_dep, C: objetivo "
                        "en anomalía). Negativo: el nivel '+' reduce el error.")
        # T6 precipitación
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
        # T7 sensibilidad del DM horario al ancho de banda
        tabs["T7_DM_HAC_bandwidth"] = curva
        t7 = sel.pivot_table(index="etiqueta_L", columns="B", values="z_DM_HAC", aggfunc="first")
        t7 = t7.reset_index().rename(columns={"etiqueta_L": "Ancho de banda"})
        orden_L = ["L = 0 h", "Newey–West automático", "L = 24 h", "L = 72 h", "L = 168 h", f"L = {H - 1} h"]
        t7["_o"] = t7["Ancho de banda"].map({k: i for i, k in enumerate(orden_L)})
        t7 = t7.sort_values("_o").drop(columns="_o")
        for c in t7.columns[1:]:
            t7[c] = t7[c].map(lambda v: f"{v:.2f}")
        tabla_latex(t7, T / "T7_DM_hourly_bandwidth.tex", "DM horario con varianza HAC dentro de ventanas: "
                    "sensibilidad al ancho de banda (estadístico z)", "tab:dm_hac", nota=
                    f"Newey–West automático: L = {L_nw} h. Las autocovarianzas no cruzan ventanas. Con L pequeño el "
                    "estadístico ignora la dependencia de los errores de un mismo origen y sobrestima la significancia.")
        # T8 reconciliación (prueba original)
        rec = met[(met.conjunto == "prueba_original") & (met.tramo == "global")].copy()
        for v in (1.1680, 1.4255, 1.2935):
            rec[f"dif_vs_{v:.4f}"] = rec["MAE"] - v
        tabs["T8_reconciliation"] = rec
        t8 = pd.DataFrame({"Modelo": rec.modelo_nombre,
                           "MAE calendario original (°C)": [fmt_ic(a, b, c) for a, b, c in zip(rec.MAE, rec.MAE_IC_inf, rec.MAE_IC_sup)]})
        tabla_latex(t8, T / "T8_reconciliation.tex", "MAE en la prueba 2025 con el calendario original del "
                    "artículo, frente a las cifras previas (1.1680, 1.4255 y 1.2935 °C)", "tab:reconciliacion", "lc",
                    "LightGBM C1 usa exógenas observadas en la fecha válida: diagnóstico no operativo.")
        archivos = []
        for k, df in tabs.items():
            archivos.append(f1.guardar(df, T / f"{k}.csv", index=False))
        resumen = [{"tabla": k, "filas": len(v), "archivo_csv": f"{k}.csv"} for k, v in tabs.items()]
        indice = f1.guardar(pd.DataFrame(resumen), T / "T00_index.csv", index=False)
        print(f"[SAVE] {indice.name} ({f1.tam_legible(indice.stat().st_size)})")
        archivos += [indice] + sorted(T.glob("*.tex"))

    figuras: List[Path] = []
    if not args.sin_figuras:
        with crono.etapa("7. Figuras estadísticas (Fig15-Fig21)"):
            import c17_figures_stats as g4
            figuras = g4.generar(out, comp_p, sec, met, prob, curva, L_nw, abl, prec, paneles, c4)
            reg.check("F4-T07", "Figuras de la Fase 4 generadas (PNG 300 ppp + PDF vectorial + CSV de datos)",
                      len(figuras) > 0, f"{len([f for f in figuras if f.suffix == '.png'])} figuras")

    tabla_tests = reg.tabla()
    archivos.append(f1.guardar(tabla_tests, out / "tests_resultado.csv", index=False))
    archivos.append(f1.guardar({"config_f4": dataclasses.asdict(c4), "escala_mase": escala, "L_newey_west": L_nw,
                                "scipy": __import__("scipy").__version__, "pandas": pd.__version__,
                                "numpy": np.__version__}, out / "config_entorno.json"))
    tiempos = crono.tabla()
    archivos.append(f1.guardar(tiempos, out / "tiempos_ejecucion.csv", index=False))
    todos = archivos + figuras
    man = {"version": VERSION, "archivos": {str(p.relative_to(out)): {"sha256": f1.sha256_archivo(p),
                                                                        "bytes": p.stat().st_size} for p in todos}}
    p_sha = f1.guardar(man, out / "manifiesto_sha256.json")
    zip_path = raiz / f"C17_RutaC_{out.name}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in todos + [p_sha]:
            z.write(p, arcname=f"{out.name}/{p.relative_to(out)}")
    print(f"[SAVE] {zip_path.name} ({f1.tam_legible(zip_path.stat().st_size)})")
    print("\n" + "=" * 78 + "\nRESUMEN DE TESTS\n" + tabla_tests[["codigo", "estado", "test"]].to_string(index=False))
    print("\nTIEMPOS\n" + tiempos.to_string(index=False))
    print(f"\n[{'OK' if reg.todos_pasan else 'FALLA'}] "
          f"{'TODOS LOS TESTS PASAN' if reg.todos_pasan else 'HAY TESTS FALLIDOS'}\n" + "=" * 78)
    return 0 if reg.todos_pasan else 1


if __name__ == "__main__":
    codigo = main()
    if "ipykernel" not in sys.modules:
        sys.exit(codigo)

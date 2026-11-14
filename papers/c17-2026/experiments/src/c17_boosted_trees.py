# -*- coding: utf-8 -*-
"""
Step 02_boosted_trees of the c17-2026 pipeline (was `c17_fase2_v01.py`).
Verbatim methodology and Spanish identifiers; the only changes are the module
name, the output root taken from `--salida`, and `#PROG` progress emission.

==============================================================================
C17-2026 · Ruta C (Evaluación Corregida) · FASE 2
Ingeniería de variables causales, modelos de árboles, ablación 2×2×2 en
LightGBM y sensibilidad de la política de precipitación (P0 / P1 / P2)
==============================================================================
Depende de: c17_integrity.py (mismo directorio). No reajusta nada de la Fase 1:
reconstruye la serie y los artefactos de entrenamiento desde el CSV y, si
encuentra la salida de la Fase 1, verifica que el hash de los artefactos
coincida.

Estrategia de pronóstico
------------------------
Directa multihorizonte con un único modelo global por configuración:
cada muestra es (origen t0, h) con
  · variables históricas calculadas SOLO con ctx.historia (ts <= t0 - 1 h):
    rezagos puntuales en t0 - L, L ∈ {1, 24, 72, 168, 360}; medias de ventana
    [t0 - L, t0 - 1], L ∈ {24, 72, 168, 360}; perfil diurno (último valor a
    la misma hora del día de la fecha válida y su media de 7 días);
  · variables futuras deterministas: h, calendario de la fecha válida y la
    climatología mes-hora de entrenamiento;
  · objetivo TT(fecha_valida) (absoluto) o TT - clim_TT (anomalía); en
    anomalía la predicción se reconstruye como clim_TT + ŷ.
Entrenamiento y predicción usan la MISMA función construir_caracteristicas(ctx),
alimentada por f1.construir_contexto en modo causal: el entrenamiento no
puede ver una variable que la inferencia no pueda construir.

Muestras de entrenamiento: orígenes diarios a las 00:00 (igual que todos los
orígenes de evaluación) entre 2018-01-31 00:00 (720 h de historia) y
2023-12-02 00:00 (la última fecha válida es 2023-12-31 23:00). Ningún objetivo
de entrenamiento sale del bloque 2018-2023 y el objetivo nunca se imputa.

Escenarios
----------
C0 (operativo, principal): sin ninguna observación con ts >= t0.
C1 (diagnóstico NO operativo): C0 + HR, u, v y T_dep OBSERVADOS en la fecha
   válida (oráculo exógeno). Sólo cuantifica cuánto MAE depende de usar
   exógenas futuras (Obs. 1-2) para reconciliar cifras previas. El test
   antifuga DEBE detectarlo; nunca se reporta como resultado operativo.

Experimentos
------------
* Modelos principales (C0, viento + T_dep, anomalía, P2): LightGBM, XGBoost,
  CatBoost y Random Forest, con los hiperparámetros del manuscrito.
* Ablación factorial 2×2×2 en LightGBM (Obs. 7): A = viento histórico,
  B = T_dep histórica, C = objetivo (absoluto / anomalía). MAE global y por
  tramo; efectos principales e interacciones del diseño factorial.
* Precipitación (Obs. 6) sobre los mismos orígenes: P0 sin RR; P1 faltantes
  → 0 + máscara; P2 faltantes → climatología mes-hora de entrenamiento + máscara.

Uso
---
python 02_boosted_trees.py --csv data/raw/huayao_hourly_2018_2025.csv
Opciones: --rapido (orígenes de entrenamiento cada 168 h, sólo para depurar),
          --sin_c1, --sin_cache. Código de salida 0 sólo si todos los tests pasan.
==============================================================================
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
import time
import warnings

# Models are fitted on named DataFrames but predicted positionally, which sklearn
# warns about once per call (~200 times per run). The round-trip test F2-T04
# checks the columns are the same ones the model saw, so the positional use is
# verified, not assumed: silence only that one message.
warnings.filterwarnings("ignore", message="X does not have valid feature names")
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import c17_integrity as f1  # noqa: E402
from _progress import prog

VERSION = "02_boosted_trees"
VERSION_VARIABLES = "vars_v01"   # cambia si cambia construir_caracteristicas → invalida la caché
N_HILOS = os.cpu_count() or 2


# ==============================================================================
# 0. CONFIGURACIÓN
# ==============================================================================
@dataclass(frozen=True)
class ConfigF2:
    # muestras de entrenamiento
    paso_origen_entrenamiento_h: int = 24
    hora_origen: int = 0
    lookback_h: int = 720                         # historia que usa el constructor
    rezagos: Tuple[int, ...] = (1, 24, 72, 168, 360)
    ventanas: Tuple[int, ...] = (24, 72, 168, 360)
    perfil_dias: int = 7
    # configuración principal (fijada a priori, antes de ver resultados)
    viento_principal: bool = True
    tdep_principal: bool = True
    objetivo_principal: str = "anomalia"
    politica_rr_principal: str = "P2"
    # hiperparámetros documentados en el manuscrito
    lightgbm: Tuple[Tuple[str, object], ...] = (
        ("n_estimators", 250), ("learning_rate", 0.0441), ("max_depth", 4),
        ("num_leaves", 62), ("min_child_samples", 22), ("reg_alpha", 0.0106),
        ("reg_lambda", 0.6282))
    xgboost: Tuple[Tuple[str, object], ...] = (
        ("n_estimators", 124), ("learning_rate", 0.0627), ("max_depth", 5),
        ("min_child_weight", 2), ("reg_alpha", 0.0033), ("reg_lambda", 0.0106))
    catboost: Tuple[Tuple[str, object], ...] = (
        ("iterations", 201), ("learning_rate", 0.0700), ("depth", 4), ("l2_leaf_reg", 2.4771))
    # Random Forest: el manuscrito no documenta hiperparámetros → configuración propia, declarada
    random_forest: Tuple[Tuple[str, object], ...] = (
        ("n_estimators", 100), ("max_depth", 16), ("min_samples_leaf", 20),
        ("max_features", 0.33), ("max_samples", 0.2))
    # cifras previas a reconciliar (MAE °C)
    valores_previos: Tuple[float, ...] = (1.1680, 1.4255, 1.2935)
    # test de determinismo
    n_filas_test_determinismo: int = 200_000

    def params(self, familia: str) -> Dict[str, object]:
        return dict({"LightGBM": self.lightgbm, "XGBoost": self.xgboost,
                     "CatBoost": self.catboost, "RandomForest": self.random_forest}[familia])


# ==============================================================================
# 1. ESPECIFICACIÓN DE VARIABLES
# ==============================================================================
VARS_EXOGENAS = (("HR", "base"), ("PP", "base"), ("u", "viento"), ("v", "viento"),
                 ("Tdep", "tdep"))
VARS_ORACULO = ("HR", "u", "v", "Tdep")
CAL_COLS = ("h", "hora", "mes", "doy_sin", "doy_cos", "hora_sin", "hora_cos", "clim_TT")


def columnas_superset(c2: ConfigF2) -> List[str]:
    cols = list(CAL_COLS)
    for rep in ("abs", "anom"):
        cols += [f"TT_{rep}_lag{L}" for L in c2.rezagos]
        cols += [f"TT_{rep}_med{V}" for V in c2.ventanas]
        cols += [f"TT_{rep}_perfil_ult", f"TT_{rep}_perfil_med{c2.perfil_dias}"]
    cols.append("TT_rango24")
    for var, _ in VARS_EXOGENAS:
        cols += [f"{var}_lag{L}" for L in c2.rezagos]
        cols += [f"{var}_med{V}" for V in c2.ventanas]
    for p in ("P1", "P2"):
        cols += [f"RR_{p}_lag1"] + [f"RR_{p}_sum{V}" for V in c2.ventanas]
    cols += ["falta_RR_lag1"] + [f"falta_RR_frac{V}" for V in c2.ventanas]
    cols += [f"{v}_fut_ORACULO" for v in VARS_ORACULO]
    return cols


@dataclass(frozen=True)
class EspecModelo:
    familia: str                 # LightGBM | XGBoost | CatBoost | RandomForest
    viento: bool = True
    tdep: bool = True
    objetivo: str = "anomalia"   # anomalia | absoluto
    politica_rr: str = "P2"      # P0 | P1 | P2
    escenario: str = "C0"        # C0 | C1

    @property
    def id(self) -> str:
        return (f"{self.familia}|W{int(self.viento)}|D{int(self.tdep)}|"
                f"{'anom' if self.objetivo == 'anomalia' else 'abs'}|{self.politica_rr}|{self.escenario}")

    @property
    def etiqueta_ablacion(self) -> str:
        return (f"{'+' if self.viento else '−'}viento {'+' if self.tdep else '−'}Tdep "
                f"{'anomalía' if self.objetivo == 'anomalia' else 'absoluto'}")


def columnas_modelo(esp: EspecModelo, c2: ConfigF2) -> List[str]:
    rep = "anom" if esp.objetivo == "anomalia" else "abs"
    cols = list(CAL_COLS)
    cols += [f"TT_{rep}_lag{L}" for L in c2.rezagos] + [f"TT_{rep}_med{V}" for V in c2.ventanas]
    cols += [f"TT_{rep}_perfil_ult", f"TT_{rep}_perfil_med{c2.perfil_dias}", "TT_rango24"]
    for var, grupo in VARS_EXOGENAS:
        if grupo == "viento" and not esp.viento:
            continue
        if grupo == "tdep" and not esp.tdep:
            continue
        cols += [f"{var}_lag{L}" for L in c2.rezagos] + [f"{var}_med{V}" for V in c2.ventanas]
    if esp.politica_rr in ("P1", "P2"):
        p = esp.politica_rr
        cols += [f"RR_{p}_lag1"] + [f"RR_{p}_sum{V}" for V in c2.ventanas]
        cols += ["falta_RR_lag1"] + [f"falta_RR_frac{V}" for V in c2.ventanas]
    elif esp.politica_rr != "P0":
        raise ValueError(esp.politica_rr)
    if esp.escenario == "C1":
        cols += [f"{v}_fut_ORACULO" for v in VARS_ORACULO]
    elif esp.escenario != "C0":
        raise ValueError(esp.escenario)
    return cols


def diccionario_variables(c2: ConfigF2) -> pd.DataFrame:
    principal = set(columnas_modelo(EspecModelo("LightGBM"), c2))
    filas = []
    for c in columnas_superset(c2):
        if c in CAL_COLS:
            d = dict(variable=c, tipo="futuro determinista", referencia="fecha_valida", ventana_h=0,
                     factor="base")
            if c == "clim_TT":
                d["tipo"] = "climatología de entrenamiento"
        elif c.endswith("_ORACULO"):
            d = dict(variable=c.split("_")[0], tipo="OBSERVACIÓN FUTURA (oráculo)",
                     referencia="fecha_valida", ventana_h=0, factor="C1 (no operativo)")
        else:
            var = c.split("_")[0]
            factor = {"u": "viento", "v": "viento", "Tdep": "tdep"}.get(var, "base")
            if c.startswith("TT_abs") or c.startswith("TT_anom"):
                factor = "objetivo"
            if c.startswith("RR_P1") or c.startswith("RR_P2") or c.startswith("falta_RR"):
                factor = "politica_rr"
            if "_lag" in c:
                L = int(c.split("_lag")[1])
                d = dict(variable=var, tipo="rezago puntual", referencia=f"t0 - {L} h", ventana_h=L)
            elif "_med" in c and "perfil" not in c:
                V = int(c.split("_med")[1])
                d = dict(variable=var, tipo="media de ventana", referencia=f"[t0 - {V} h, t0 - 1 h]",
                         ventana_h=V)
            elif "_sum" in c:
                V = int(c.split("_sum")[1])
                d = dict(variable="RR", tipo="acumulado imputado", referencia=f"[t0 - {V} h, t0 - 1 h]",
                         ventana_h=V)
            elif "_frac" in c:
                V = int(c.split("_frac")[1])
                d = dict(variable="RR", tipo="fracción faltante (máscara)",
                         referencia=f"[t0 - {V} h, t0 - 1 h]", ventana_h=V)
            elif "perfil_ult" in c:
                d = dict(variable="TT", tipo="perfil diurno: último valor a la hora de fv",
                         referencia="máx{t <= t0-1 : hora(t)=hora(fv)}", ventana_h=24 * c2.perfil_dias)
            elif "perfil_med" in c:
                d = dict(variable="TT", tipo="perfil diurno: media 7 días a la hora de fv",
                         referencia="7 días previos a t0, misma hora", ventana_h=24 * c2.perfil_dias)
            elif c == "TT_rango24":
                d = dict(variable="TT", tipo="amplitud (máx - mín)", referencia="[t0 - 24 h, t0 - 1 h]",
                         ventana_h=24)
            else:
                raise AssertionError(c)
            d["factor"] = factor
        d["columna"] = c
        d["causal_C0"] = not c.endswith("_ORACULO")
        d["en_config_principal"] = c in principal
        filas.append(d)
    return pd.DataFrame(filas)[["columna", "variable", "tipo", "referencia", "ventana_h", "factor",
                                "causal_C0", "en_config_principal"]]


# ==============================================================================
# 2. CONSTRUCTOR ÚNICO DE VARIABLES (entrenamiento = inferencia)
# ==============================================================================
def _media(x: np.ndarray) -> float:
    m = ~np.isnan(x)
    n = int(m.sum())
    return float(x[m].sum() / n) if n else np.nan


def _perfil(x: np.ndarray, horas: np.ndarray, dias: int) -> Tuple[np.ndarray, np.ndarray]:
    """Para cada hora del día: último valor no faltante y media de `dias` días."""
    Lb = len(x)
    ult = np.full(24, np.nan)
    med = np.full(24, np.nan)
    ultima_hora = int(horas[-1])
    for hd in range(24):
        q0 = Lb - 1 - ((ultima_hora - hd) % 24)
        qs = q0 - 24 * np.arange(dias)
        qs = qs[qs >= 0]
        vals = x[qs]
        ok = ~np.isnan(vals)
        if ok.any():
            ult[hd] = vals[ok][0]
            med[hd] = vals[ok].mean()
    return ult, med


def construir_caracteristicas(ctx: f1.ContextoPronostico, art: f1.ArtefactosEntrenamiento,
                              c2: ConfigF2, columnas: Sequence[str]) -> np.ndarray:
    """Matriz (H, len(columnas)) float32 a partir de un contexto.

    Sólo lee ctx.historia reindexada a la malla [t0 - lookback, t0 - 1 h]
    (cualquier fila con ts >= t0 queda fuera por construcción), salvo las
    columnas *_ORACULO, que leen la historia en la fecha válida y sólo
    contienen datos cuando el contexto se construyó con fuga (C1).
    """
    Lb = c2.lookback_h
    malla = pd.date_range(ctx.origen - pd.Timedelta(hours=Lb), periods=Lb, freq="h")
    hist = ctx.historia.reindex(malla)
    horas = malla.hour.to_numpy()
    fv = ctx.fechas_validas
    fut = ctx.futuro_conocido
    H = len(fv)
    hora_fv = fv.hour.to_numpy()

    escalares: Dict[str, float] = {}
    vectores: Dict[str, np.ndarray] = {}
    for c in CAL_COLS:
        vectores[c] = fut[c].to_numpy(dtype="float64")

    tt = hist["TT"].to_numpy(dtype="float64")
    reps = {"abs": tt, "anom": tt - art.lookup("TT", malla)}
    for rep, x in reps.items():
        for L in c2.rezagos:
            escalares[f"TT_{rep}_lag{L}"] = x[-L]
        for V in c2.ventanas:
            escalares[f"TT_{rep}_med{V}"] = _media(x[-V:])
        ult, med = _perfil(x, horas, c2.perfil_dias)
        vectores[f"TT_{rep}_perfil_ult"] = ult[hora_fv]
        vectores[f"TT_{rep}_perfil_med{c2.perfil_dias}"] = med[hora_fv]
    w24 = tt[-24:]
    escalares["TT_rango24"] = (float(np.nanmax(w24) - np.nanmin(w24))
                               if (~np.isnan(w24)).any() else np.nan)

    for var, _ in VARS_EXOGENAS:
        x = hist[var].to_numpy(dtype="float64")
        for L in c2.rezagos:
            escalares[f"{var}_lag{L}"] = x[-L]
        for V in c2.ventanas:
            escalares[f"{var}_med{V}"] = _media(x[-V:])

    rr = hist["RR"].to_numpy(dtype="float64")
    falta = np.isnan(rr)
    rr_p = {"P1": np.where(falta, 0.0, rr),
            "P2": np.where(falta, art.lookup("RR", malla), rr)}
    for p, x in rr_p.items():
        escalares[f"RR_{p}_lag1"] = x[-1]
        for V in c2.ventanas:
            escalares[f"RR_{p}_sum{V}"] = float(x[-V:].sum())
    escalares["falta_RR_lag1"] = float(falta[-1])
    for V in c2.ventanas:
        escalares[f"falta_RR_frac{V}"] = float(falta[-V:].mean())

    if any(c.endswith("_ORACULO") for c in columnas):
        futuro_obs = ctx.historia.reindex(fv)
        for v in VARS_ORACULO:
            vectores[f"{v}_fut_ORACULO"] = futuro_obs[v].to_numpy(dtype="float64")

    X = np.empty((H, len(columnas)), dtype="float32")
    for j, c in enumerate(columnas):
        if c in vectores:
            X[:, j] = vectores[c]
        elif c in escalares:
            X[:, j] = escalares[c]
        else:
            raise KeyError(f"Columna no construida: {c}")
    return X


def oraculo_desde_serie(serie: pd.DataFrame, fv: pd.DatetimeIndex) -> np.ndarray:
    """Exógenas observadas en la fecha válida (C1, sólo entrenamiento del diagnóstico)."""
    return serie[list(VARS_ORACULO)].reindex(fv).to_numpy(dtype="float32")


# ==============================================================================
# 3. MATRIZ DE ENTRENAMIENTO
# ==============================================================================
@dataclass
class MatrizEntrenamiento:
    X: np.ndarray                  # (n, n_superset) float32
    columnas: List[str]
    y_abs: np.ndarray              # float64
    clim_fv: np.ndarray            # float64
    origen: np.ndarray             # datetime64
    fecha_valida: np.ndarray       # datetime64
    h: np.ndarray
    resumen: Dict[str, object]

    @property
    def y_anom(self) -> np.ndarray:
        return self.y_abs - self.clim_fv

    def sub(self, cols: Sequence[str]) -> np.ndarray:
        idx = [self.columnas.index(c) for c in cols]
        return np.ascontiguousarray(self.X[:, idx])


def origenes_entrenamiento(cfg: f1.Config, c2: ConfigF2, paso_h: int) -> pd.DatetimeIndex:
    ini = pd.Timestamp(cfg.inicio_entrenamiento) + pd.Timedelta(hours=c2.lookback_h)
    ini = ini.normalize() + pd.Timedelta(hours=c2.hora_origen)
    if ini < pd.Timestamp(cfg.inicio_entrenamiento) + pd.Timedelta(hours=c2.lookback_h):
        ini += pd.Timedelta(days=1)
    fin = pd.Timestamp(cfg.fin_entrenamiento) - pd.Timedelta(hours=cfg.horizonte - 1)
    return pd.date_range(ini, fin, freq=f"{paso_h}h")


def construir_matriz_entrenamiento(serie: pd.DataFrame, art: f1.ArtefactosEntrenamiento,
                                   cfg: f1.Config, c2: ConfigF2, paso_h: int) -> MatrizEntrenamiento:
    cols = columnas_superset(c2)
    cols_sin_oraculo = [c for c in cols if not c.endswith("_ORACULO")]
    j_or = [cols.index(f"{v}_fut_ORACULO") for v in VARS_ORACULO]
    origenes = origenes_entrenamiento(cfg, c2, paso_h)
    H = cfg.horizonte
    n = len(origenes) * H
    X = np.full((n, len(cols)), np.nan, dtype="float32")
    y = np.empty(n)
    clim = np.empty(n)
    ori = np.empty(n, dtype="datetime64[ns]")
    fva = np.empty(n, dtype="datetime64[ns]")
    hh = np.tile(np.arange(1, H + 1), len(origenes))
    j_sin = [cols.index(c) for c in cols_sin_oraculo]
    max_hist = pd.Timedelta.min
    for i, t0 in enumerate(origenes):
        ctx = f1.construir_contexto(serie, t0, cfg, art)              # modo causal
        max_hist = max(max_hist, ctx.historia.index.max() - t0)       # debe ser -1 h
        sl = slice(i * H, (i + 1) * H)
        X[sl, j_sin] = construir_caracteristicas(ctx, art, c2, cols_sin_oraculo)
        X[sl, j_or] = oraculo_desde_serie(serie, ctx.fechas_validas)
        y[sl] = serie["TT"].reindex(ctx.fechas_validas).to_numpy(dtype="float64")
        clim[sl] = art.lookup("TT", ctx.fechas_validas)
        ori[sl] = np.datetime64(t0.to_datetime64(), "ns")
        fva[sl] = ctx.fechas_validas.to_numpy().astype("datetime64[ns]")
    validos = ~np.isnan(y)
    resumen = {
        "n_origenes": int(len(origenes)), "paso_origen_h": paso_h,
        "primer_origen": str(origenes[0]), "ultimo_origen": str(origenes[-1]),
        "filas_totales": int(n), "filas_objetivo_valido": int(validos.sum()),
        "filas_descartadas_objetivo_faltante": int((~validos).sum()),
        "max_fecha_valida": str(pd.Timestamp(fva.max())),
        "max_historia_menos_origen_h": float(max_hist / pd.Timedelta(hours=1)),
        "n_columnas_superset": len(cols),
        "memoria_X_MB": round(X[validos].nbytes / 2 ** 20, 1),
    }
    return MatrizEntrenamiento(X=X[validos], columnas=cols, y_abs=y[validos], clim_fv=clim[validos],
                               origen=ori[validos], fecha_valida=fva[validos], h=hh[validos],
                               resumen=resumen)


# ==============================================================================
# 4. ENTRENAMIENTO, PERSISTENCIA Y CACHÉ
# ==============================================================================
def _crear_estimador(familia: str, params: Dict[str, object], semilla: int):
    if familia == "LightGBM":
        import lightgbm as lgb
        return lgb.LGBMRegressor(**params, random_state=semilla, deterministic=True,
                                 force_row_wise=True, n_jobs=N_HILOS, verbose=-1)
    if familia == "XGBoost":
        import xgboost as xgb
        return xgb.XGBRegressor(**params, tree_method="hist", random_state=semilla,
                                n_jobs=N_HILOS, verbosity=0)
    if familia == "CatBoost":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(**params, random_seed=semilla, loss_function="RMSE", verbose=0,
                                 thread_count=N_HILOS, allow_writing_files=False)
    if familia == "RandomForest":
        import sklearn
        from sklearn.ensemble import RandomForestRegressor
        mayor, menor = (int(p) for p in sklearn.__version__.split(".")[:2])
        if (mayor, menor) < (1, 4):
            raise RuntimeError("RandomForest con NaN requiere scikit-learn >= 1.4")
        return RandomForestRegressor(**params, random_state=semilla, n_jobs=N_HILOS)
    raise ValueError(familia)


EXT = {"LightGBM": "txt", "XGBoost": "ubj", "CatBoost": "cbm", "RandomForest": "joblib"}


def guardar_estimador(familia: str, est, ruta: Path) -> None:
    if familia == "LightGBM":
        est.booster_.save_model(str(ruta))
    elif familia == "XGBoost":
        est.save_model(str(ruta))
    elif familia == "CatBoost":
        est.save_model(str(ruta))
    else:
        import joblib
        joblib.dump(est, ruta, compress=3)


def cargar_estimador(familia: str, ruta: Path):
    """Devuelve un objeto con .predict(X float32) → np.ndarray."""
    if familia == "LightGBM":
        import lightgbm as lgb
        return lgb.Booster(model_file=str(ruta))
    if familia == "XGBoost":
        import xgboost as xgb
        m = xgb.XGBRegressor()
        m.load_model(str(ruta))
        return m
    if familia == "CatBoost":
        from catboost import CatBoostRegressor
        m = CatBoostRegressor()
        m.load_model(str(ruta))
        return m
    import joblib
    return joblib.load(ruta)


def clave_cache(esp: EspecModelo, cols: Sequence[str], params: Dict[str, object],
                sha_csv: str, resumen_matriz: Dict[str, object], semilla: int) -> str:
    texto = json.dumps({"esp": esp.id, "cols": list(cols), "params": params, "csv": sha_csv,
                        "vars": VERSION_VARIABLES, "n": resumen_matriz["filas_objetivo_valido"],
                        "paso": resumen_matriz["paso_origen_h"], "semilla": semilla},
                       sort_keys=True, default=str)
    return hashlib.sha256(texto.encode()).hexdigest()


class ModeloArbol(f1.ModeloPronostico):
    """Envoltura con la interfaz de la Fase 1: predict(ctx) → (H,)."""

    def __init__(self, esp: EspecModelo, estimador, art: f1.ArtefactosEntrenamiento, c2: ConfigF2):
        self.esp = esp
        self.nombre = esp.id
        self.estimador = estimador
        self.art = art
        self.c2 = c2
        self.columnas = columnas_modelo(esp, c2)
        if esp.familia == "RandomForest":
            # sklearn acumula las predicciones de los árboles en paralelo bajo un lock: con
            # n_jobs > 1 el orden de la suma varía y el resultado difiere en ~1e-15 entre
            # llamadas. Con n_jobs = 1 la predicción es determinista bit a bit.
            self.estimador.set_params(n_jobs=1)

    def predict_X(self, X: np.ndarray, clim_fv: np.ndarray) -> np.ndarray:
        yhat = np.asarray(self.estimador.predict(X), dtype="float64").reshape(-1)
        return yhat + clim_fv if self.esp.objetivo == "anomalia" else yhat

    def predict(self, ctx: f1.ContextoPronostico) -> np.ndarray:
        X = construir_caracteristicas(ctx, self.art, self.c2, self.columnas)
        return self.predict_X(X, ctx.futuro_conocido["clim_TT"].to_numpy(dtype="float64"))


def entrenar_o_cargar(esp: EspecModelo, M: MatrizEntrenamiento, art: f1.ArtefactosEntrenamiento,
                      cfg: f1.Config, c2: ConfigF2, dir_cache: Path, sha_csv: str,
                      usar_cache: bool, X_control: np.ndarray, clim_control: np.ndarray
                      ) -> Tuple[ModeloArbol, Dict[str, object]]:
    """Entrena (o recupera de caché) y SIEMPRE predice con el modelo recargado de disco,
    de modo que una ejecución reanudada y una nueva producen predicciones idénticas."""
    cols = columnas_modelo(esp, c2)
    params = c2.params(esp.familia)
    clave = clave_cache(esp, cols, params, sha_csv, M.resumen, cfg.semilla)
    carpeta = dir_cache / f"{esp.id.replace('|', '_')}__{clave[:12]}"
    ruta = carpeta / f"modelo.{EXT[esp.familia]}"
    meta_ruta = carpeta / "meta.json"
    info = {"modelo": esp.id, "familia": esp.familia, "clave_cache": clave, "n_columnas": len(cols),
            "n_filas": int(len(M.y_abs)), "params": params}
    if usar_cache and ruta.is_file() and meta_ruta.is_file():
        meta = json.loads(meta_ruta.read_text(encoding="utf-8"))
        if meta.get("clave_cache") == clave and "sha_pred_control" in meta:
            modelo = ModeloArbol(esp, cargar_estimador(esp.familia, ruta), art, c2)
            sha = _sha_pred(modelo.predict_X(X_control[:, _idx(cols, M)], clim_control))
            if sha == meta["sha_pred_control"]:
                info.update({"origen": "caché", "segundos_entrenamiento": meta["segundos_entrenamiento"],
                             "roundtrip_identico": True})
                print(f"  [CACHÉ] {esp.id} · integridad verificada")
                return modelo, info
            print(f"  [CACHÉ INVÁLIDA] {esp.id}: predicciones de control distintas → se reentrena")
    f1.fijar_semilla(cfg.semilla)
    X = M.sub(cols)
    y = M.y_anom if esp.objetivo == "anomalia" else M.y_abs
    est = _crear_estimador(esp.familia, params, cfg.semilla)
    t = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est.fit(X, y)
    seg = time.perf_counter() - t
    del X
    carpeta.mkdir(parents=True, exist_ok=True)
    guardar_estimador(esp.familia, est, ruta)
    recargado = cargar_estimador(esp.familia, ruta)
    p_mem = ModeloArbol(esp, est, art, c2).predict_X(X_control[:, _idx(cols, M)], clim_control)
    p_disk = ModeloArbol(esp, recargado, art, c2).predict_X(X_control[:, _idx(cols, M)], clim_control)
    roundtrip = bool(np.array_equal(p_mem, p_disk))
    meta = {**info, "segundos_entrenamiento": round(seg, 2), "roundtrip_identico": roundtrip,
            "sha_pred_control": _sha_pred(p_disk), "bytes_modelo": ruta.stat().st_size}
    meta_ruta.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    info.update({"origen": "entrenado", "segundos_entrenamiento": round(seg, 2),
                 "roundtrip_identico": roundtrip})
    print(f"  [FIT] {esp.id}: {seg:.1f} s · {len(cols)} vars · modelo {f1.tam_legible(ruta.stat().st_size)}"
          f" · roundtrip {'idéntico' if roundtrip else 'DISTINTO'}")
    return ModeloArbol(esp, recargado, art, c2), info


def _sha_pred(p: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(p, dtype="<f8").tobytes()).hexdigest()


def _idx(cols: Sequence[str], M: MatrizEntrenamiento) -> List[int]:
    return [M.columnas.index(c) for c in cols]


# ==============================================================================
# 5. EVALUACIÓN
# ==============================================================================
def predecir_ventanas(modelo: f1.ModeloPronostico, serie: pd.DataFrame,
                      art: f1.ArtefactosEntrenamiento, cfg: f1.Config,
                      manifiestos: Dict[str, Tuple[pd.DataFrame, pd.DataFrame]],
                      etiqueta: str, modo: str = "causal") -> pd.DataFrame:
    filas = []
    h = np.arange(1, cfg.horizonte + 1)
    tramos = f1.tramo_de(h, cfg)
    for conjunto, (vent, _) in manifiestos.items():
        for _, w in vent.iterrows():
            t0 = pd.Timestamp(w["origen_t0"])
            ctx = f1.construir_contexto(serie, t0, cfg, art, modo=modo, _permitir_fuga=(modo != "causal"))
            yhat = np.asarray(modelo.predict(ctx), dtype="float64")
            y = serie["TT"].reindex(ctx.fechas_validas).to_numpy(dtype="float64")
            filas.append(pd.DataFrame({
                "modelo": etiqueta, "conjunto": conjunto, "calendario": w["calendario"],
                "split": w["split"], "ventana_k": int(w["ventana_k"]), "origen_t0": t0, "h": h,
                "tramo": tramos, "fecha_valida": ctx.fechas_validas, "y": y, "yhat": yhat}))
    return pd.concat(filas, ignore_index=True)


def tabla_metricas(pred: pd.DataFrame, escala: float, cfg: f1.Config) -> pd.DataFrame:
    """MAE, RMSE, MBE, MASE agregados (todas las horas válidas de las 12 ventanas)."""
    filas = []
    for (mod, conj), g in pred.groupby(["modelo", "conjunto"], sort=False):
        for tramo in ["global"] + [f"{a:03d}-{b:03d}" for a, b in cfg.tramos_horizonte]:
            s = g if tramo == "global" else g[g["tramo"] == tramo]
            r = f1.metricas_puntuales(s["y"].to_numpy(), s["yhat"].to_numpy(), escala)
            filas.append({"modelo": mod, "conjunto": conj, "tramo": tramo, **r})
    return pd.DataFrame(filas)


def mae_por_ventana(pred: pd.DataFrame) -> pd.DataFrame:
    e = (pred["yhat"] - pred["y"]).abs()
    return (pred.assign(ae=e).dropna(subset=["ae"])
            .groupby(["modelo", "conjunto", "ventana_k", "origen_t0"])["ae"].mean()
            .rename("MAE").reset_index())


def efectos_factoriales(met: pd.DataFrame, especs: Sequence[EspecModelo]) -> pd.DataFrame:
    """Efectos de Yates del diseño 2^3: A = viento, B = Tdep, C = objetivo (anomalía = +)."""
    signo = {e.id: (1 if e.viento else -1, 1 if e.tdep else -1, 1 if e.objetivo == "anomalia" else -1)
             for e in especs}
    contrastes = {"A_viento": (1, 0, 0), "B_Tdep": (0, 1, 0), "C_anomalia": (0, 0, 1),
                  "AB": (1, 1, 0), "AC": (1, 0, 1), "BC": (0, 1, 1), "ABC": (1, 1, 1)}
    filas = []
    sub = met[met["modelo"].isin(signo)]
    for (conj, tramo), g in sub.groupby(["conjunto", "tramo"], sort=False):
        mae = dict(zip(g["modelo"], g["MAE"]))
        if len(mae) != 8:
            continue
        fila = {"conjunto": conj, "tramo": tramo, "MAE_medio": float(np.mean(list(mae.values())))}
        for nombre, usa in contrastes.items():
            total = 0.0
            for mid, s in signo.items():
                prod = 1
                for k in range(3):
                    if usa[k]:
                        prod *= s[k]
                total += prod * mae[mid]
            fila[nombre] = total / 4.0          # efecto = media(+) - media(−)
        filas.append(fila)
    return pd.DataFrame(filas)


# ==============================================================================
# 6. TESTS
# ==============================================================================
class Registro(f1.RegistroTests):
    def omitir(self, codigo: str, nombre: str, detalle: str) -> None:
        self.resultados.append({"codigo": codigo, "test": nombre, "estado": "OMITIDO", "detalle": detalle})
        print(f"  [OMITIDO] {codigo} {nombre} · {detalle}")

    @property
    def todos_pasan(self) -> bool:
        return all(r["estado"] in ("PASA", "OMITIDO") for r in self.resultados)


# ==============================================================================
# 7. PRINCIPAL
# ==============================================================================
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="C17-2026 Ruta C · Fase 2")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--salida", default="outputs/steps")
    ap.add_argument("--rapido", action="store_true", help="orígenes de entrenamiento cada 168 h (depuración)")
    ap.add_argument("--sin_c1", action="store_true", help="omite el diagnóstico C1 (oráculo exógeno)")
    ap.add_argument("--sin_cache", action="store_true", help="reentrena aunque exista caché")
    args, _ = ap.parse_known_args(argv)
    try:  # registro en tiempo real también cuando stdout se redirige a un archivo
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

    f1.T_INICIO_GLOBAL = time.perf_counter()
    cfg, c2 = f1.Config(), ConfigF2()
    crono, reg = f1.Cronometro(), Registro()
    paso = 168 if args.rapido else c2.paso_origen_entrenamiento_h
    raiz = Path(args.salida)
    out = raiz / VERSION  # one folder per step: smoke and full share it
    dir_cache = out / "cache_modelos"
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print(f"C17-2026 · Ruta C · {VERSION}{' (MODO RÁPIDO: sólo depuración)' if args.rapido else ''}")
    print("=" * 78)

    # ------------------------------------------------------------------ 0
    with crono.etapa("0. Entorno, semilla y datos de la Fase 1"):
        estado_semilla = f1.fijar_semilla(cfg.semilla)
        versiones = {}
        for mod in ("lightgbm", "xgboost", "catboost", "sklearn"):
            try:
                versiones[mod] = __import__(mod).__version__
            except Exception as e:  # pragma: no cover
                raise RuntimeError(f"Falta la biblioteca {mod}: pip install {mod}") from e
        ruta_csv = f1.localizar_csv(args.csv)
        sha_csv = f1.sha256_archivo(ruta_csv)
        df_crudo = f1.leer_csv(ruta_csv)
        serie, _ = f1.preparar_serie(df_crudo, cfg)
        art = f1.ajustar_artefactos_entrenamiento(serie, cfg)
        manifiestos = {
            "validacion_corregido": f1.construir_manifiesto(cfg, serie, "validacion", "corregido"),
            "prueba_corregido": f1.construir_manifiesto(cfg, serie, "prueba", "corregido"),
            "prueba_original": f1.construir_manifiesto(cfg, serie, "prueba", "original"),
        }
        sha_art = f1.sha256_artefactos(art)
        print(f"  CSV sha256 {sha_csv[:16]}… · artefactos sha256 {sha_art[:16]}… · hilos {N_HILOS}")
        print(f"  Versiones: {versiones}")
        p_f1 = raiz / f1.VERSION / "artefactos_entrenamiento.json"
        if p_f1.is_file():
            sha_f1 = json.loads(p_f1.read_text(encoding="utf-8")).get("sha256_artefactos")
            reg.check("F2-T00", "Artefactos de entrenamiento idénticos a los de la Fase 1",
                      sha_f1 == sha_art, f"Fase 1 {str(sha_f1)[:16]}… vs Fase 2 {sha_art[:16]}…")
        else:
            reg.omitir("F2-T00", "Artefactos idénticos a la Fase 1",
                       f"no se encontró {p_f1} (ejecuta la Fase 1 con la misma --salida)")

    # ------------------------------------------------------------------ 1
    with crono.etapa("1. Especificación de variables"):
        dicc = diccionario_variables(c2)
        principal = EspecModelo("LightGBM", c2.viento_principal, c2.tdep_principal,
                                c2.objetivo_principal, c2.politica_rr_principal, "C0")
        ablacion = [EspecModelo("LightGBM", w, d, o, c2.politica_rr_principal, "C0")
                    for w in (False, True) for d in (False, True) for o in ("absoluto", "anomalia")]
        precip = [dataclasses.replace(principal, politica_rr=p) for p in ("P0", "P1", "P2")]
        familias = [dataclasses.replace(principal, familia=f)
                    for f in ("LightGBM", "XGBoost", "CatBoost", "RandomForest")]
        c1 = dataclasses.replace(principal, escenario="C1")
        especs: List[EspecModelo] = []
        for e in ablacion + precip + familias + ([] if args.sin_c1 else [c1]):
            if e not in especs:
                especs.append(e)
        print(f"  {len(columnas_superset(c2))} columnas en el superconjunto · "
              f"{len(columnas_modelo(principal, c2))} en la configuración principal · "
              f"{len(especs)} modelos a entrenar")
        ok = True
        for e in especs:
            cols = columnas_modelo(e, c2)
            ok &= (any(c.startswith(("u_", "v_")) for c in cols) == e.viento)
            ok &= (any(c.startswith("Tdep_") for c in cols) == e.tdep)
            rep_ok = "TT_anom_lag1" if e.objetivo == "anomalia" else "TT_abs_lag1"
            rep_no = "TT_abs_lag1" if e.objetivo == "anomalia" else "TT_anom_lag1"
            ok &= rep_ok in cols and rep_no not in cols
            ok &= (any(c.startswith(("RR_", "falta_RR")) for c in cols) == (e.politica_rr != "P0"))
            ok &= all(not c.startswith(f"RR_{p}") for p in ("P1", "P2") if p != e.politica_rr for c in cols)
            ok &= (any(c.endswith("_ORACULO") for c in cols) == (e.escenario == "C1"))
            ok &= len(set(cols)) == len(cols)
        reg.check("F2-T01", "Conjuntos de variables coherentes con cada factor (viento, Tdep, objetivo, "
                  "política RR, escenario); C0 sin columnas oráculo", ok, f"{len(especs)} especificaciones")

    # ------------------------------------------------------------------ 2
    with crono.etapa("2. Matriz de entrenamiento (contexto causal por origen)"):
        M = construir_matriz_entrenamiento(serie, art, cfg, c2, paso)
        for k, v in M.resumen.items():
            print(f"  {k}: {v}")
        fin_ent = pd.Timestamp(cfg.fin_entrenamiento)
        reg.check("F2-T02", "Entrenamiento: objetivos ≤ fin de entrenamiento, historia ≤ t0 − 1 h, "
                  "orígenes a las 00:00, objetivo sin imputar",
                  pd.Timestamp(M.fecha_valida.max()) <= fin_ent
                  and M.resumen["max_historia_menos_origen_h"] == -1.0
                  and bool((pd.DatetimeIndex(M.origen).hour == c2.hora_origen).all())
                  and not np.isnan(M.y_abs).any(),
                  f"máx fecha válida {pd.Timestamp(M.fecha_valida.max())}")
        cP1 = [M.columnas.index(f"RR_P1_sum{V}") for V in c2.ventanas]
        cP2 = [M.columnas.index(f"RR_P2_sum{V}") for V in c2.ventanas]
        cF = [M.columnas.index(f"falta_RR_frac{V}") for V in c2.ventanas]
        sin_falt = M.X[:, cF] == 0
        igual_sin = bool(np.all((M.X[:, cP1] == M.X[:, cP2])[sin_falt]))
        distinto_con = bool(np.all((M.X[:, cP2] >= M.X[:, cP1])[~sin_falt]))
        n_con = int((~sin_falt[:, -1]).sum())
        reg.check("F2-T03", "P1 y P2 coinciden donde no hay RR faltante y P2 ≥ P1 donde sí la hay",
                  igual_sin and distinto_con,
                  f"filas con RR faltante en la ventana de 360 h: {n_con} "
                  f"({100 * n_con / len(M.y_abs):.2f} %)")

    # ------------------------------------------------------------------ 3
    with crono.etapa("3. Entrenamiento (con caché y verificación de persistencia)"):
        v_val, _ = manifiestos["validacion_corregido"]
        ctx_c = f1.construir_contexto(serie, pd.Timestamp(v_val["origen_t0"].iloc[0]), cfg, art)
        X_control = construir_caracteristicas(ctx_c, art, c2, M.columnas[:-len(VARS_ORACULO)])
        X_control = np.hstack([X_control, oraculo_desde_serie(serie, ctx_c.fechas_validas)])
        clim_control = ctx_c.futuro_conocido["clim_TT"].to_numpy(dtype="float64")
        modelos: Dict[str, ModeloArbol] = {}
        info_modelos = []
        for i, e in enumerate(especs, 1):
            prog("model", i, len(especs), "fitting configurations")
            m, info = entrenar_o_cargar(e, M, art, cfg, c2, dir_cache, sha_csv,
                                        not args.sin_cache, X_control, clim_control)
            modelos[e.id] = m
            info_modelos.append(info)
        info_df = pd.DataFrame(info_modelos)
        reg.check("F2-T04", "Persistencia: predicciones del modelo recargado idénticas a las del modelo "
                  "en memoria (4 familias)", bool(info_df["roundtrip_identico"].all()),
                  f"{int(info_df['roundtrip_identico'].sum())}/{len(info_df)} modelos")

    # ------------------------------------------------------------------ 4
    with crono.etapa("4. Determinismo del reentrenamiento (LightGBM, subconjunto)"):
        cols_p = columnas_modelo(principal, c2)
        n_sub = min(c2.n_filas_test_determinismo, len(M.y_abs))
        Xs = M.sub(cols_p)[:n_sub]
        ys = M.y_anom[:n_sub]
        preds = []
        for _ in range(2):
            f1.fijar_semilla(cfg.semilla)
            est = _crear_estimador("LightGBM", c2.params("LightGBM"), cfg.semilla)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est.fit(Xs, ys)
            preds.append(est.predict(X_control[:, _idx(cols_p, M)]))
        reg.check("F2-T05", "Dos reentrenamientos con semilla 42 producen predicciones idénticas bit a bit",
                  bool(np.array_equal(preds[0], preds[1])), f"{n_sub} filas")
        del Xs

    # ------------------------------------------------------------------ 5
    with crono.etapa("5. Predicción de ventanas (validación, prueba corregida y original)"):
        tablas = [predecir_ventanas(f1.Climatologia(), serie, art, cfg, manifiestos, "REF|Climatologia"),
                  predecir_ventanas(f1.PersistenciaDiaria(cfg.persistencia_dias_busqueda), serie, art, cfg,
                                    manifiestos, "REF|Persistencia_diaria")]
        for i, e in enumerate(especs, 1):
            prog("predict", i + 2, len(especs) + 2, "predicting windows")
            modo = "fuga_total" if e.escenario == "C1" else "causal"
            tablas.append(predecir_ventanas(modelos[e.id], serie, art, cfg, manifiestos, e.id, modo=modo))
        pred = pd.concat(tablas, ignore_index=True)
        escala = art.escala_mase["m24"]
        met = tabla_metricas(pred, escala, cfg)
        mvent = mae_por_ventana(pred)
        if not args.sin_c1:
            # Equivalencia del oráculo: ruta de entrenamiento (serie) = ruta de inferencia (contexto con fuga)
            ctx_f = f1.construir_contexto(serie, ctx_c.origen, cfg, art, modo="fuga_total", _permitir_fuga=True)
            cols_or = [f"{v}_fut_ORACULO" for v in VARS_ORACULO]
            a = construir_caracteristicas(ctx_f, art, c2, cols_or)
            b = oraculo_desde_serie(serie, ctx_f.fechas_validas)
            reg.check("F2-T06", "C1: columnas oráculo idénticas entre entrenamiento e inferencia",
                      bool(np.array_equal(a, b, equal_nan=True)))
        g = met[met["tramo"] == "global"].pivot(index="modelo", columns="conjunto", values="MAE")
        print(g.round(4).to_string())

    # ------------------------------------------------------------------ 6
    with crono.etapa("6. Test antifuga de los modelos de árboles (cadena completa)"):
        orig_eval, vistos = [], set()
        for conj, (vent, _) in manifiestos.items():
            for t0 in vent["origen_t0"]:
                t0 = pd.Timestamp(t0)
                if t0 not in vistos:
                    vistos.add(t0)
                    orig_eval.append((conj, t0))
        tablas_af = []
        for i, e in enumerate(familias):
            t = f1.verificar_antifuga(df_crudo, orig_eval, modelos[e.id], art, cfg, modo="causal")
            tablas_af.append(t)
            ok = bool(t["predicciones_identicas"].all() and t["prefijo_procesado_identico"].all())
            reg.check(f"F2-T{7 + i:02d}", f"Antifuga {e.id}: 720 predicciones idénticas bajo "
                      f"{len(cfg.corrupciones)} corrupciones × {len(orig_eval)} orígenes", ok,
                      f"{int(t['predicciones_identicas'].sum())}/{len(t)}")
        if not args.sin_c1:
            t = f1.verificar_antifuga(df_crudo, orig_eval, modelos[c1.id], art, cfg, modo="fuga_total")
            tablas_af.append(t)
            det = ~t["predicciones_identicas"]
            reg.check("F2-T11", "Control C1 (oráculo exógeno): el test antifuga detecta la fuga",
                      bool(det.groupby(t["origen_t0"]).any().all()),
                      f"detectada en {int(det.sum())}/{len(t)} casos")
        antifuga = pd.concat(tablas_af, ignore_index=True)

    # ------------------------------------------------------------------ 7
    with crono.etapa("7. Tablas: comparativa, ablación, precipitación, reconciliación, importancia"):
        tr_orden = ["global"] + [f"{a:03d}-{b:03d}" for a, b in cfg.tramos_horizonte]
        ids_principales = ["REF|Climatologia", "REF|Persistencia_diaria"] + [e.id for e in familias] \
            + ([] if args.sin_c1 else [c1.id])
        comparativa = met[met["modelo"].isin(ids_principales)].copy()
        comparativa["escenario"] = np.where(comparativa["modelo"].str.endswith("|C1"),
                                            "C1 diagnóstico NO operativo", "C0 operativo")
        abl = met[met["modelo"].isin([e.id for e in ablacion])].copy()
        etq = {e.id: e for e in ablacion}
        abl["viento"] = abl["modelo"].map(lambda m: etq[m].viento)
        abl["Tdep"] = abl["modelo"].map(lambda m: etq[m].tdep)
        abl["objetivo"] = abl["modelo"].map(lambda m: etq[m].objetivo)
        abl_ancha = abl.pivot_table(index=["viento", "Tdep", "objetivo", "modelo"],
                                    columns=["conjunto", "tramo"], values="MAE")
        abl_ancha = abl_ancha.reindex(columns=pd.MultiIndex.from_product(
            [list(manifiestos), tr_orden]), fill_value=np.nan)
        efectos = efectos_factoriales(met, ablacion)
        pre = met[met["modelo"].isin([e.id for e in precip])].copy()
        pre["politica_rr"] = pre["modelo"].str.split("|").str[4]
        ref_p2 = pre[pre["politica_rr"] == "P2"].set_index(["conjunto", "tramo"])["MAE"]
        pre["delta_MAE_vs_P2"] = pre.apply(lambda r: r["MAE"] - ref_p2.loc[(r["conjunto"], r["tramo"])], axis=1)
        # ventanas cuyo contexto (lookback) contiene RR faltante → donde P1 y P2 pueden diferir
        vent_rr = []
        for conj, (vent, _) in manifiestos.items():
            for _, w in vent.iterrows():
                t0 = pd.Timestamp(w["origen_t0"])
                hh = serie.loc[t0 - pd.Timedelta(hours=c2.lookback_h): t0 - pd.Timedelta(hours=1), "RR"]
                vent_rr.append({"conjunto": conj, "ventana_k": int(w["ventana_k"]), "origen_t0": t0,
                                "horas_RR_faltante_en_lookback": int(hh.isna().sum())})
        vent_rr = pd.DataFrame(vent_rr)
        # reconciliación con cifras previas
        recon_ids = list(dict.fromkeys([e.id for e in ablacion] + [e.id for e in familias] +
                                       ([] if args.sin_c1 else [c1.id]) +
                                       ["REF|Climatologia", "REF|Persistencia_diaria"]))
        rec = (met[(met["tramo"] == "global") & met["modelo"].isin(recon_ids)]
               .pivot(index="modelo", columns="conjunto", values="MAE").reindex(recon_ids))
        for v in c2.valores_previos:
            rec[f"Δ_vs_{v:.4f}_prueba_original"] = rec["prueba_original"] - v
        rec.insert(0, "descripcion", [etq[i].etiqueta_ablacion if i in etq else
                                      ("C1 oráculo exógeno (NO operativo)" if i.endswith("|C1") else i)
                                      for i in rec.index])
        # importancia de variables (LightGBM principal, ganancia)
        b = modelos[principal.id].estimador
        imp = pd.DataFrame({"variable": columnas_modelo(principal, c2),
                            "ganancia": b.feature_importance(importance_type="gain"),
                            "divisiones": b.feature_importance(importance_type="split")})
        imp["ganancia_rel"] = imp["ganancia"] / imp["ganancia"].sum()
        imp = imp.sort_values("ganancia", ascending=False).merge(
            dicc[["columna", "tipo", "factor"]], left_on="variable", right_on="columna", how="left"
        ).drop(columns="columna")
        hiper = pd.DataFrame([{"familia": f, "parametro": k, "valor": v,
                               "fuente": "manuscrito" if f != "RandomForest" else "propia (no documentada)"}
                              for f in ("LightGBM", "XGBoost", "CatBoost", "RandomForest")
                              for k, v in c2.params(f).items()])
        nl = dict(c2.lightgbm)
        hiper = pd.concat([hiper, pd.DataFrame([{
            "familia": "LightGBM", "parametro": "hojas_efectivas_max",
            "valor": min(nl["num_leaves"], 2 ** nl["max_depth"]),
            "fuente": f"derivado: min(num_leaves={nl['num_leaves']}, 2^max_depth={2 ** nl['max_depth']})"}])],
            ignore_index=True)
        print("\n  Ablación (MAE global, °C):")
        print(abl[abl["tramo"] == "global"].pivot(index="modelo", columns="conjunto", values="MAE")
              .round(4).to_string())
        print("\n  Efectos factoriales (MAE global; negativo = el nivel '+' reduce el error):")
        print(efectos[efectos["tramo"] == "global"].round(4).to_string(index=False))
        print("\n  Precipitación (MAE global):")
        print(pre[pre["tramo"] == "global"][["conjunto", "politica_rr", "MAE", "delta_MAE_vs_P2"]]
              .round(5).to_string(index=False))

    # ------------------------------------------------------------------ 8
    with crono.etapa("8. Exportación, manifiesto SHA-256 y ZIP"):
        ext = ".parquet" if f1.hay_parquet() else ".csv.gz"
        kw = {"index": False} if ext == ".parquet" else {"index": False, "compression": f1.GZIP_DETERMINISTA}
        archivos = [
            f1.guardar(pred, out / f"predicciones_largas{ext}", **kw),
            f1.guardar(met, out / "metricas_todas.csv", index=False),
            f1.guardar(mvent, out / "mae_por_ventana.csv", index=False),
            f1.guardar(comparativa, out / "tabla_comparativa_modelos.csv", index=False),
            f1.guardar(abl_ancha.reset_index(), out / "ablacion_2x2x2_mae.csv", index=False),
            f1.guardar(efectos, out / "ablacion_efectos_factoriales.csv", index=False),
            f1.guardar(pre, out / "precipitacion_P0_P1_P2.csv", index=False),
            f1.guardar(vent_rr, out / "precipitacion_ventanas_con_RR_faltante.csv", index=False),
            f1.guardar(rec.reset_index(), out / "reconciliacion_cifras_previas.csv", index=False),
            f1.guardar(imp, out / "importancia_LightGBM_principal.csv", index=False),
            f1.guardar(dicc, out / "diccionario_variables.csv", index=False),
            f1.guardar(hiper, out / "hiperparametros.csv", index=False),
            f1.guardar(info_df, out / "modelos_entrenados.csv", index=False),
            f1.guardar(antifuga, out / "test_antifuga_arboles.csv", index=False),
            f1.guardar(M.resumen, out / "resumen_matriz_entrenamiento.json"),
            f1.guardar({"config_f1": dataclasses.asdict(cfg), "config_f2": dataclasses.asdict(c2),
                        "versiones": versiones, "semilla": estado_semilla, "hilos": N_HILOS,
                        "csv": str(ruta_csv), "csv_sha256": sha_csv, "artefactos_sha256": sha_art,
                        "modo_rapido": args.rapido}, out / "config_entorno.json"),
        ]
        tabla_tests = reg.tabla()
        archivos.append(f1.guardar(tabla_tests, out / "tests_resultado.csv", index=False))

    tiempos = crono.tabla()
    archivos.append(f1.guardar(tiempos, out / "tiempos_ejecucion.csv", index=False))
    volatiles = set(f1.ARCHIVOS_VOLATILES) | {"modelos_entrenados.csv"}
    manifiesto = {"version": VERSION, "csv_entrada": {"ruta": str(ruta_csv), "sha256": sha_csv},
                  "archivos": {p.name: {"sha256": f1.sha256_archivo(p), "bytes": p.stat().st_size,
                                        "volatil": p.name in volatiles} for p in archivos},
                  "nota": "volatil=true: tiempos de pared, versiones u origen caché/entrenado."}
    p_sha = f1.guardar(manifiesto, out / "manifiesto_sha256.json")
    zip_path = raiz / f"C17_RutaC_{out.name}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in archivos + [p_sha]:
            z.write(p, arcname=f"{out.name}/{p.name}")
    print(f"[SAVE] {zip_path.name} ({f1.tam_legible(zip_path.stat().st_size)})")

    print("\n" + "=" * 78)
    print("RESUMEN DE TESTS")
    print(tabla_tests[["codigo", "estado", "test"]].to_string(index=False))
    print("\nTIEMPOS")
    print(tiempos.to_string(index=False))
    print(f"\n[{'OK' if reg.todos_pasan else 'FALLA'}] "
          f"{'TODOS LOS TESTS PASAN' if reg.todos_pasan else 'HAY TESTS FALLIDOS'}")
    print("=" * 78)
    return 0 if reg.todos_pasan else 1


if __name__ == "__main__":
    codigo = main()
    if "ipykernel" not in sys.modules:
        sys.exit(codigo)

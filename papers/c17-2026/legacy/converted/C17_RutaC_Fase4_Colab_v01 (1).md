# C17-2026 · Ruta C (Evaluación Corregida) · Fase 4 — Google Colab

**Evaluación estadística (Obs. 3, 4, 6, 7, 8), block bootstrap pareado y tablas reproducibles**

CPU estándar (no requiere GPU); ≈ 1 min. Usa la **misma carpeta** que las fases 1–3: lee las predicciones
combinadas de la Fase 3 y los artefactos de la Fase 1.

Salidas en `salidas/fase4_v01/`:
* `tablas/` — 8 tablas en CSV, 10 archivos LaTeX (booktabs, listos para `elsarticle`) y un libro Excel.
* `figuras/` — Fig15–Fig21 (PNG 300 ppp + PDF vectorial + CSV de datos) y el cuadernillo `figuras_C17_fase4.pdf`.

**Especificación principal:** unidad de inferencia = origen (12 ventanas independientes de 720 h);
DM con corrección HLN y Wilcoxon exacta sobre las 12 medias por ventana; block bootstrap pareado
(B = 5000, bloques de 24/72/168 h que no cruzan ventanas) y bootstrap por ventanas. Un p ≥ 0.05 se
informa como falta de evidencia, nunca como equivalencia.

```python
# ===================== CELDA 1 · PARÁMETROS =====================
USAR_DRIVE = True
CARPETA_DRIVE = "C17_2026_RutaC"        # la misma que en las fases 1-3
NOMBRE_CSV = "IGP_EstacionEMA_data_2018_2025.csv"
B_BOOTSTRAP = 5000
DESCARGAR_ZIP = True
```

```python
# ===================== CELDA 2 · ENTORNO =====================
import sys, os, platform, importlib, subprocess
from pathlib import Path
for mod in ("openpyxl",):
    try:
        importlib.import_module(mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", mod], check=True)
import numpy as np, pandas as pd, scipy, matplotlib
print(f"Python {platform.python_version()} · pandas {pd.__version__} · numpy {np.__version__} · "
      f"scipy {scipy.__version__} · matplotlib {matplotlib.__version__}")
EN_COLAB = "google.colab" in sys.modules
if EN_COLAB and USAR_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    RAIZ = Path("/content/drive/MyDrive") / CARPETA_DRIVE
else:
    RAIZ = Path("/content" if EN_COLAB else ".") / CARPETA_DRIVE
SALIDA = RAIZ / "salidas"
for fase in ("fase1_v01", "fase2_v01", "fase3_v01"):
    print(f"  {fase}: {'encontrada' if (SALIDA / fase).is_dir() else 'NO encontrada (ejecuta antes ese notebook)'}")
```

```python
# ===================== CELDA 3 · CSV (verificación de artefactos) =====================
candidatos = [RAIZ / NOMBRE_CSV, Path("/content") / NOMBRE_CSV, Path(NOMBRE_CSV),
              Path("/content/drive/MyDrive") / NOMBRE_CSV]
CSV = next((p for p in candidatos if p.is_file()), None)
print("CSV:", CSV if CSV else "no encontrado (F4-T00 se omitirá; la escala MASE se toma del JSON de la Fase 1)")
```

```python
%%writefile c17_fase1_v01.py
# -*- coding: utf-8 -*-
"""
==============================================================================
C17-2026 · Ruta C (Evaluación Corregida) · FASE 1
Ingesta, control de calidad, manifiesto temporal de ventanas y test antifuga
==============================================================================
Proyecto : Subseasonal Air Temperature Forecasting in the Central Andes via
           Thermal Anomaly Decomposition, Gradient Boosting Models, LSTM, and
           Temporal Fusion Transformer
Estación : Huayao (Observatorio de Huancayo, IGP) · Junín, Perú · 3329 m s.n.m.
           -12.0401, -75.32049 · serie horaria 2018-01-01 00:00 → 2025-12-31 23:00
Versión  : fase1_v01

Observaciones de revisión abordadas en esta fase
-----------------------------------------------
Obs. 1-2 : prevención de fuga de información. Toda predicción se construye a
           partir de un ContextoPronostico cuyo bloque histórico satisface
           ts <= t0 - 1 h; el bloque futuro sólo contiene calendario
           determinista y climatología ajustada en entrenamiento.
           Test automático: corromper los datos crudos con ts >= t0 (NaN,
           valores aleatorios plausibles, extremos, permutación, truncamiento)
           NO altera ninguna de las 720 predicciones (igualdad bit a bit),
           ejecutando la cadena completa crudo → QC → derivadas → contexto →
           predicción. Controles negativos (fuga en t0 y oráculo) demuestran
           que el test tiene potencia para detectar fugas.
Obs. 5   : manifiesto temporal estricto y auditable (entrenamiento,
           validación 2024 y prueba 2025 con orígenes cada 30 días; calendario
           original día 1 de cada mes sólo para contraste).

Convenciones
------------
* Marcas de tiempo locales UTC-5 sin información de zona (naive). La hora
  local se valida empíricamente con el ciclo diurno de TT.
* fecha_valida = origen + (h - 1) horas, h ∈ {1..H}; h = 1 ⇔ t0.
* Última observación permitida para un origen t0: t0 - 1 h.
* Viento: DD = dirección DESDE la que sopla (convención OMM, grados desde el
  norte en sentido horario) → u = -FF·sin(DD), v = -FF·cos(DD).
* Punto de rocío: Magnus con coeficientes de Alduchov & Eskridge (1996)
  a = 17.625, b = 243.04 °C. T_dep = TT - Td (>= 0).
* Las banderas de QC que MODIFICAN valores son puntuales (causales). Las
  banderas que miran t+1 (pico bilateral) son sólo informativas, quedan
  marcadas como no causales y no pueden usarse como variables en C0.

Uso
---
Local : python c17_fase1_v01.py --csv IGP_EstacionEMA_data_2018_2025.csv
Colab : subir el CSV (o montarlo desde Drive) y ejecutar la celda; los
        argumentos desconocidos del kernel se ignoran.
        Opciones: --drive (monta Google Drive y escribe allí la salida),
                  --descargar (descarga el ZIP al final).
Código de salida 0 si y sólo si todos los tests pasan.
==============================================================================
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import platform
import random
import sys
import time
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

VERSION = "fase1_v01"
T_INICIO_GLOBAL = time.perf_counter()

# ==============================================================================
# 0. CONFIGURACIÓN
# ==============================================================================
@dataclass(frozen=True)
class Config:
    # --- reproducibilidad -----------------------------------------------------
    semilla: int = 42
    # --- serie -------------------------------------------------------------------
    inicio_serie: str = "2018-01-01 00:00"
    fin_serie: str = "2025-12-31 23:00"
    zona_horaria: str = "UTC-5 (hora local, marcas naive)"
    longitud_estacion: float = -75.32049
    latitud_estacion: float = -12.0401
    altitud_m: int = 3329
    variables_crudas: Tuple[str, ...] = ("TT", "HR", "RR", "PP", "FF", "DD")
    # --- partición ---------------------------------------------------------------
    inicio_entrenamiento: str = "2018-01-01 00:00"
    fin_entrenamiento: str = "2023-12-31 23:00"
    inicio_validacion: str = "2024-01-01 00:00"
    inicio_prueba: str = "2025-01-01 00:00"
    n_origenes: int = 12
    paso_dias: int = 30
    horizonte: int = 720
    # --- ingeniería (consumida en fases 2-3; se fija aquí para el manifiesto) --
    contexto_horas: int = 360
    rezagos: Tuple[int, ...] = (1, 24, 72, 168, 360)
    lookback_contexto_horas: int = 720  # historia entregada al modelo (>= 360 + 360)
    persistencia_dias_busqueda: int = 7
    tramos_horizonte: Tuple[Tuple[int, int], ...] = (
        (1, 24), (25, 72), (73, 168), (169, 336), (337, 720))
    # --- QC: límites duros (puntuales -> NaN) -------------------------------------
    limites_duros: Tuple[Tuple[str, float, float], ...] = (
        ("TT", -15.0, 35.0),
        ("HR", 0.0, 100.0),
        ("RR", 0.0, 50.0),
        ("PP", 650.0, 720.0),
        ("FF", 0.0, 50.0),
        ("DD", 0.0, 360.0),
    )
    # --- QC: banderas blandas (sólo informativas) --------------------------------
    umbral_paso_TT: float = 8.0          # |ΔTT| °C/h (causal)
    umbral_pico_TT: float = 6.0          # pico bilateral °C (NO causal)
    min_repeticiones_plano: int = 4      # valores idénticos consecutivos de TT
    umbral_HR_baja: float = 5.0          # %
    umbral_RR_extrema: float = 15.0      # mm/h
    resolucion_pluviometro: float = 0.254  # mm (0.01 in)
    tol_resolucion: float = 1e-3
    # --- Magnus -------------------------------------------------------------------
    magnus_a: float = 17.625
    magnus_b: float = 243.04
    # --- climatología mes-hora (ajustada sólo en entrenamiento) ------------------
    variables_climatologia: Tuple[str, ...] = ("TT", "HR", "RR", "PP", "u", "v", "Tdep")
    # --- test antifuga --------------------------------------------------------------
    corrupciones: Tuple[str, ...] = (
        "nulos", "aleatorio_plausible", "extremo", "permutacion", "truncado")
    # --- salida -------------------------------------------------------------------
    dir_salida: str = "salidas_C17_RutaC"

    def ts(self, s: str) -> pd.Timestamp:
        return pd.Timestamp(s)

# ==============================================================================
# 1. UTILIDADES: semilla, tiempos, hashes, registro
# ==============================================================================
def fijar_semilla(semilla: int) -> Dict[str, str]:
    """Fija la semilla global en todas las bibliotecas presentes."""
    os.environ["PYTHONHASHSEED"] = str(semilla)
    random.seed(semilla)
    np.random.seed(semilla)
    estado = {"python_random": "ok", "numpy": "ok"}
    try:  # torch se usará en la fase 3; si ya está instalado se fija aquí
        import torch  # type: ignore
        torch.manual_seed(semilla)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(semilla)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        estado["torch"] = f"ok ({torch.__version__})"
    except Exception:
        estado["torch"] = "no instalado"
    return estado

class Cronometro:
    """Registra el tiempo de pared de cada etapa."""

    def __init__(self) -> None:
        self.registros: List[Dict[str, object]] = []

    @contextmanager
    def etapa(self, nombre: str):
        t0 = time.perf_counter()
        print(f"\n[ETAPA] {nombre} ...", flush=True)
        try:
            yield
        finally:
            dt = time.perf_counter() - t0
            self.registros.append({"etapa": nombre, "segundos": round(dt, 3)})
            print(f"[TIEMPO] {nombre}: {dt:.2f} s", flush=True)

    def tabla(self) -> pd.DataFrame:
        df = pd.DataFrame(self.registros)
        total = time.perf_counter() - T_INICIO_GLOBAL
        return pd.concat([df, pd.DataFrame([{"etapa": "TOTAL (pared)",
                                             "segundos": round(total, 3)}])],
                         ignore_index=True)

def sha256_archivo(ruta: Path, bloque: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        while True:
            b = f.read(bloque)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def sha256_dataframe(df: pd.DataFrame) -> str:
    """Hash canónico de contenido (índice + valores), independiente de la
    versión de pandas: pandas >= 3 usa datetime64[us] y pandas 2.x usa [ns],
    lo que altera pd.util.hash_pandas_object. Se normaliza a int64 ns
    little-endian y float64 little-endian con NaN canónico."""
    h = hashlib.sha256()
    h.update(",".join(map(str, df.columns)).encode())
    idx = df.index
    if isinstance(idx, pd.DatetimeIndex):
        h.update(np.asarray(idx.as_unit("ns").asi8, dtype="<i8").tobytes())
    else:
        h.update("|".join(map(str, idx)).encode())
    for c in df.columns:
        x = df[c]
        if pd.api.types.is_bool_dtype(x) or pd.api.types.is_numeric_dtype(x):
            a = x.to_numpy(dtype="float64", na_value=np.nan).astype("<f8")
            a[np.isnan(a)] = np.nan
            h.update(a.tobytes())
        else:
            h.update("|".join(map(str, x.tolist())).encode())
    return h.hexdigest()

GZIP_DETERMINISTA = {"method": "gzip", "mtime": 0}  # sin marca de tiempo en la cabecera
ARCHIVOS_VOLATILES = ("config_entorno.json", "tiempos_ejecucion.csv")

def sha256_artefactos(art: "ArtefactosEntrenamiento") -> str:
    h = hashlib.sha256()
    for v in sorted(art.clim):
        h.update(v.encode())
        h.update(np.ascontiguousarray(art.clim[v]).tobytes())
        h.update(np.ascontiguousarray(art.clim_n[v]).tobytes())
    h.update(json.dumps(art.escala_mase, sort_keys=True).encode())
    h.update(art.hash_bloque_entrenamiento.encode())
    return h.hexdigest()

def tam_legible(n: int) -> str:
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} TB"

def guardar(df_u_obj, ruta: Path, **kw) -> Path:
    """Guarda DataFrame (csv / csv.gz / parquet) o dict (json) e informa tamaño."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(df_u_obj, pd.DataFrame):
        if ruta.suffix == ".parquet":
            df_u_obj.to_parquet(ruta, **kw)
        else:
            df_u_obj.to_csv(ruta, **kw)
    else:
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump(df_u_obj, f, indent=2, ensure_ascii=False, default=str)
    print(f"[SAVE] {ruta.name} ({tam_legible(ruta.stat().st_size)})")
    return ruta

def hay_parquet() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except Exception:
        return False

# ==============================================================================
# 2. INGESTA
# ==============================================================================
COLUMNAS_ESPERADAS = ("FECHA_CORTE", "UBIGEO", "year", "month", "day", "hour",
                      "TT", "HR", "RR", "PP", "FF", "DD")

def leer_csv(ruta: Path) -> pd.DataFrame:
    """Lee el CSV del IGP y construye la marca de tiempo local (naive UTC-5).

    No reindexa ni aplica QC: devuelve la tabla cruda con columna 'ts'.
    Es el punto donde el test antifuga inyecta corrupciones.
    """
    df = pd.read_csv(ruta)
    faltan = [c for c in COLUMNAS_ESPERADAS if c not in df.columns]
    if faltan:
        raise ValueError(f"Columnas ausentes en el CSV: {faltan}")
    df["ts"] = pd.to_datetime(dict(year=df["year"], month=df["month"],
                                   day=df["day"], hour=df["hour"]))
    for c in ("TT", "HR", "RR", "PP", "FF", "DD"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    return df

def auditar_crudo(df: pd.DataFrame, cfg: Config) -> Dict[str, object]:
    """Auditoría estructural de la tabla cruda (antes de reindexar)."""
    malla = pd.date_range(cfg.inicio_serie, cfg.fin_serie, freq="h")
    presentes = pd.DatetimeIndex(df["ts"])
    return {
        "filas": int(len(df)),
        "horas_esperadas": int(len(malla)),
        "marcas_duplicadas": int(presentes.duplicated().sum()),
        "marcas_ausentes_en_malla": int(len(malla.difference(presentes))),
        "marcas_fuera_de_malla": int(len(presentes.difference(malla))),
        "monotona_creciente": bool(presentes.is_monotonic_increasing),
        "ts_min": str(presentes.min()),
        "ts_max": str(presentes.max()),
        "UBIGEO_unicos": sorted(map(int, df["UBIGEO"].unique())),
        "FECHA_CORTE_unicos": sorted(map(int, df["FECHA_CORTE"].unique())),
        "nan_por_variable": {c: int(df[c].isna().sum()) for c in cfg.variables_crudas},
    }

# ==============================================================================
# 3. REGULARIZACIÓN + CONTROL DE CALIDAD + VARIABLES DERIVADAS
# ==============================================================================
# Metadatos de cada bandera: si es causal (sólo usa t y anteriores) y si
# modifica el valor (-> NaN). Sólo las banderas causales pueden ser variables.
METADATOS_BANDERAS: Dict[str, Dict[str, object]] = {
    "ts_insertada":           {"causal": True,  "modifica": False,
                               "desc": "marca ausente en el CSV, insertada en la malla horaria"},
    "apagon_registrador":     {"causal": True,  "modifica": False,
                               "desc": "las 6 variables crudas faltan simultáneamente"},
    "fuera_limite_TT":        {"causal": True,  "modifica": True,  "desc": "TT fuera de límites físicos"},
    "fuera_limite_HR":        {"causal": True,  "modifica": True,  "desc": "HR fuera de [0, 100]"},
    "fuera_limite_RR":        {"causal": True,  "modifica": True,  "desc": "RR fuera de [0, 50] mm/h"},
    "fuera_limite_PP":        {"causal": True,  "modifica": True,  "desc": "PP fuera de límites"},
    "fuera_limite_FF":        {"causal": True,  "modifica": True,  "desc": "FF fuera de límites"},
    "fuera_limite_DD":        {"causal": True,  "modifica": True,  "desc": "DD fuera de [0, 360]"},
    "paso_TT":                {"causal": True,  "modifica": False, "desc": "|ΔTT| > umbral respecto a t-1"},
    "paso_TT_con_lluvia":     {"causal": True,  "modifica": False,
                               "desc": "paso_TT con RR > 0 en t-1 o t (enfriamiento convectivo plausible)"},
    "pico_TT_bilateral":      {"causal": False, "modifica": False,
                               "desc": "pico con reversión en t+1 (usa t+1: sólo auditoría)"},
    "plano_TT":               {"causal": True,  "modifica": False,
                               "desc": ">= N valores idénticos consecutivos de TT"},
    "HR_muy_baja":            {"causal": True,  "modifica": False, "desc": "HR < umbral"},
    "RR_extrema":             {"causal": True,  "modifica": False, "desc": "RR > umbral mm/h"},
    "RR_resolucion_atipica":  {"causal": True,  "modifica": False,
                               "desc": "RR > 0 no múltiplo de 0.254 mm (cambio de sensor/logger)"},
    "calma":                  {"causal": True,  "modifica": False, "desc": "FF == 0 (dirección indefinida)"},
}

def preparar_serie(df_crudo: pd.DataFrame, cfg: Config
                   ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Crudo → malla horaria → QC → derivadas.

    Devuelve (serie, banderas), ambos indexados por ts.
    Todas las operaciones que alteran valores son puntuales, de modo que el
    valor procesado en t depende sólo de la fila cruda en t.
    """
    crudo = df_crudo.copy()
    crudo = crudo.drop_duplicates(subset="ts", keep="first").set_index("ts").sort_index()
    inicio = pd.Timestamp(cfg.inicio_serie)
    # El fin de la malla lo fija el dato disponible (truncamiento real posible),
    # acotado por el fin nominal de la serie.
    fin = min(crudo.index.max(), pd.Timestamp(cfg.fin_serie))
    malla = pd.date_range(inicio, fin, freq="h", name="ts")
    insertadas = ~malla.isin(crudo.index)
    s = crudo.reindex(malla)[list(cfg.variables_crudas)].astype("float64")

    flags = pd.DataFrame(index=malla)
    flags["ts_insertada"] = insertadas
    flags["apagon_registrador"] = s.isna().all(axis=1).to_numpy()

    # --- límites duros (puntuales) -> NaN ------------------------------------------
    for var, lo, hi in cfg.limites_duros:
        x = s[var]
        fuera = x.notna() & ((x < lo) | (x > hi))
        flags[f"fuera_limite_{var}"] = fuera.to_numpy()
        s.loc[fuera, var] = np.nan

    tt = s["TT"]
    # --- paso causal ---------------------------------------------------------------
    d1 = tt - tt.shift(1)
    flags["paso_TT"] = (d1.abs() > cfg.umbral_paso_TT).to_numpy()
    lluvia_t_o_tm1 = (s["RR"].fillna(0) > 0) | (s["RR"].shift(1).fillna(0) > 0)
    flags["paso_TT_con_lluvia"] = (flags["paso_TT"] & lluvia_t_o_tm1.to_numpy())
    # --- pico bilateral (NO causal, sólo auditoría) --------------------------------
    d2 = tt.shift(-1) - tt
    pico = ((d1.abs() > cfg.umbral_pico_TT) & (d2.abs() > cfg.umbral_pico_TT)
            & (np.sign(d1) != np.sign(d2)))
    flags["pico_TT_bilateral"] = pico.to_numpy()
    # --- línea plana causal ----------------------------------------------------------
    igual = (tt.diff() == 0)
    racha = igual.groupby((~igual).cumsum()).cumsum()
    flags["plano_TT"] = (racha >= (cfg.min_repeticiones_plano - 1)).to_numpy()
    # --- otras banderas blandas ------------------------------------------------------
    flags["HR_muy_baja"] = (s["HR"] < cfg.umbral_HR_baja).to_numpy()
    rr = s["RR"]
    flags["RR_extrema"] = (rr > cfg.umbral_RR_extrema).to_numpy()
    resto = np.abs((rr / cfg.resolucion_pluviometro)
                   - np.round(rr / cfg.resolucion_pluviometro))
    flags["RR_resolucion_atipica"] = ((rr > 0) & (resto > cfg.tol_resolucion)).to_numpy()
    flags["calma"] = (s["FF"] == 0).to_numpy()
    flags = flags.fillna(False).astype(bool)

    # --- derivadas puntuales ---------------------------------------------------------
    theta = np.deg2rad(s["DD"])
    s["u"] = -s["FF"] * np.sin(theta)
    s["v"] = -s["FF"] * np.cos(theta)
    calma = s["FF"] == 0
    s.loc[calma, ["u", "v"]] = 0.0
    hr = s["HR"].clip(lower=0.1, upper=100.0)
    gamma = np.log(hr / 100.0) + cfg.magnus_a * s["TT"] / (cfg.magnus_b + s["TT"])
    s["Td"] = cfg.magnus_b * gamma / (cfg.magnus_a - gamma)
    s["Tdep"] = (s["TT"] - s["Td"]).clip(lower=0.0)
    # Máscaras de ausencia (puntuales; se usarán en P1/P2 de la fase 2)
    for var in ("TT", "HR", "RR", "PP", "FF", "DD"):
        s[f"falta_{var}"] = s[var].isna()
    s.index.name = "ts"
    return s, flags

def inventario_huecos(serie: pd.Series) -> pd.DataFrame:
    """Tramos consecutivos de NaN de una variable."""
    na = serie.isna().to_numpy()
    if not na.any():
        return pd.DataFrame(columns=["inicio", "fin", "horas"])
    idx = serie.index
    cambios = np.diff(np.concatenate([[0], na.astype(int), [0]]))
    ini = np.where(cambios == 1)[0]
    fin = np.where(cambios == -1)[0] - 1
    return pd.DataFrame({"inicio": idx[ini], "fin": idx[fin], "horas": fin - ini + 1})

def verificar_zona_horaria(serie: pd.DataFrame, cfg: Config) -> Dict[str, object]:
    """Contrasta el ciclo diurno de TT con la hora solar esperada en UTC-5."""
    ent = serie.loc[cfg.inicio_entrenamiento:cfg.fin_entrenamiento, "TT"]
    perfil = ent.groupby(ent.index.hour).mean()
    hmax, hmin = int(perfil.idxmax()), int(perfil.idxmin())
    # Mediodía solar medio (sin ecuación del tiempo) para el meridiano de UTC-5 (-75°)
    mediodia_solar = 12.0 + (-75.0 - cfg.longitud_estacion) * 4.0 / 60.0
    coherente = (12 <= hmax <= 16) and (3 <= hmin <= 7)
    return {
        "hora_maximo_TT": hmax, "hora_minimo_TT": hmin,
        "mediodia_solar_medio_local": round(mediodia_solar, 3),
        "perfil_diurno_TT": {int(k): round(float(v), 3) for k, v in perfil.items()},
        "coherente_con_UTC-5": bool(coherente),
    }

def resumen_qc(serie: pd.DataFrame, flags: pd.DataFrame, cfg: Config) -> Dict[str, object]:
    anual = (flags.groupby(flags.index.year).sum().astype(int))
    rr_atip = flags.index[flags["RR_resolucion_atipica"]]
    return {
        "conteo_banderas": {c: int(flags[c].sum()) for c in flags.columns},
        "metadatos_banderas": METADATOS_BANDERAS,
        "banderas_por_anio": {int(a): {c: int(v) for c, v in fila.items() if v}
                              for a, fila in anual.iterrows()},
        "nan_tras_qc": {c: int(serie[c].isna().sum()) for c in cfg.variables_crudas},
        "RR_resolucion_atipica_rango": ([str(rr_atip.min()), str(rr_atip.max())]
                                        if len(rr_atip) else None),
        "RR_maximo": {"valor": float(serie["RR"].max()),
                      "ts": str(serie["RR"].idxmax()),
                      "en_multiplos_de_0.254": round(float(serie["RR"].max() / 0.254), 4)},
        "Tdep_rango": [float(serie["Tdep"].min()), float(serie["Tdep"].max())],
    }

# ==============================================================================
# 4. MANIFIESTO TEMPORAL DE VENTANAS
# ==============================================================================
def origenes_calendario(cfg: Config, split: str, calendario: str) -> List[pd.Timestamp]:
    """Orígenes de pronóstico.

    corregido : 12 orígenes cada 30 días desde 1-ene del año del split.
    original  : día 1 de cada mes (sólo prueba 2025; contraste con el artículo).
    """
    if split == "validacion":
        if calendario != "corregido":
            raise ValueError("La validación sólo admite el calendario corregido.")
        base = pd.Timestamp(cfg.inicio_validacion)
    elif split == "prueba":
        base = pd.Timestamp(cfg.inicio_prueba)
    else:
        raise ValueError(split)
    if calendario == "corregido":
        return [base + pd.Timedelta(days=cfg.paso_dias * k) for k in range(cfg.n_origenes)]
    if calendario == "original":
        return [pd.Timestamp(year=base.year, month=m, day=1) for m in range(1, 13)]
    raise ValueError(calendario)

def fechas_validas(origen: pd.Timestamp, H: int) -> pd.DatetimeIndex:
    """fecha_valida = origen + (h - 1) h, h = 1..H."""
    return pd.DatetimeIndex(origen + pd.to_timedelta(np.arange(H), unit="h"), name="fecha_valida")

def tramo_de(h: np.ndarray, cfg: Config) -> np.ndarray:
    etiquetas = np.empty(len(h), dtype=object)
    for lo, hi in cfg.tramos_horizonte:
        etiquetas[(h >= lo) & (h <= hi)] = f"{lo:03d}-{hi:03d}"
    return etiquetas

def construir_manifiesto(cfg: Config, serie: pd.DataFrame, split: str, calendario: str
                         ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Manifiesto por ventana y manifiesto largo por (ventana, h)."""
    H = cfg.horizonte
    filas, largas = [], []
    origenes = origenes_calendario(cfg, split, calendario)
    previas: set = set()
    for k, t0 in enumerate(origenes):
        fv = fechas_validas(t0, H)
        y = serie["TT"].reindex(fv)
        ctx_ini = t0 - pd.Timedelta(hours=cfg.contexto_horas)
        ctx = serie["TT"].reindex(pd.date_range(ctx_ini, t0 - pd.Timedelta(hours=1), freq="h"))
        actuales = set(fv)
        solape_prev = len(actuales & previas)
        filas.append({
            "calendario": calendario, "split": split, "ventana_k": k,
            "id_ventana": f"{split[:3]}_{calendario[:4]}_{k:02d}",
            "origen_t0": t0, "ultima_obs_permitida": t0 - pd.Timedelta(hours=1),
            "fecha_valida_h1": fv[0], "fecha_valida_hH": fv[-1], "n_horas": H,
            "n_objetivo_valido": int(y.notna().sum()),
            "n_objetivo_faltante": int(y.isna().sum()),
            "contexto_inicio": ctx_ini, "n_contexto_faltante_TT": int(ctx.isna().sum()),
            "solape_con_ventanas_previas_h": solape_prev,
        })
        previas |= actuales
        h = np.arange(1, H + 1)
        largas.append(pd.DataFrame({
            "calendario": calendario, "split": split, "ventana_k": k,
            "origen_t0": t0, "h": h, "fecha_valida": fv, "tramo": tramo_de(h, cfg),
            "y_disponible": y.notna().to_numpy(),
        }))
    return pd.DataFrame(filas), pd.concat(largas, ignore_index=True)

def resumen_cobertura(largo: pd.DataFrame, anio: int) -> Dict[str, object]:
    fv = pd.DatetimeIndex(largo["fecha_valida"])
    unicas = fv.unique()
    anio_completo = pd.date_range(f"{anio}-01-01", f"{anio}-12-31 23:00", freq="h")
    no_cubiertas = anio_completo.difference(unicas)
    dias_no_cubiertos = sorted({str(d.date()) for d in no_cubiertas})
    return {
        "horas_totales": int(len(fv)), "horas_unicas": int(len(unicas)),
        "horas_solapadas": int(len(fv) - len(unicas)),
        "fecha_valida_min": str(unicas.min()), "fecha_valida_max": str(unicas.max()),
        "horas_del_anio_no_cubiertas": int(len(no_cubiertas)),
        "dias_no_cubiertos": dias_no_cubiertos if len(dias_no_cubiertos) <= 40
        else f"{len(dias_no_cubiertos)} días",
    }

# ==============================================================================
# 5. ARTEFACTOS AJUSTADOS EXCLUSIVAMENTE EN ENTRENAMIENTO
# ==============================================================================
@dataclass(frozen=True)
class ArtefactosEntrenamiento:
    clim: Dict[str, np.ndarray]        # var -> matriz 12 x 24 (mes-1, hora)
    clim_n: Dict[str, np.ndarray]      # conteos por celda
    escala_mase: Dict[str, float]      # MAE in-sample naive estacional (m=24) y naive (m=1)
    rango_entrenamiento: Tuple[str, str]
    n_filas_entrenamiento: int
    hash_bloque_entrenamiento: str
    rangos_variables: Dict[str, Tuple[float, float]]

    def lookup(self, var: str, idx: pd.DatetimeIndex) -> np.ndarray:
        return self.clim[var][idx.month.to_numpy() - 1, idx.hour.to_numpy()]

    def a_dict(self) -> Dict[str, object]:
        return {
            "rango_entrenamiento": list(self.rango_entrenamiento),
            "n_filas_entrenamiento": self.n_filas_entrenamiento,
            "hash_bloque_entrenamiento": self.hash_bloque_entrenamiento,
            "escala_mase": self.escala_mase,
            "rangos_variables": {k: list(v) for k, v in self.rangos_variables.items()},
            "climatologia_mes_hora": {v: np.round(m, 6).tolist() for v, m in self.clim.items()},
            "climatologia_conteos": {v: m.astype(int).tolist() for v, m in self.clim_n.items()},
        }

def ajustar_artefactos_entrenamiento(serie: pd.DataFrame, cfg: Config) -> ArtefactosEntrenamiento:
    """Climatología mes-hora, escala MASE y rangos: SÓLO con el bloque de entrenamiento."""
    ini, fin = pd.Timestamp(cfg.inicio_entrenamiento), pd.Timestamp(cfg.fin_entrenamiento)
    ent = serie.loc[ini:fin]
    if ent.index.max() > fin:
        raise AssertionError("El bloque de entrenamiento excede su fin declarado.")
    clim, clim_n = {}, {}
    for var in cfg.variables_climatologia:
        g = ent[var].groupby([ent.index.month, ent.index.hour])
        media, conteo = g.mean(), g.count()
        m = np.full((12, 24), np.nan)
        n = np.zeros((12, 24))
        for (mes, hora), val in media.items():
            m[mes - 1, hora] = val
            n[mes - 1, hora] = conteo.loc[(mes, hora)]
        if np.isnan(m).any():  # respaldo: media horaria global del entrenamiento
            respaldo = ent[var].groupby(ent.index.hour).mean().reindex(range(24)).to_numpy()
            filas, cols = np.where(np.isnan(m))
            m[filas, cols] = respaldo[cols]
        m.setflags(write=False)
        n.setflags(write=False)
        clim[var], clim_n[var] = m, n
    tt = ent["TT"]
    escala = {}
    for etiqueta, lag in (("m24", 24), ("m1", 1)):
        dif = (tt - tt.shift(lag)).abs().dropna()
        escala[etiqueta] = float(dif.mean())
        escala[f"n_pares_{etiqueta}"] = int(len(dif))
    rangos = {v: (float(ent[v].min()), float(ent[v].max())) for v in cfg.variables_crudas}
    return ArtefactosEntrenamiento(
        clim=clim, clim_n=clim_n, escala_mase=escala,
        rango_entrenamiento=(str(ini), str(fin)), n_filas_entrenamiento=int(len(ent)),
        hash_bloque_entrenamiento=sha256_dataframe(ent[list(cfg.variables_crudas)]),
        rangos_variables=rangos)

# ==============================================================================
# 6. CONTEXTO DE PRONÓSTICO (única vía de acceso a datos para un modelo)
# ==============================================================================
VARIABLES_OBSERVADAS = ("TT", "HR", "RR", "PP", "FF", "DD", "u", "v", "Td", "Tdep")
COLUMNAS_FUTURO_PERMITIDAS = frozenset(
    ["h", "mes", "hora", "dia_anio", "hora_sin", "hora_cos", "doy_sin", "doy_cos",
     "mes_sin", "mes_cos"] + [f"clim_{v}" for v in Config().variables_climatologia])

@dataclass(frozen=True)
class ContextoPronostico:
    origen: pd.Timestamp
    fechas_validas: pd.DatetimeIndex
    historia: pd.DataFrame          # observaciones con ts <= origen - 1 h (modo causal)
    futuro_conocido: pd.DataFrame   # calendario + climatología de entrenamiento
    modo: str = "causal"

    def __post_init__(self):
        if self.modo == "causal":
            if len(self.historia) and self.historia.index.max() >= self.origen:
                raise AssertionError("Contexto causal con observaciones en t >= t0.")
            prohibidas = set(self.futuro_conocido.columns) - COLUMNAS_FUTURO_PERMITIDAS
            if prohibidas:
                raise AssertionError(f"Columnas no permitidas en el futuro: {prohibidas}")

def futuro_conocido(fv: pd.DatetimeIndex, art: ArtefactosEntrenamiento) -> pd.DataFrame:
    """Covariables futuras deterministas: calendario + climatología de entrenamiento."""
    h = np.arange(1, len(fv) + 1)
    doy = fv.dayofyear.to_numpy()
    hora = fv.hour.to_numpy()
    mes = fv.month.to_numpy()
    f = pd.DataFrame({
        "h": h, "mes": mes, "hora": hora, "dia_anio": doy,
        "hora_sin": np.sin(2 * np.pi * hora / 24), "hora_cos": np.cos(2 * np.pi * hora / 24),
        "doy_sin": np.sin(2 * np.pi * doy / 365.25), "doy_cos": np.cos(2 * np.pi * doy / 365.25),
        "mes_sin": np.sin(2 * np.pi * (mes - 1) / 12), "mes_cos": np.cos(2 * np.pi * (mes - 1) / 12),
    }, index=fv)
    for v in art.clim:
        f[f"clim_{v}"] = art.lookup(v, fv)
    return f

def construir_contexto(serie: pd.DataFrame, origen: pd.Timestamp, cfg: Config,
                       art: ArtefactosEntrenamiento, modo: str = "causal",
                       _permitir_fuga: bool = False) -> ContextoPronostico:
    """Construye el contexto para el origen t0.

    modo='causal'      : historia con ts ∈ [t0 - lookback, t0 - 1 h]   (producción)
    modo='fuga_t0'     : error off-by-one, incluye t0                  (sólo control)
    modo='fuga_total'  : incluye todo el futuro observado              (sólo control)
    """
    if modo != "causal" and not _permitir_fuga:
        raise PermissionError("Modos con fuga sólo se permiten en los controles del test.")
    ini = origen - pd.Timedelta(hours=cfg.lookback_contexto_horas)
    obs = [c for c in serie.columns if c in VARIABLES_OBSERVADAS or c.startswith("falta_")]
    if modo == "causal":
        hist = serie.loc[(serie.index >= ini) & (serie.index < origen), obs]
    elif modo == "fuga_t0":
        hist = serie.loc[(serie.index >= ini) & (serie.index <= origen), obs]
    elif modo == "fuga_total":
        hist = serie.loc[serie.index >= ini, obs]
    else:
        raise ValueError(modo)
    fv = fechas_validas(origen, cfg.horizonte)
    return ContextoPronostico(origen=origen, fechas_validas=fv, historia=hist.copy(),
                              futuro_conocido=futuro_conocido(fv, art), modo=modo)

# ==============================================================================
# 7. MODELOS DE REFERENCIA (interfaz común para las fases 2-3)
# ==============================================================================
class ModeloPronostico:
    """Interfaz: predict(ctx) -> np.ndarray de forma (H,). Sólo ve el contexto."""
    nombre = "base"

    def predict(self, ctx: ContextoPronostico) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

class Climatologia(ModeloPronostico):
    nombre = "Climatologia_mes_hora"

    def predict(self, ctx: ContextoPronostico) -> np.ndarray:
        return ctx.futuro_conocido["clim_TT"].to_numpy(dtype="float64").copy()

class PersistenciaDiaria(ModeloPronostico):
    """ŷ(fv) = último TT observado a la misma hora del día (hasta N días atrás);
    si no existe, climatología de entrenamiento para esa fecha válida."""
    nombre = "Persistencia_diaria"

    def __init__(self, dias_busqueda: int = 7):
        self.dias_busqueda = dias_busqueda

    def predict(self, ctx: ContextoPronostico) -> np.ndarray:
        tt = ctx.historia["TT"]
        ultimo = ctx.historia.index.max()
        perfil = np.full(24, np.nan)
        for hd in range(24):
            t = ultimo - pd.Timedelta(hours=(ultimo.hour - hd) % 24)
            for _ in range(self.dias_busqueda):
                if t in tt.index and pd.notna(tt.loc[t]):
                    perfil[hd] = tt.loc[t]
                    break
                t -= pd.Timedelta(hours=24)
        pred = perfil[ctx.fechas_validas.hour.to_numpy()]
        clim = ctx.futuro_conocido["clim_TT"].to_numpy(dtype="float64")
        return np.where(np.isnan(pred), clim, pred)

class OraculoControl(ModeloPronostico):
    """Control negativo: lee TT 'futuro' de la historia. En modo causal sólo
    encuentra NaN (→ climatología); con fuga_total reproduce la observación."""
    nombre = "Oraculo_control"

    def predict(self, ctx: ContextoPronostico) -> np.ndarray:
        y = ctx.historia["TT"].reindex(ctx.fechas_validas).to_numpy(dtype="float64")
        return np.where(np.isnan(y), ctx.futuro_conocido["clim_TT"].to_numpy(), y)

# ==============================================================================
# 8. MÉTRICAS PUNTUALES (reutilizadas en la fase 4)
# ==============================================================================
def metricas_puntuales(y: np.ndarray, yhat: np.ndarray, escala_mase: float) -> Dict[str, float]:
    m = ~np.isnan(y) & ~np.isnan(yhat)
    e = yhat[m] - y[m]
    if e.size == 0:
        return {"n": 0, "MAE": np.nan, "RMSE": np.nan, "MBE": np.nan, "MASE": np.nan}
    mae = float(np.mean(np.abs(e)))
    return {"n": int(e.size), "MAE": mae, "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "MBE": float(np.mean(e)), "MASE": mae / escala_mase}

# ==============================================================================
# 9. CADENA COMPLETA Y TEST ANTIFUGA
# ==============================================================================
def corromper_crudo(df_crudo: pd.DataFrame, origen: pd.Timestamp, tipo: str,
                    art: ArtefactosEntrenamiento, cfg: Config, rng: np.random.Generator
                    ) -> pd.DataFrame:
    """Reemplaza los datos crudos con ts >= t0 (todas las variables observadas)."""
    d = df_crudo.copy()
    fut = (d["ts"] >= origen).to_numpy()
    n = int(fut.sum())
    if tipo == "truncado":
        return d.loc[~fut].reset_index(drop=True)
    for var in cfg.variables_crudas:
        if tipo == "nulos":
            nuevo = np.full(n, np.nan)
        elif tipo == "aleatorio_plausible":   # dentro del rango de entrenamiento: pasa el QC
            lo, hi = art.rangos_variables[var]
            nuevo = rng.uniform(lo, hi, n)
        elif tipo == "extremo":               # fuera de límites: el QC lo anula
            nuevo = np.full(n, 9999.0)
        elif tipo == "permutacion":           # valores reales reordenados: pasa el QC
            nuevo = rng.permutation(d.loc[fut, var].to_numpy())
        else:
            raise ValueError(tipo)
        d.loc[fut, var] = nuevo
    return d

def predecir_desde_crudo(df_crudo: pd.DataFrame, origen: pd.Timestamp,
                         modelo: ModeloPronostico, art: ArtefactosEntrenamiento,
                         cfg: Config, modo: str = "causal"
                         ) -> Tuple[np.ndarray, pd.DataFrame]:
    """Crudo → QC → derivadas → contexto → predicción (cadena completa)."""
    serie, _ = preparar_serie(df_crudo, cfg)
    ctx = construir_contexto(serie, origen, cfg, art, modo=modo,
                             _permitir_fuga=(modo != "causal"))
    pred = np.asarray(modelo.predict(ctx), dtype="float64")
    if pred.shape != (cfg.horizonte,):
        raise AssertionError(f"{modelo.nombre}: forma {pred.shape} != ({cfg.horizonte},)")
    return pred, serie

def verificar_antifuga(df_crudo: pd.DataFrame, origenes: Sequence[Tuple[str, pd.Timestamp]],
                       modelo: ModeloPronostico, art: ArtefactosEntrenamiento, cfg: Config,
                       modo: str = "causal") -> pd.DataFrame:
    """Para cada origen y corrupción compara (bit a bit) predicciones y el
    prefijo procesado t < t0 respecto de la ejecución con datos limpios.

    Los artefactos (climatología, escalas) se ajustaron UNA vez con datos
    limpios, como en despliegue: la corrupción ocurre 'antes de predecir'.
    """
    rng = np.random.default_rng(cfg.semilla)
    filas = []
    for split, t0 in origenes:
        ref, serie_ref = predecir_desde_crudo(df_crudo, t0, modelo, art, cfg, modo)
        pref_ref = serie_ref.loc[serie_ref.index < t0]
        for tipo in cfg.corrupciones:
            d = corromper_crudo(df_crudo, t0, tipo, art, cfg, rng)
            pred, serie_c = predecir_desde_crudo(d, t0, modelo, art, cfg, modo)
            iguales = bool(np.array_equal(ref, pred, equal_nan=True))
            dif = np.abs(ref - pred)
            pref_c = serie_c.loc[serie_c.index < t0]
            prefijo_igual = bool(pref_ref.shape == pref_c.shape and
                                 pref_ref.equals(pref_c))
            filas.append({
                "modelo": modelo.nombre, "modo_contexto": modo, "split": split,
                "origen_t0": t0, "corrupcion": tipo,
                "predicciones_identicas": iguales,
                "max_abs_dif": float(np.nanmax(dif)) if np.isfinite(dif).any() else 0.0,
                "n_h_distintas": int((~np.isclose(ref, pred, rtol=0, atol=0,
                                                  equal_nan=True)).sum()),
                "prefijo_procesado_identico": prefijo_igual,
                "n_pred_nan": int(np.isnan(pred).sum()),
            })
    return pd.DataFrame(filas)

# ==============================================================================
# 10. TESTS UNITARIOS
# ==============================================================================
class RegistroTests:
    def __init__(self) -> None:
        self.resultados: List[Dict[str, object]] = []

    def check(self, codigo: str, nombre: str, condicion: bool, detalle: str = "") -> bool:
        estado = "PASA" if condicion else "FALLA"
        self.resultados.append({"codigo": codigo, "test": nombre, "estado": estado,
                                "detalle": detalle})
        print(f"  [{'OK' if condicion else 'FALLA'}] {codigo} {nombre}"
              + (f" · {detalle}" if detalle else ""))
        return condicion

    def tabla(self) -> pd.DataFrame:
        return pd.DataFrame(self.resultados)

    @property
    def todos_pasan(self) -> bool:
        return all(r["estado"] == "PASA" for r in self.resultados)

def tests_estructura(reg: RegistroTests, audit: Dict[str, object], serie: pd.DataFrame,
                     zona: Dict[str, object], cfg: Config) -> None:
    reg.check("T01", "Malla horaria completa, única y monótona",
              audit["marcas_duplicadas"] == 0 and audit["marcas_ausentes_en_malla"] == 0
              and audit["monotona_creciente"] and len(serie) == audit["horas_esperadas"],
              f"{len(serie)} h")
    reg.check("T13", "Ciclo diurno coherente con hora local UTC-5", zona["coherente_con_UTC-5"],
              f"máx TT {zona['hora_maximo_TT']} h, mín {zona['hora_minimo_TT']} h, "
              f"mediodía solar ≈ {zona['mediodia_solar_medio_local']} h")
    ok = serie[["FF", "u", "v"]].dropna()
    err_ff = float(np.max(np.abs(np.hypot(ok["u"], ok["v"]) - ok["FF"])))
    tdv = serie[["TT", "Td", "Tdep"]].dropna()
    reg.check("T12", "Derivadas consistentes (|u,v| = FF; Td <= TT; Tdep >= 0)",
              err_ff < 1e-9 and bool((tdv["Td"] <= tdv["TT"] + 1e-9).all())
              and bool((tdv["Tdep"] >= 0).all()),
              f"max| |(u,v)| - FF | = {err_ff:.2e}")

def tests_manifiesto(reg: RegistroTests, manifiestos: Dict[str, Tuple[pd.DataFrame, pd.DataFrame]],
                     cfg: Config) -> None:
    H = cfg.horizonte
    # T02: identidad de fechas válidas
    ok = True
    for clave, (vent, largo) in manifiestos.items():
        g = largo.groupby("ventana_k")
        for k, b in g:
            t0 = b["origen_t0"].iloc[0]
            esperado = t0 + pd.to_timedelta(b["h"].to_numpy() - 1, unit="h")
            ok &= bool((pd.DatetimeIndex(b["fecha_valida"]) == esperado).all())
            ok &= bool(b["fecha_valida"].iloc[0] == t0 and b["h"].iloc[0] == 1 and len(b) == H)
        ok &= bool((vent["ultima_obs_permitida"] == vent["origen_t0"] - pd.Timedelta(hours=1)).all())
    reg.check("T02", "fecha_valida = origen + (h-1) h; h=1 ⇔ t0; última obs = t0 - 1 h", ok)

    # T03: calendario corregido de prueba
    v, l = manifiestos["prueba_corregido"]
    c = resumen_cobertura(l, 2025)
    reg.check("T03", "Prueba corregida: 12 ventanas, 8640 h únicas, sin solape, hasta 26-dic-2025 23:00",
              len(v) == 12 and c["horas_unicas"] == 8640 and c["horas_solapadas"] == 0
              and c["fecha_valida_min"] == "2025-01-01 00:00:00"
              and c["fecha_valida_max"] == "2025-12-26 23:00:00",
              f"únicas={c['horas_unicas']}, solape={c['horas_solapadas']}, fin={c['fecha_valida_max']}")

    # T04: calendario original
    if "prueba_original" in manifiestos:
        v, l = manifiestos["prueba_original"]
        c = resumen_cobertura(l, 2025)
        solape_feb_mar = int(v.loc[v["ventana_k"] == 2, "solape_con_ventanas_previas_h"].iloc[0])
        otros = int(v.loc[v["ventana_k"] != 2, "solape_con_ventanas_previas_h"].sum())
        reg.check("T04", "Prueba original: 8592 h únicas, 48 h solapadas sólo feb→mar",
                  c["horas_unicas"] == 8592 and c["horas_solapadas"] == 48
                  and solape_feb_mar == 48 and otros == 0,
                  f"únicas={c['horas_unicas']}, solape feb-mar={solape_feb_mar}")

    # T05: separación entrenamiento / validación / prueba
    v_val, l_val = manifiestos["validacion_corregido"]
    _, l_te = manifiestos["prueba_corregido"]
    fv_val = pd.DatetimeIndex(l_val["fecha_valida"])
    fv_te = pd.DatetimeIndex(l_te["fecha_valida"])
    fin_ent = pd.Timestamp(cfg.fin_entrenamiento)
    c_val = resumen_cobertura(l_val, 2024)
    reg.check("T05", "Validación ⊂ 2024, sin solape interno, disjunta de prueba; objetivos > fin de entrenamiento",
              fv_val.min() > fin_ent and fv_val.max() < pd.Timestamp(cfg.inicio_prueba)
              and fv_te.min() >= pd.Timestamp(cfg.inicio_prueba)
              and len(fv_val.intersection(fv_te)) == 0 and c_val["horas_solapadas"] == 0,
              f"val {fv_val.min()} → {fv_val.max()}")

def tests_contexto(reg: RegistroTests, serie: pd.DataFrame, art: ArtefactosEntrenamiento,
                   origenes: Sequence[Tuple[str, pd.Timestamp]], cfg: Config) -> None:
    ok, detalle = True, ""
    for _, t0 in origenes:
        ctx = construir_contexto(serie, t0, cfg, art)
        ok &= bool(ctx.historia.index.max() == t0 - pd.Timedelta(hours=1))
        ok &= bool(len(ctx.historia) == cfg.lookback_contexto_horas)
        ok &= set(ctx.futuro_conocido.columns) <= COLUMNAS_FUTURO_PERMITIDAS
        ok &= not (set(ctx.futuro_conocido.columns) & set(VARIABLES_OBSERVADAS))
    try:
        construir_contexto(serie, origenes[0][1], cfg, art, modo="fuga_t0")
        bloqueado = False
    except PermissionError:
        bloqueado = True
    reg.check("T06", "Contexto causal: max(historia) = t0 - 1 h; futuro sólo calendario/climatología; "
              "modos con fuga bloqueados", ok and bloqueado,
              f"{len(origenes)} orígenes, lookback {cfg.lookback_contexto_horas} h")

def test_artefactos_invariantes(reg: RegistroTests, df_crudo: pd.DataFrame,
                                art: ArtefactosEntrenamiento, cfg: Config) -> None:
    """Corromper todo lo posterior al entrenamiento no cambia los artefactos."""
    rng = np.random.default_rng(cfg.semilla)
    corte = pd.Timestamp(cfg.fin_entrenamiento) + pd.Timedelta(hours=1)
    h_ref = sha256_artefactos(art)
    oks = []
    for tipo in ("aleatorio_plausible", "nulos", "truncado"):
        d = corromper_crudo(df_crudo, corte, tipo, art, cfg, rng)
        s, _ = preparar_serie(d, cfg)
        oks.append(sha256_artefactos(ajustar_artefactos_entrenamiento(s, cfg)) == h_ref)
    reg.check("T07", "Climatología/escala MASE ajustadas sólo con entrenamiento (hash invariante "
              "al corromper 2024-2025)", all(oks), f"sha256={h_ref[:16]}…")

# ==============================================================================
# 11. PRINCIPAL
# ==============================================================================
def localizar_csv(arg: Optional[str]) -> Path:
    candidatos = [arg] if arg else []
    nombre = "IGP_EstacionEMA_data_2018_2025.csv"
    candidatos += [nombre, f"/content/{nombre}", f"/content/drive/MyDrive/{nombre}",
                   f"data/{nombre}"]
    for c in candidatos:
        if c and Path(c).is_file():
            return Path(c)
    raise FileNotFoundError(f"No se encontró el CSV. Probados: {candidatos}")

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="C17-2026 Ruta C · Fase 1")
    ap.add_argument("--csv", default=None, help="ruta al CSV del IGP")
    ap.add_argument("--salida", default=None, help="directorio raíz de salida")
    ap.add_argument("--calendario", choices=["corregido", "original", "ambos"], default="ambos",
                    help="calendario de prueba a manifestar/verificar")
    ap.add_argument("--drive", action="store_true", help="(Colab) montar Google Drive")
    ap.add_argument("--descargar", action="store_true", help="(Colab) descargar ZIP al final")
    args, _ = ap.parse_known_args(argv)

    cfg = Config()
    crono = Cronometro()
    reg = RegistroTests()
    en_colab = "google.colab" in sys.modules

    print("=" * 78)
    print(f"C17-2026 · Ruta C (Evaluación Corregida) · {VERSION}")
    print("=" * 78)

    with crono.etapa("0. Entorno y semilla"):
        estado_semilla = fijar_semilla(cfg.semilla)
        raiz = Path(args.salida) if args.salida else Path(cfg.dir_salida)
        if args.drive and en_colab:
            from google.colab import drive  # type: ignore
            drive.mount("/content/drive")
            raiz = Path("/content/drive/MyDrive") / cfg.dir_salida
        out = raiz / VERSION
        out.mkdir(parents=True, exist_ok=True)
        ruta_csv = localizar_csv(args.csv)
        sha_csv = sha256_archivo(ruta_csv)
        entorno = {
            "version_script": VERSION, "python": sys.version.split()[0],
            "plataforma": platform.platform(), "pandas": pd.__version__,
            "numpy": np.__version__, "semilla": estado_semilla, "colab": en_colab,
            "csv": str(ruta_csv), "csv_sha256": sha_csv,
            "csv_bytes": ruta_csv.stat().st_size,
        }
        print(f"[INFO] CSV: {ruta_csv} · sha256 {sha_csv[:16]}…")
        print(f"[INFO] Salida: {out.resolve()}")

    with crono.etapa("1. Ingesta y auditoría estructural"):
        df_crudo = leer_csv(ruta_csv)
        audit = auditar_crudo(df_crudo, cfg)
        for k, v in audit.items():
            print(f"  {k}: {v}")

    with crono.etapa("2. Control de calidad y variables derivadas"):
        serie, flags = preparar_serie(df_crudo, cfg)
        qc = resumen_qc(serie, flags, cfg)
        zona = verificar_zona_horaria(serie, cfg)
        huecos = inventario_huecos(serie["TT"])
        print("  Banderas:", {k: v for k, v in qc["conteo_banderas"].items() if v})
        print(f"  Huecos TT: {len(huecos)} tramos · máx {int(huecos['horas'].max())} h · "
              f"total {int(huecos['horas'].sum())} h")
        print(f"  RR resolución atípica en: {qc['RR_resolucion_atipica_rango']}")
        print(f"  RR máx: {qc['RR_maximo']}")
        tests_estructura(reg, audit, serie, zona, cfg)

    with crono.etapa("3. Manifiesto temporal de ventanas"):
        manifiestos = {"validacion_corregido": construir_manifiesto(cfg, serie, "validacion", "corregido"),
                       "prueba_corregido": construir_manifiesto(cfg, serie, "prueba", "corregido")}
        if args.calendario in ("original", "ambos"):
            manifiestos["prueba_original"] = construir_manifiesto(cfg, serie, "prueba", "original")
        cobertura = {}
        for clave, (vent, largo) in manifiestos.items():
            anio = 2024 if clave.startswith("validacion") else 2025
            cobertura[clave] = resumen_cobertura(largo, anio)
            cobertura[clave]["n_objetivo_valido"] = int(vent["n_objetivo_valido"].sum())
            cobertura[clave]["n_objetivo_faltante"] = int(vent["n_objetivo_faltante"].sum())
            print(f"  {clave}: {cobertura[clave]}")
        tests_manifiesto(reg, manifiestos, cfg)

    with crono.etapa("4. Artefactos ajustados sólo en entrenamiento"):
        art = ajustar_artefactos_entrenamiento(serie, cfg)
        print(f"  Filas entrenamiento: {art.n_filas_entrenamiento} · "
              f"escala MASE m24={art.escala_mase['m24']:.4f} °C, m1={art.escala_mase['m1']:.4f} °C")
        test_artefactos_invariantes(reg, df_crudo, art, cfg)

    origenes_eval: List[Tuple[str, pd.Timestamp]] = []
    for clave, (vent, _) in manifiestos.items():
        if clave == "prueba_original" and args.calendario == "corregido":
            continue
        if clave == "prueba_corregido" and args.calendario == "original":
            continue
        for t0 in vent["origen_t0"]:
            if (clave, t0) not in origenes_eval:
                origenes_eval.append((clave, pd.Timestamp(t0)))
    # orígenes únicos (el 1-ene-2025 coincide en ambos calendarios)
    vistos, unicos = set(), []
    for clave, t0 in origenes_eval:
        if t0 not in vistos:
            vistos.add(t0)
            unicos.append((clave, t0))
    origenes_eval = unicos

    with crono.etapa("5. Contexto causal"):
        tests_contexto(reg, serie, art, origenes_eval, cfg)

    with crono.etapa("6. Test antifuga (cadena completa crudo → predicción)"):
        tablas_af = []
        for modelo in (Climatologia(), PersistenciaDiaria(cfg.persistencia_dias_busqueda)):
            t = verificar_antifuga(df_crudo, origenes_eval, modelo, art, cfg, modo="causal")
            tablas_af.append(t)
            ok = bool(t["predicciones_identicas"].all() and t["prefijo_procesado_identico"].all())
            codigo = "T08" if isinstance(modelo, Climatologia) else "T09"
            reg.check(codigo, f"Antifuga {modelo.nombre}: 720 predicciones idénticas bit a bit "
                      f"bajo {len(cfg.corrupciones)} corrupciones × {len(origenes_eval)} orígenes", ok,
                      f"{int(t['predicciones_identicas'].sum())}/{len(t)} casos idénticos; "
                      f"prefijo QC idéntico {int(t['prefijo_procesado_identico'].sum())}/{len(t)}")
        # Controles negativos: el test debe DETECTAR la fuga
        t_c1 = verificar_antifuga(df_crudo, origenes_eval, PersistenciaDiaria(cfg.persistencia_dias_busqueda),
                                  art, cfg, modo="fuga_t0")
        t_c2 = verificar_antifuga(df_crudo, origenes_eval, OraculoControl(), art, cfg, modo="fuga_total")
        tablas_af += [t_c1, t_c2]
        for codigo, nombre, t in (("T10", "Control fuga off-by-one en t0 (Persistencia)", t_c1),
                                  ("T11", "Control oráculo con futuro completo", t_c2)):
            detectado = ~t["predicciones_identicas"]
            por_origen = detectado.groupby(t["origen_t0"]).any()
            obligatorias = t["corrupcion"].isin(["aleatorio_plausible", "extremo"])
            reg.check(codigo, f"{nombre}: el test detecta la fuga",
                      bool(por_origen.all()) and bool(detectado[obligatorias].all()),
                      f"detectada en {int(detectado.sum())}/{len(t)} casos; "
                      f"orígenes {int(por_origen.sum())}/{len(por_origen)}")
        tabla_antifuga = pd.concat(tablas_af, ignore_index=True)

    with crono.etapa("7. Verificación preliminar de referencias (Climatología, Persistencia)"):
        filas = []
        for clave, (vent, _) in manifiestos.items():
            for modelo in (Climatologia(), PersistenciaDiaria(cfg.persistencia_dias_busqueda)):
                for _, w in vent.iterrows():
                    t0 = pd.Timestamp(w["origen_t0"])
                    ctx = construir_contexto(serie, t0, cfg, art)
                    yhat = modelo.predict(ctx)
                    y = serie["TT"].reindex(ctx.fechas_validas).to_numpy()
                    h = np.arange(1, cfg.horizonte + 1)
                    for tramo in ["global"] + [f"{a:03d}-{b:03d}" for a, b in cfg.tramos_horizonte]:
                        m = np.ones_like(h, bool) if tramo == "global" else (tramo_de(h, cfg) == tramo)
                        r = metricas_puntuales(y[m], yhat[m], art.escala_mase["m24"])
                        filas.append({"conjunto": clave, "modelo": modelo.nombre,
                                      "ventana_k": int(w["ventana_k"]), "origen_t0": t0,
                                      "tramo": tramo, **r})
        ref_ventana = pd.DataFrame(filas)
        # Agregado ponderado por horas válidas (pooled) por conjunto/modelo/tramo
        agg = []
        for (c, mo, tr), g in ref_ventana.groupby(["conjunto", "modelo", "tramo"], sort=False):
            n = g["n"].to_numpy()
            agg.append({"conjunto": c, "modelo": mo, "tramo": tr, "n": int(n.sum()),
                        "MAE": float(np.sum(g["MAE"] * n) / n.sum()),
                        "RMSE": float(np.sqrt(np.sum(g["RMSE"] ** 2 * n) / n.sum())),
                        "MBE": float(np.sum(g["MBE"] * n) / n.sum()),
                        "MASE": float(np.sum(g["MASE"] * n) / n.sum())})
        ref_agregado = pd.DataFrame(agg)
        print(ref_agregado[ref_agregado["tramo"] == "global"]
              .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    with crono.etapa("8. Exportación, manifiesto SHA-256 y ZIP"):
        ext = ".parquet" if hay_parquet() else ".csv.gz"
        archivos: List[Path] = []
        serie_out = serie.copy()
        serie_out.insert(0, "split", np.where(serie_out.index <= pd.Timestamp(cfg.fin_entrenamiento),
                                              "entrenamiento",
                                              np.where(serie_out.index < pd.Timestamp(cfg.inicio_prueba),
                                                       "validacion", "prueba")))
        archivos.append(guardar(serie_out.reset_index(), out / f"serie_procesada{ext}",
                                **({"index": False} if ext == ".parquet" else
                                   {"index": False, "compression": GZIP_DETERMINISTA})))
        archivos.append(guardar(flags.reset_index(), out / "qc_banderas_horarias.csv.gz",
                                index=False, compression=GZIP_DETERMINISTA))
        archivos.append(guardar(huecos, out / "qc_huecos_TT.csv", index=False))
        archivos.append(guardar({"auditoria_cruda": audit, "qc": qc, "zona_horaria": zona},
                                out / "qc_resumen.json"))
        for clave, (vent, largo) in manifiestos.items():
            archivos.append(guardar(vent, out / f"manifiesto_ventanas_{clave}.csv", index=False))
            archivos.append(guardar(largo, out / f"manifiesto_horizontes_{clave}.csv.gz",
                                    index=False, compression=GZIP_DETERMINISTA))
        archivos.append(guardar(cobertura, out / "manifiesto_cobertura.json"))
        archivos.append(guardar({**art.a_dict(), "sha256_artefactos": sha256_artefactos(art)},
                                out / "artefactos_entrenamiento.json"))
        archivos.append(guardar(tabla_antifuga, out / "test_antifuga_detalle.csv", index=False))
        archivos.append(guardar(ref_ventana, out / "referencias_por_ventana.csv", index=False))
        archivos.append(guardar(ref_agregado, out / "referencias_agregado.csv", index=False))
        tabla_tests = reg.tabla()
        archivos.append(guardar(tabla_tests, out / "tests_resultado.csv", index=False))
        archivos.append(guardar({"config": dataclasses.asdict(cfg), "entorno": entorno},
                                out / "config_entorno.json"))

    tiempos = crono.tabla()
    archivos.append(guardar(tiempos, out / "tiempos_ejecucion.csv", index=False))
    manifiesto_sha = {
        "version": VERSION, "csv_entrada": {"ruta": str(ruta_csv), "sha256": sha_csv},
        "archivos": {p.name: {"sha256": sha256_archivo(p), "bytes": p.stat().st_size,
                              "volatil": p.name in ARCHIVOS_VOLATILES}
                     for p in archivos},
        "nota": "Los archivos con volatil=true contienen tiempos de pared o versiones del "
                "entorno; el resto debe reproducirse bit a bit con el mismo CSV y semilla.",
    }
    p_sha = guardar(manifiesto_sha, out / "manifiesto_sha256.json")
    zip_path = raiz / f"C17_RutaC_{VERSION}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in archivos + [p_sha]:
            z.write(p, arcname=f"{VERSION}/{p.name}")
    print(f"[SAVE] {zip_path.name} ({tam_legible(zip_path.stat().st_size)})")

    print("\n" + "=" * 78)
    print("RESUMEN DE TESTS")
    print(tabla_tests[["codigo", "estado", "test"]].sort_values("codigo").to_string(index=False))
    print("\nTIEMPOS")
    print(tiempos.to_string(index=False))
    estado = "TODOS LOS TESTS PASAN" if reg.todos_pasan else "HAY TESTS FALLIDOS"
    print(f"\n[{'OK' if reg.todos_pasan else 'FALLA'}] {estado}")
    print("=" * 78)

    if args.descargar and en_colab:
        from google.colab import files  # type: ignore
        files.download(str(zip_path))
    return 0 if reg.todos_pasan else 1

if __name__ == "__main__":
    codigo = main()
    if "ipykernel" not in sys.modules:  # en Colab/Jupyter no se cierra el kernel
        sys.exit(codigo)
```

```python
%%writefile c17_graficos_v01.py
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

def letra(ax, s: str) -> None:
    ax.set_title(f"({s})  " + ax.get_title(loc="left"), loc="left")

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
    fig, (a, b) = plt.subplots(2, 1, figsize=(ANCHO2, 82 * MM), height_ratios=[3.2, 1], sharex=True)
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
    a.set_title("Serie horaria de TT en Huayao (3329 m s. n. m.) y partición temporal", pad=22)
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
    fig, axs = plt.subplots(1, 2, figsize=(ANCHO2, 72 * MM), sharey=True)
    for ax, lista, titulo in ((axs[0], pa, "Redes vs. LightGBM y referencias"),
                              (axs[1], pb, "Familia de árboles")):
        _bandas_horizonte(ax)
        for m in lista:
            s = d[d["modelo"] == m]
            if s.empty:
                continue
            nombre, col, mk, ls = ESTILO.get(m, (m, TINTA2, "", "-"))
            ax.plot(s["dia"], s["MAE"], color=col, ls=ls, marker=mk or None, markersize=3,
                    markerfacecolor="white" if ls == "--" and mk else col, markeredgewidth=0.7,
                    lw=1.1 if m.startswith("REF") else 1.3, label=nombre, zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(0.7, 32)
        ax.set_xticks([1, 2, 3, 5, 7, 10, 14, 21, 30])
        ax.set_xticklabels(["1", "2", "3", "5", "7", "10", "14", "21", "30"])
        ax.minorticks_off()
        ax.set_xlabel("Día de anticipación (escala log.; cada día agrupa 24 h)")
        ax.set_title(titulo, pad=14)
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
    fig, (a, b) = plt.subplots(1, 2, figsize=(ANCHO2, 74 * MM), width_ratios=[1.05, 1])
    marcas = {"validacion_corregido": ("o", "white", TINTA2), "prueba_corregido": ("o", TINTA, TINTA),
              "prueba_original": ("D", TINTA3, TINTA3)}
    for c, (mk, fc, ec) in marcas.items():
        s = g[g["conjunto"] == c].set_index("modelo").reindex(orden)
        a.scatter(s["MAE"], range(len(orden))[::-1], marker=mk, s=22, facecolor=fc, edgecolor=ec, lw=0.9,
                  label=CONJUNTOS[c], zorder=3)
    a.set_yticks(range(len(orden)))
    a.set_yticklabels([desc(m) for m in orden][::-1], fontsize=6.6)
    a.set_xlabel("MAE global (°C)")
    a.set_title("MAE de las 8 configuraciones (LightGBM, C0, P2)")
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
    b.set_title("Efectos factoriales sobre el MAE (°C), prueba corregida")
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
```

```python
%%writefile c17_graficos_f4_v01.py
# -*- coding: utf-8 -*-
"""
C17-2026 · Ruta C · Figuras estadísticas de la Fase 4 (Fig15-Fig21).
Reutiliza estilo, paleta y marcadores de c17_graficos_v01 (cada modelo conserva su
color en todo el artículo). Cada figura: PNG 300 ppp + PDF vectorial + CSV de datos;
cuadernillo figuras_C17_fase4.pdf con leyendas.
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
        p = self.carpeta / "figuras_C17_fase4.pdf"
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
    filas = [("t de Student sobre 12 ventanas\n(DM-HLN)", r.media_ventanas, r.IC_t_inf, r.IC_t_sup),
             ("Bootstrap por ventanas\n(clúster, 12 orígenes)", r.dMAE, r.IC_cluster_inf, r.IC_cluster_sup)]
    filas += [(f"MBB dentro de ventanas\nL = {L} h", r.dMAE, r[f"IC_MBB{L}_inf"], r[f"IC_MBB{L}_sup"]) for L in c4.bloques]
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
    a.set_xlabel("ΔMAE = MAE(LightGBM) − MAE(TFT) (°C)\n← LightGBM mejor  |  TFT mejor →")
    a.grid(axis="y", visible=False)
    a.set_title("IC95 % de ΔMAE según el método")
    a.text(0.0, -0.36, f"DM-HLN: t₁₁ = {r.DM_HLN:.2f}, p = {r.p_DM_HLN:.3f} · Wilcoxon exacta: p = {r.p_Wilcoxon:.3f} · "
           f"{r.n_ventanas_A_mejor}/12 ventanas a favor de LightGBM", transform=a.transAxes, fontsize=6.3, color=g.TINTA2)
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
    b.set_xlabel("ΔMAE (°C) · IC95 % bootstrap por ventanas\n← LightGBM mejor  |  TFT mejor →")
    b.grid(axis="y", visible=False)
    b.set_title("Por tramo de horizonte")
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
        sig = "✓" if r.p_Holm < 0.05 else "·"
        ax.text(1.01, y, f"{sig} p Holm = {('<0.001' if r.p_Holm < 0.001 else f'{r.p_Holm:.3f}')}",
                transform=ax.get_yaxis_transform(), va="center", fontsize=6.3, color=g.TINTA if r.p_Holm < 0.05 else g.TINTA3)
    _cero(ax)
    ax.axhline(len(s) - 0.5 - sum(s.B != "REF|Climatologia"), color=g.EJE, lw=0.6)
    ax.set_yticks(range(len(s)))
    ax.set_yticklabels((s.A_nombre + " − " + s.B_nombre).tolist()[::-1], fontsize=6.6)
    ax.set_xlabel("ΔMAE = MAE(A) − MAE(B) (°C) · IC95 % bootstrap por ventanas")
    ax.grid(axis="y", visible=False)
    ax.set_title("Comparaciones secundarias (12 pruebas DM-HLN, ajuste de Holm)")
    fig.tight_layout()
    W.guardar(fig, "Fig16_comparaciones_secundarias", s,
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
        ax.text(len(dk) - 0.55, np.mean(dk), f"media {np.mean(dk):+.3f}", va="top", ha="right", fontsize=6.3,
                bbox=dict(fc="white", ec="none", pad=0.8), zorder=5)
        _cero(ax, vertical=False)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{o.day:02d}-{g.MESES_ES[o.month - 1]}" for o in p.origenes], rotation=60, ha="right",
                           fontsize=6.2)
        ax.set_title(f"LightGBM − {g.etq(b)}", fontsize=7.5)
        ax.grid(axis="x", visible=False)
        datos.append(pd.DataFrame({"comparacion": b, "ventana_k": x, "origen_t0": p.origenes, "d_media": dk}))
    axs[0].set_ylabel("Media de |e_A| − |e_B| en la ventana (°C)")
    for i, ax in enumerate(axs):
        g.letra(ax, "ab"[i])
    fig.legend(handles=[matplotlib.patches.Patch(color="#2a78d6", label="ventana a favor de LightGBM"),
                        matplotlib.patches.Patch(color="#eb6834", label="ventana a favor del TFT")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    W.guardar(fig, "Fig17_diferencias_por_ventana", pd.concat(datos, ignore_index=True),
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
    ax.set_xlabel("Tramo de horizonte")
    ax.set_ylabel("MAE (°C) · IC95 % por ventanas")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=5)
    ax.set_title("MAE por tramo con incertidumbre entre orígenes (prueba corregida)")
    W.guardar(fig, "Fig18_MAE_por_tramo_con_IC", s,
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
    axs[0].set_ylabel("PICP (P10–P90) · IC95 %")
    axs[1].set_ylabel("Pérdida cuantílica media (°C) · IC95 %")
    axs[0].set_title("Cobertura del intervalo P10–P90")
    axs[1].set_title("Pérdida cuantílica (P10, P50, P90)")
    for i, ax in enumerate(axs):
        ax.set_xticks(x)
        ax.set_xticklabels([TR_ETQ[t] for t in TRAMOS], rotation=30, ha="right")
        ax.grid(axis="x", visible=False)
        g.letra(ax, "ab"[i])
    axs[1].legend(loc="upper right")
    fig.tight_layout()
    W.guardar(fig, "Fig19_TFT_probabilistico_con_IC", s,
              "Métricas probabilísticas del TFT por tramo (Obs. 8) con IC95 % por bootstrap de ventanas: (a) cobertura "
              "del intervalo P10–P90 frente al nominal 0.80; (b) pérdida cuantílica media.")

def fig20_dm_hac(W, curva: pd.DataFrame, comp_p: pd.DataFrame, L_nw: int):
    fig, ax = plt.subplots(figsize=(g.ANCHO2, 66 * g.MM))
    ax.axhspan(-1.96, 1.96, color="#f3f2ee", lw=0, zorder=0)
    ax.text(1.1, 1.85, "|z| < 1.96 (no significativo al 5 %)", fontsize=6.3, color=g.TINTA2, va="top")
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
    ax.set_xlabel("Ancho de banda HAC L (h, escala log.) · autocovarianzas sólo dentro de cada ventana")
    ax.set_ylabel("Estadístico DM horario (z)")
    ax.grid(axis="x", visible=False)
    ax.legend(handles=ax.get_legend_handles_labels()[0] +
              [Line2D([], [], marker="*", ls="", color=g.TINTA2, markersize=8, label="t por ventanas (DM-HLN)")],
              loc="lower left")
    ax.set_title("Sensibilidad del DM horario a la dependencia serial (Obs. 3)")
    W.guardar(fig, "Fig20_DM_sensibilidad_ancho_de_banda", curva,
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
        et = {"A_viento": "A viento", "B_Tdep": "B T_dep", "C_anomalia": "C anomalía", "AB": "A×B", "AC": "A×C",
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
        a.set_xlabel("Efecto sobre el MAE (°C) · IC95 % por ventanas")
        a.grid(axis="y", visible=False)
        datos.append(s.assign(panel="a_ablacion"))
    a.set_title("Ablación 2×2×2 (LightGBM), MAE global")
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
        b.set_xlabel("ΔMAE frente a P2 (°C) · IC95 % por ventanas")
        b.grid(axis="y", visible=False)
        b.legend(loc="lower right")
    b.set_title("Política de precipitación")
    g.letra(b, "b")
    fig.tight_layout()
    W.guardar(fig, "Fig21_ablacion_y_precipitacion_con_IC", pd.concat(datos, ignore_index=True) if datos else pd.DataFrame(),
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
```

```python
%%writefile c17_fase4_v01.py
# -*- coding: utf-8 -*-
"""
==============================================================================
C17-2026 · Ruta C (Evaluación Corregida) · FASE 4
Evaluación estadística, block bootstrap pareado y tablas reproducibles
==============================================================================
Entradas: salidas de las fases 1-3 en la misma carpeta (--salida):
  fase3_v01/predicciones_combinadas_fases2_3.(parquet|csv.gz)   ← todas las predicciones
  fase1_v01/artefactos_entrenamiento.json                      ← escala MASE
  fase3_v01/metricas_puntuales_todas.csv                       ← control de consistencia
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c17_fase1_v01 as f1  # noqa: E402

VERSION = "fase4_v01"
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
    for i0 in range(0, B, lote):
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
# 4. EXPORTACIÓN DE TABLAS (CSV + LaTeX booktabs + XLSX)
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
    lineas = [r"% Generado por c17_fase4_v01.py — requiere \usepackage{booktabs}",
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
    ap.add_argument("--salida", default="salidas_C17_RutaC")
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
    out = raiz / (VERSION + (f"_B{c4.B}" if c4.B != 5000 else ""))
    (out / "tablas").mkdir(parents=True, exist_ok=True)
    H = cfg.horizonte
    tramos = ["global"] + [f"{a:03d}-{b:03d}" for a, b in cfg.tramos_horizonte]
    print("=" * 78 + f"\nC17-2026 · Ruta C · {VERSION} · B = {c4.B} · bloques {c4.bloques}\n" + "=" * 78)

    with crono.etapa("0. Entradas y consistencia con las fases 1-3"):
        f1.fijar_semilla(c4.semilla)
        pred = _leer_largo(raiz / "fase3_v01" / "predicciones_combinadas_fases2_3")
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
        met3 = pd.read_csv(raiz / "fase3_v01" / "metricas_puntuales_todas.csv")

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

    with crono.etapa("6. Tablas reproducibles (CSV + LaTeX + XLSX)"):
        T = out / "tablas"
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
        tabs["T1_metricas_puntuales_IC"] = met
        tabla_latex(t1_txt[["Modelo", "MAE global", "MAE 001-024", "MAE 025-072", "MAE 073-168", "MAE 169-336",
                            "MAE 337-720"]], T / "T1_MAE_por_tramo_IC.tex",
                    "MAE (°C) e IC95 % por bootstrap de ventanas, prueba 2025 (calendario corregido)", "tab:mae_tramos",
                    "l" + "c" * 6, "IC95 percentil, B = 5000, remuestreo de los 12 orígenes. Tramos en horas de anticipación.")
        tabla_latex(t1_txt[["Modelo", "RMSE", "MBE", "MASE"]], T / "T1b_RMSE_MBE_MASE.tex",
                    "RMSE, MBE (°C) y MASE globales, prueba 2025 (calendario corregido)", "tab:metricas_globales",
                    nota=f"MASE: MAE dividido por el MAE in-sample del pronóstico ingenuo estacional (m = 24) en "
                         f"entrenamiento ({escala:.4f} °C).")
        # T2 probabilísticas
        tabs["T2_probabilisticas_TFT_IC"] = prob
        p2 = prob[(prob.conjunto == "prueba_corregido")].copy()
        t2 = pd.DataFrame({"Modelo": p2["modelo_nombre"], "Tramo": p2["tramo"],
                           "PICP (nominal 0.80)": [fmt_ic(a, b, c) for a, b, c in zip(p2.PICP, p2.PICP_IC_inf, p2.PICP_IC_sup)],
                           "MPIW (°C)": [fmt_ic(a, b, c, 2) for a, b, c in zip(p2.MPIW, p2.MPIW_IC_inf, p2.MPIW_IC_sup)],
                           "y < P10": [f"{v:.3f}" for v in p2.frac_bajo_P10],
                           "y > P90": [f"{v:.3f}" for v in p2.frac_sobre_P90],
                           "QL media": [fmt_ic(a, b, c) for a, b, c in zip(p2.QL_media, p2.QL_media_IC_inf, p2.QL_media_IC_sup)]})
        tabla_latex(t2, T / "T2_TFT_probabilistico.tex", "Evaluación probabilística del TFT por tramo de horizonte "
                    "(prueba corregida)", "tab:tft_prob", "llccccc",
                    "PICP: cobertura empírica del intervalo P10–P90; MPIW: ancho medio; QL: pérdida cuantílica media de "
                    "P10, P50 y P90. IC95 por bootstrap de ventanas.")
        # T3 principal
        tabs["T3_comparacion_principal"] = comp_p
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
        tabla_latex(t3b, T / "T3b_LightGBM_vs_TFT_por_tramo.tex", "Comparación LightGBM vs TFT por tramo de horizonte",
                    "tab:lgbm_tft_tramos", "llrcccc", "Análisis por tramo descriptivo (sin ajuste por multiplicidad).")
        # T4 secundarias
        tabs["T4_comparaciones_secundarias"] = sec
        s4 = sec[(sec.conjunto == "prueba_corregido") & (sec.tramo == "global")]
        t4 = pd.DataFrame({"Comparación (A − B)": s4.A_nombre + " − " + s4.B_nombre,
                           "ΔMAE (°C)": s4.dMAE.map(lambda v: f"{v:+.4f}"),
                           "IC95 ventanas": [f"[{a:+.3f}, {b:+.3f}]" for a, b in zip(s4.IC_cluster_inf, s4.IC_cluster_sup)],
                           "t (DM-HLN)": s4.DM_HLN.map(lambda v: f"{v:.2f}"), "p": s4.p_DM_HLN.map(fmt_p),
                           "p Holm": s4.p_Holm.map(fmt_p), "p Wilcoxon": s4.p_Wilcoxon.map(fmt_p)})
        tabla_latex(t4, T / "T4_comparaciones_secundarias.tex", "Comparaciones secundarias, prueba 2025 (corregido), "
                    "MAE global", "tab:secundarias", "lrccccc", "Holm sobre las 12 pruebas DM-HLN de la familia.")
        # T5 ablación
        tabs["T5_ablacion_efectos_IC"] = abl
        if not abl.empty:
            a5 = abl[(abl.conjunto == "prueba_corregido") & (abl.tramo == "global")]
            t5 = pd.DataFrame({"Efecto": a5.efecto, "Estimación (°C)": a5.estimacion.map(lambda v: f"{v:+.4f}"),
                               "IC95 ventanas": [f"[{a:+.4f}, {b:+.4f}]" for a, b in zip(a5.IC_inf, a5.IC_sup)],
                               "t (HLN)": a5.t_HLN.map(lambda v: f"{v:.2f}"), "p": a5.p_HLN.map(fmt_p),
                               "p Holm": a5.p_Holm.map(fmt_p), "MDE80 (°C)": a5.MDE_80.map(lambda v: f"{v:.4f}")})
            tabla_latex(t5, T / "T5_ablacion_efectos.tex", "Efectos factoriales de la ablación 2×2×2 en LightGBM "
                        "(MAE global, prueba corregida)", "tab:ablacion", "lrccccc",
                        "Efecto = MAE medio con el nivel '+' − MAE medio con el nivel '−' (A: viento, B: T_dep, C: objetivo "
                        "en anomalía). Negativo: el nivel '+' reduce el error.")
        # T6 precipitación
        tabs["T6_precipitacion_IC"] = prec
        if not prec.empty:
            p6 = prec[(prec.tramo == "global")]
            t6 = pd.DataFrame({"Conjunto": p6.conjunto, "Política − P2": p6.politica,
                               "ΔMAE (°C)": p6.dMAE.map(lambda v: f"{v:+.4f}"),
                               "IC95 ventanas": [f"[{a:+.4f}, {b:+.4f}]" for a, b in zip(p6.IC_cluster_inf, p6.IC_cluster_sup)],
                               "p DM-HLN": p6.p_DM_HLN.map(fmt_p), "p Holm": p6.p_Holm.map(fmt_p),
                               "p Wilcoxon": p6.p_Wilcoxon.map(fmt_p)})
            tabla_latex(t6, T / "T6_precipitacion.tex", "Sensibilidad a la política de precipitación (LightGBM, "
                        "mismos orígenes), MAE global", "tab:precipitacion", "llrcccc")
        # T7 sensibilidad del DM horario al ancho de banda
        tabs["T7_DM_HAC_ancho_de_banda"] = curva
        t7 = sel.pivot_table(index="etiqueta_L", columns="B", values="z_DM_HAC", aggfunc="first")
        t7 = t7.reset_index().rename(columns={"etiqueta_L": "Ancho de banda"})
        orden_L = ["L = 0 h", "Newey–West automático", "L = 24 h", "L = 72 h", "L = 168 h", f"L = {H - 1} h"]
        t7["_o"] = t7["Ancho de banda"].map({k: i for i, k in enumerate(orden_L)})
        t7 = t7.sort_values("_o").drop(columns="_o")
        for c in t7.columns[1:]:
            t7[c] = t7[c].map(lambda v: f"{v:.2f}")
        tabla_latex(t7, T / "T7_DM_horario_ancho_banda.tex", "DM horario con varianza HAC dentro de ventanas: "
                    "sensibilidad al ancho de banda (estadístico z)", "tab:dm_hac", nota=
                    f"Newey–West automático: L = {L_nw} h. Las autocovarianzas no cruzan ventanas. Con L pequeño el "
                    "estadístico ignora la dependencia de los errores de un mismo origen y sobrestima la significancia.")
        # T8 reconciliación (prueba original)
        rec = met[(met.conjunto == "prueba_original") & (met.tramo == "global")].copy()
        for v in (1.1680, 1.4255, 1.2935):
            rec[f"dif_vs_{v:.4f}"] = rec["MAE"] - v
        tabs["T8_reconciliacion"] = rec
        t8 = pd.DataFrame({"Modelo": rec.modelo_nombre,
                           "MAE calendario original (°C)": [fmt_ic(a, b, c) for a, b, c in zip(rec.MAE, rec.MAE_IC_inf, rec.MAE_IC_sup)]})
        tabla_latex(t8, T / "T8_reconciliacion.tex", "MAE en la prueba 2025 con el calendario original del "
                    "artículo, frente a las cifras previas (1.1680, 1.4255 y 1.2935 °C)", "tab:reconciliacion", "lc",
                    "LightGBM C1 usa exógenas observadas en la fecha válida: diagnóstico no operativo.")
        archivos = []
        for k, df in tabs.items():
            archivos.append(f1.guardar(df, T / f"{k}.csv", index=False))
        resumen = [{"tabla": k, "filas": len(v), "archivo_csv": f"{k}.csv"} for k, v in tabs.items()]
        xlsx = T / "C17_RutaC_tablas_fase4.xlsx"
        with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
            pd.DataFrame(resumen).to_excel(w, sheet_name="indice", index=False)
            for k, df in tabs.items():
                d = df.copy()
                for c in d.columns:
                    if pd.api.types.is_datetime64_any_dtype(d[c]):
                        d[c] = d[c].astype(str)
                d.to_excel(w, sheet_name=k[:31], index=False)
            for ws in w.book.worksheets:
                for col in ws.columns:
                    ancho = max(len(str(c.value)) if c.value is not None else 0 for c in list(col)[:200])
                    ws.column_dimensions[col[0].column_letter].width = min(max(10, ancho + 2), 60)
                ws.freeze_panes = "A2"
        print(f"[SAVE] {xlsx.name} ({f1.tam_legible(xlsx.stat().st_size)})")
        archivos += [xlsx] + sorted(T.glob("*.tex"))

    figuras: List[Path] = []
    if not args.sin_figuras:
        with crono.etapa("7. Figuras estadísticas (Fig15-Fig21)"):
            import c17_graficos_f4_v01 as g4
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
```

```python
import subprocess, sys
from pathlib import Path

# Rutas según tu Celda 1 y 2
raiz = Path("/content/drive/MyDrive") / CARPETA_DRIVE
csv_path = raiz / NOMBRE_CSV
salida_dir = raiz / "salidas"

# Reejecuta el script de la Fase 1 generado en la Celda 4 apuntando a tu carpeta de Drive
cmd = [
    sys.executable, "c17_fase1_v01.py",
    "--csv", str(csv_path),
    "--salida", str(salida_dir)
]

res = subprocess.run(cmd, capture_output=True, text=True)
print(res.stdout)
if res.returncode != 0:
    print("Error:", res.stderr)
else:
    print("✅ Artefactos de Fase 1 actualizados correctamente. Ya puedes reejecutar la Fase 4.")
```

```python
# ===================== CELDA 8 · EJECUTAR FASE 4 =====================
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
import c17_fase1_v01 as f1, c17_graficos_v01 as gr, c17_graficos_f4_v01 as g4, c17_fase4_v01 as f4
f1, gr, g4, f4 = (importlib.reload(m) for m in (f1, gr, g4, f4))
argumentos = ["--salida", str(SALIDA)] + (["--csv", str(CSV)] if CSV else [])
if B_BOOTSTRAP != 5000:
    argumentos += ["--B", str(B_BOOTSTRAP)]
codigo_salida = f4.main(argumentos)
DIR_OUT = SALIDA / (f4.VERSION + (f"_B{B_BOOTSTRAP}" if B_BOOTSTRAP != 5000 else ""))
ZIP = SALIDA / f"C17_RutaC_{DIR_OUT.name}.zip"
if codigo_salida != 0:
    raise SystemExit("❌ Hay tests fallidos: revisa la tabla de tests.")
print("✅ Fase 4 completa. Salidas en:", DIR_OUT)
```

```python
# ===================== CELDA 9 · RESULTADOS =====================
from IPython.display import display, Image
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 120)
T = DIR_OUT / "tablas"
print("TESTS"); display(pd.read_csv(DIR_OUT / "tests_resultado.csv")[["codigo", "estado", "test", "detalle"]])
p = pd.read_csv(T / "T3_comparacion_principal.csv")
g = p[(p.conjunto == "prueba_corregido") & (p.tramo == "global")]
print("COMPARACIÓN PRINCIPAL · LightGBM vs TFT (prueba corregida, MAE global)")
display(g[["B_nombre", "dMAE", "DM_HLN", "p_DM_HLN", "p_Wilcoxon", "IC_cluster_inf", "IC_cluster_sup",
           "IC_MBB24_inf", "IC_MBB24_sup", "IC_MBB72_inf", "IC_MBB72_sup", "IC_MBB168_inf", "IC_MBB168_sup",
           "n_ventanas_A_mejor", "MDE_80"]].round(4))
for t in g["interpretacion"]:
    print("•", t)
s = pd.read_csv(T / "T4_comparaciones_secundarias.csv")
print("SECUNDARIAS (Holm)")
display(s[(s.conjunto == "prueba_corregido") & (s.tramo == "global")][["A_nombre", "B_nombre", "dMAE", "IC_cluster_inf",
        "IC_cluster_sup", "p_DM_HLN", "p_Holm", "p_Wilcoxon"]].round(4))
print("Archivos LaTeX:", sorted(x.name for x in T.glob("*.tex")))
for f in sorted((DIR_OUT / "figuras").glob("Fig*.png")):
    print(f.name); display(Image(filename=str(f), width=1000))
```

```python
# ===================== CELDA 10 · DESCARGA =====================
print(f"ZIP: {ZIP} ({ZIP.stat().st_size/1e6:.2f} MB)")
if EN_COLAB and DESCARGAR_ZIP:
    from google.colab import files
    files.download(str(ZIP))
```
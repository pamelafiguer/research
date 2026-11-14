# C17-2026 · Ruta C (Evaluación Corregida) · Fase 3 — Google Colab

**LSTM y Temporal Fusion Transformer + figuras de publicación (fases 1–3)**

**Recomendado:** `Entorno de ejecución → Cambiar tipo de entorno → GPU (T4)`, luego `Ejecutar todo`.
En CPU también funciona, pero el TFT tarda bastante más (las dos versiones del TFT recorren 1080 pasos por muestra).

* Usa la **misma carpeta** que las fases 1 y 2 (`MyDrive/C17_2026_RutaC/salidas`): la Fase 3 lee las
  predicciones de la Fase 2 para la comparativa conjunta y las figuras.
* El entrenamiento guarda un punto de control **por época** en Drive: si Colab se desconecta, vuelve a
  ejecutar todo y se reanuda en la última época completada (test F3-T05 verifica que la reanudación
  reproduce el entrenamiento continuo).
* Salidas: tablas, predicciones con cuantiles, 14 figuras (PNG 300 ppp + PDF vectorial + CSV de datos)
  y el cuadernillo `figuras/figuras_C17_fases1-3.pdf`.

```python
# ===================== CELDA 1 · PARÁMETROS =====================
USAR_DRIVE = True
CARPETA_DRIVE = "C17_2026_RutaC"        # la misma que en las fases 1 y 2
NOMBRE_CSV = "IGP_EstacionEMA_data_2018_2025.csv"
INCLUIR_SENSIBILIDAD_TFT = True         # TFT con lr 1e-3 además del lr del manuscrito
EPOCAS_DEPURACION = None                # p. ej. 2 para una prueba rápida (NO reportar)
USAR_CACHE = True
DESCARGAR_ZIP = True
```

```python
# ===================== CELDA 2 · ENTORNO =====================
import sys, os, platform, importlib
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
try:
    import torch
except ImportError:
    import subprocess; subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch"], check=True)
    import torch
print(f"Python {platform.python_version()} · pandas {pd.__version__} · numpy {np.__version__} · "
      f"torch {torch.__version__} · matplotlib {matplotlib.__version__}")
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no disponible (se usará CPU)")
EN_COLAB = "google.colab" in sys.modules
if EN_COLAB and USAR_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    RAIZ = Path("/content/drive/MyDrive") / CARPETA_DRIVE
else:
    RAIZ = Path("/content" if EN_COLAB else ".") / CARPETA_DRIVE
RAIZ.mkdir(parents=True, exist_ok=True)
SALIDA = RAIZ / "salidas"
for fase in ("fase1_v01", "fase2_v01"):
    print(f"  {fase}: {'encontrada' if (SALIDA / fase).is_dir() else 'NO encontrada (ejecuta antes ese notebook)'}")
```

```python
# ===================== CELDA 3 · CSV DE ENTRADA =====================
candidatos = [RAIZ / NOMBRE_CSV, Path("/content") / NOMBRE_CSV, Path(NOMBRE_CSV),
              Path("/content/drive/MyDrive") / NOMBRE_CSV]
CSV = next((p for p in candidatos if p.is_file()), None)
if CSV is None and EN_COLAB:
    from google.colab import files
    print(f"No se encontró {NOMBRE_CSV}. Selecciona el archivo:")
    subidos = files.upload()
    if not subidos:
        raise FileNotFoundError("No se subió ningún archivo.")
    CSV = RAIZ / NOMBRE_CSV
    CSV.write_bytes(subidos[next(iter(subidos))])
if CSV is None:
    raise FileNotFoundError(f"No se encontró {NOMBRE_CSV}")
print(f"CSV: {CSV}")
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
!python c17_fase1_v01.py --csv "{CSV}" --salida "{SALIDA}"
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
```

```python
%%writefile c17_fase3_v01.py
# -*- coding: utf-8 -*-
"""
==============================================================================
C17-2026 · Ruta C (Evaluación Corregida) · FASE 3
LSTM y Temporal Fusion Transformer (TFT) con separación estricta
codificador (pasado observado) / decodificador (calendario + climatología)
==============================================================================
Depende de: c17_fase1_v01.py (contexto causal, artefactos, test antifuga).
Lee (si existen) las salidas de la Fase 2 para la tabla comparativa conjunta.
Al final genera las figuras de las fases 1-3 con c17_graficos_v01.py.

Entradas (idénticas para entrenamiento e inferencia, vía tensores_desde_contexto)
-------------------------------------------------------------------------------
Codificador, 360 h [t0 - 360 h, t0 - 1 h] (sólo ctx.historia):
  observadas : TT_anom, HR, PP, u, v, T_dep, log1p(RR) con política P2
  máscaras   : falta_registro, falta_RR
  conocidas  : hora_sin, hora_cos, doy_sin, doy_cos, clim_TT
Decodificador, 720 h (fechas válidas; sólo ctx.futuro_conocido):
  conocidas  : hora_sin, hora_cos, doy_sin, doy_cos, clim_TT, h/720
Ninguna observación con ts >= t0 entra en el modelo (escenario C0).
Las entradas continuas se estandarizan con media y desviación del bloque de
entrenamiento; los faltantes se reemplazan por 0 (= media de entrenamiento)
después de estandarizar y quedan señalados por las máscaras. El objetivo
(anomalía térmica estandarizada) nunca se imputa: las horas faltantes se
excluyen de la pérdida.

Modelos (hiperparámetros del manuscrito)
----------------------------------------
LSTM : 2 capas × 64 unidades, dropout 0.20, Adam lr 5e-4, 35 épocas, lote 128.
       Salida directa de 720 valores desde el último estado oculto
       concatenado con (doy_sin, doy_cos) del origen. Pérdida MSE.
TFT  : implementación propia en PyTorch de Lim et al. (2021, IJF 37:1748-1764):
       redes de selección de variables, GRN, codificador-decodificador LSTM,
       atención multicabeza interpretable con máscara causal, salida por
       cuantiles P10/P50/P90 y pérdida cuantílica. Tamaño oculto 16, 2 cabezas,
       dropout 0.1801, Adam lr 1.1e-5, máx. 15 épocas, lote 64. Sin
       covariables estáticas (una estación): el contexto estático es un
       vector aprendido. Los cuantiles se reordenan (rearrangement) al predecir.
TFT_sens_lr : mismos hiperparámetros con lr 1e-3 (sensibilidad declarada; la
       tasa del manuscrito permite ~510 pasos de 1.1e-5 y puede dejar el modelo
       casi en su inicialización).
Selección de época: la de menor pérdida en las 12 ventanas de validación 2024
(nunca 2025). Recorte de gradiente de norma 1.0 (no documentado en el
manuscrito; declarado). Entrenamiento reanudable por época.
==============================================================================
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # determinismo cuBLAS (antes de torch)

import argparse
import copy
import dataclasses
import hashlib
import json
import math
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c17_fase1_v01 as f1  # noqa: E402

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as e:  # pragma: no cover
    raise ImportError("La Fase 3 requiere PyTorch: pip install torch") from e

VERSION = "fase3_v01"
VERSION_TENSORES = "tens_v01"

ENC_OBS = ("TT_anom", "HR", "PP", "u", "v", "Tdep", "RR_log1p")
ENC_MASK = ("falta_registro", "falta_RR")
ENC_KNOWN = ("hora_sin", "hora_cos", "doy_sin", "doy_cos", "clim_TT")
ENC_VARS = ENC_OBS + ENC_MASK + ENC_KNOWN
DEC_VARS = ("hora_sin", "hora_cos", "doy_sin", "doy_cos", "clim_TT", "h_rel")
DEC_PERMITIDAS = frozenset({"hora_sin", "hora_cos", "doy_sin", "doy_cos", "clim_TT", "h_rel"})
ESCALADAS = ("TT_anom", "HR", "PP", "u", "v", "Tdep", "RR_log1p", "clim_TT")

# ==============================================================================
# 0. CONFIGURACIÓN
# ==============================================================================
@dataclass(frozen=True)
class ConfigF3:
    contexto_h: int = 360
    paso_origen_h: int = 24
    hora_origen: int = 0
    lookback_inicio_h: int = 720          # primer origen = mismo que la Fase 2
    # LSTM (manuscrito)
    lstm_capas: int = 2
    lstm_unidades: int = 64
    lstm_dropout: float = 0.20
    lstm_lr: float = 5e-4
    lstm_epocas: int = 35
    lstm_lote: int = 128
    # TFT (manuscrito)
    tft_oculto: int = 16
    tft_cabezas: int = 2
    tft_dropout: float = 0.1801
    tft_lr: float = 1.1e-5
    tft_epocas: int = 15
    tft_lote: int = 64
    cuantiles: Tuple[float, ...] = (0.1, 0.5, 0.9)
    # sensibilidad declarada
    tft_lr_sensibilidad: float = 1e-3
    # comunes (no documentados en el manuscrito; declarados)
    clip_grad: float = 1.0
    optimizador: str = "Adam"
    # tests rápidos
    n_muestras_test_det: int = 48

# ==============================================================================
# 1. ESCALADO (sólo entrenamiento) Y TENSORES DESDE EL CONTEXTO
# ==============================================================================
def _calendario(idx: pd.DatetimeIndex) -> Dict[str, np.ndarray]:
    hora = idx.hour.to_numpy()
    doy = idx.dayofyear.to_numpy()
    return {"hora_sin": np.sin(2 * np.pi * hora / 24), "hora_cos": np.cos(2 * np.pi * hora / 24),
            "doy_sin": np.sin(2 * np.pi * doy / 365.25), "doy_cos": np.cos(2 * np.pi * doy / 365.25)}

def _variables_pasadas(hist: pd.DataFrame, malla: pd.DatetimeIndex,
                       art: f1.ArtefactosEntrenamiento) -> Dict[str, np.ndarray]:
    clim = art.lookup("TT", malla)
    tt = hist["TT"].to_numpy(dtype="float64")
    rr = hist["RR"].to_numpy(dtype="float64")
    falta_rr = np.isnan(rr)
    rr_f = np.where(falta_rr, art.lookup("RR", malla), rr)
    v = {"TT_anom": tt - clim, "RR_log1p": np.log1p(rr_f),
         "falta_registro": np.isnan(tt).astype("float64"), "falta_RR": falta_rr.astype("float64"),
         "clim_TT": clim}
    for c in ("HR", "PP", "u", "v", "Tdep"):
        v[c] = hist[c].to_numpy(dtype="float64")
    v.update(_calendario(malla))
    return v

@dataclass(frozen=True)
class Escalas:
    media: Dict[str, float]
    desv: Dict[str, float]
    media_y: float
    desv_y: float

    def sha(self) -> str:
        return hashlib.sha256(json.dumps(dataclasses.asdict(self), sort_keys=True).encode()).hexdigest()

def ajustar_escalas(serie: pd.DataFrame, art: f1.ArtefactosEntrenamiento, cfg: f1.Config) -> Escalas:
    ent = serie.loc[cfg.inicio_entrenamiento:cfg.fin_entrenamiento]
    v = _variables_pasadas(ent, ent.index, art)
    media = {c: float(np.nanmean(v[c])) for c in ESCALADAS}
    desv = {c: float(np.nanstd(v[c])) or 1.0 for c in ESCALADAS}
    return Escalas(media=media, desv=desv, media_y=media["TT_anom"], desv_y=desv["TT_anom"])

def tensores_desde_contexto(ctx: f1.ContextoPronostico, art: f1.ArtefactosEntrenamiento,
                            esc: Escalas, c3: ConfigF3) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(enc (L, n_enc), dec (H, n_dec), est (2,)) float32. Única ruta de entrada a las redes."""
    L = c3.contexto_h
    malla = pd.date_range(ctx.origen - pd.Timedelta(hours=L), periods=L, freq="h")
    hist = ctx.historia.reindex(malla)            # filas con ts >= t0 quedan fuera por construcción
    v = _variables_pasadas(hist, malla, art)
    enc = np.empty((L, len(ENC_VARS)), dtype="float64")
    for j, c in enumerate(ENC_VARS):
        x = v[c]
        if c in esc.media:
            x = (x - esc.media[c]) / esc.desv[c]
        enc[:, j] = x
    enc = np.nan_to_num(enc, nan=0.0)
    fut = ctx.futuro_conocido
    H = len(fut)
    dvals = {"hora_sin": fut["hora_sin"].to_numpy(), "hora_cos": fut["hora_cos"].to_numpy(),
             "doy_sin": fut["doy_sin"].to_numpy(), "doy_cos": fut["doy_cos"].to_numpy(),
             "clim_TT": (fut["clim_TT"].to_numpy() - esc.media["clim_TT"]) / esc.desv["clim_TT"],
             "h_rel": np.arange(1, H + 1) / H}
    dec = np.stack([dvals[c] for c in DEC_VARS], axis=1)
    doy0 = ctx.origen.dayofyear
    est = np.array([np.sin(2 * np.pi * doy0 / 365.25), np.cos(2 * np.pi * doy0 / 365.25)])
    return enc.astype("float32"), dec.astype("float32"), est.astype("float32")

def origenes_entrenamiento(cfg: f1.Config, c3: ConfigF3) -> pd.DatetimeIndex:
    ini = pd.Timestamp(cfg.inicio_entrenamiento) + pd.Timedelta(hours=c3.lookback_inicio_h)
    ini = ini.normalize() + pd.Timedelta(hours=c3.hora_origen)
    fin = pd.Timestamp(cfg.fin_entrenamiento) - pd.Timedelta(hours=cfg.horizonte - 1)
    return pd.date_range(ini, fin, freq=f"{c3.paso_origen_h}h")

@dataclass
class Datos:
    enc: np.ndarray
    dec: np.ndarray
    est: np.ndarray
    y: np.ndarray           # anomalía estandarizada (NaN = sin objetivo)
    origenes: List[pd.Timestamp]

def construir_datos(serie: pd.DataFrame, origenes: Sequence[pd.Timestamp], art: f1.ArtefactosEntrenamiento,
                    esc: Escalas, cfg: f1.Config, c3: ConfigF3) -> Datos:
    N, H, L = len(origenes), cfg.horizonte, c3.contexto_h
    enc = np.empty((N, L, len(ENC_VARS)), dtype="float32")
    dec = np.empty((N, H, len(DEC_VARS)), dtype="float32")
    est = np.empty((N, 2), dtype="float32")
    y = np.empty((N, H), dtype="float32")
    for i, t0 in enumerate(origenes):
        ctx = f1.construir_contexto(serie, pd.Timestamp(t0), cfg, art)
        enc[i], dec[i], est[i] = tensores_desde_contexto(ctx, art, esc, c3)
        obs = serie["TT"].reindex(ctx.fechas_validas).to_numpy(dtype="float64")
        y[i] = ((obs - ctx.futuro_conocido["clim_TT"].to_numpy()) - esc.media_y) / esc.desv_y
    return Datos(enc, dec, est, y, [pd.Timestamp(o) for o in origenes])

# ==============================================================================
# 2. ARQUITECTURAS
# ==============================================================================
class RedLSTM(nn.Module):
    def __init__(self, n_enc: int, n_est: int, H: int, unidades: int, capas: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(n_enc, unidades, num_layers=capas, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.salida = nn.Linear(unidades + n_est, H)

    def forward(self, enc, dec, est):
        _, (h, _) = self.lstm(enc)
        return self.salida(self.drop(torch.cat([h[-1], est], dim=1))).unsqueeze(-1)   # (B, H, 1)

class GLU(nn.Module):
    def __init__(self, d_in: int, d_out: int, dropout: float = 0.0):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(d_in, 2 * d_out)

    def forward(self, x):
        return F.glu(self.fc(self.drop(x)), dim=-1)

class AddNorm(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.norm = nn.LayerNorm(d)

    def forward(self, x, saltar):
        return self.norm(x + saltar)

class GRN(nn.Module):
    """Gated Residual Network (Lim et al., 2021, ec. 2-4)."""

    def __init__(self, d_in: int, d_hid: int, d_out: int, dropout: float, d_ctx: Optional[int] = None):
        super().__init__()
        self.salto = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.ctx = nn.Linear(d_ctx, d_hid, bias=False) if d_ctx else None
        self.fc2 = nn.Linear(d_hid, d_hid)
        self.glu = GLU(d_hid, d_out, dropout)
        self.addnorm = AddNorm(d_out)

    def forward(self, x, c=None):
        a = self.fc1(x)
        if self.ctx is not None and c is not None:
            a = a + self.ctx(c)
        a = self.fc2(F.elu(a))
        return self.addnorm(self.glu(a), self.salto(x))

class VSN(nn.Module):
    """Variable Selection Network: pesos softmax por variable y por paso temporal."""

    def __init__(self, n_vars: int, d: int, dropout: float, d_ctx: int):
        super().__init__()
        self.n, self.d = n_vars, d
        self.W = nn.Parameter(torch.empty(n_vars, d))
        self.b = nn.Parameter(torch.zeros(n_vars, d))
        nn.init.xavier_uniform_(self.W)
        self.grn_pesos = GRN(n_vars * d, d, n_vars, dropout, d_ctx)
        self.grn_var = nn.ModuleList([GRN(d, d, d, dropout) for _ in range(n_vars)])

    def forward(self, x, c):
        emb = x.unsqueeze(-1) * self.W + self.b                      # (B, T, n, d)
        B, T = x.shape[:2]
        pesos = torch.softmax(self.grn_pesos(emb.reshape(B, T, -1), c.unsqueeze(1).expand(B, T, -1)), dim=-1)
        proc = torch.stack([g(emb[:, :, i]) for i, g in enumerate(self.grn_var)], dim=2)   # (B, T, n, d)
        return (pesos.unsqueeze(-1) * proc).sum(dim=2), pesos

class AtencionInterpretable(nn.Module):
    """Atención multicabeza interpretable: valores compartidos, media de cabezas."""

    def __init__(self, d: int, cabezas: int, dropout: float):
        super().__init__()
        self.h = cabezas
        self.dk = d // cabezas
        self.q = nn.ModuleList([nn.Linear(d, self.dk) for _ in range(cabezas)])
        self.k = nn.ModuleList([nn.Linear(d, self.dk) for _ in range(cabezas)])
        self.v = nn.Linear(d, self.dk)
        self.o = nn.Linear(self.dk, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, kv, mascara):
        v = self.v(kv)
        salidas, atenciones = [], []
        for i in range(self.h):
            s = self.q[i](q) @ self.k[i](kv).transpose(1, 2) / math.sqrt(self.dk)
            s = s.masked_fill(mascara, float("-inf"))
            a = torch.softmax(s, dim=-1)
            atenciones.append(a)
            salidas.append(self.drop(a) @ v)
        return self.o(torch.stack(salidas).mean(0)), torch.stack(atenciones).mean(0)

class TFT(nn.Module):
    def __init__(self, n_enc: int, n_dec: int, d: int, cabezas: int, dropout: float, n_q: int):
        super().__init__()
        self.estatico = nn.Parameter(torch.zeros(d))
        self.ctx = nn.ModuleList([GRN(d, d, d, dropout) for _ in range(4)])   # c_s, c_e, c_h, c_c
        self.vsn_enc = VSN(n_enc, d, dropout, d)
        self.vsn_dec = VSN(n_dec, d, dropout, d)
        self.lstm_enc = nn.LSTM(d, d, batch_first=True)
        self.lstm_dec = nn.LSTM(d, d, batch_first=True)
        self.glu_lstm = GLU(d, d, dropout)
        self.an_lstm = AddNorm(d)
        self.enriq = GRN(d, d, d, dropout, d)
        self.atn = AtencionInterpretable(d, cabezas, dropout)
        self.glu_atn = GLU(d, d, dropout)
        self.an_atn = AddNorm(d)
        self.ff = GRN(d, d, d, dropout)
        self.glu_fin = GLU(d, d, 0.0)
        self.an_fin = AddNorm(d)
        self.salida = nn.Linear(d, n_q)
        self._mascaras: Dict[Tuple[int, int, str], torch.Tensor] = {}

    def _mascara(self, Te: int, Td: int, dispositivo) -> torch.Tensor:
        clave = (Te, Td, str(dispositivo))
        if clave not in self._mascaras:
            q = torch.arange(Td, device=dispositivo).unsqueeze(1) + Te
            k = torch.arange(Te + Td, device=dispositivo).unsqueeze(0)
            self._mascaras[clave] = (k > q).unsqueeze(0)              # True = prohibido (futuro del decodificador)
        return self._mascaras[clave]

    def forward(self, enc, dec, est, interpretar: bool = False):
        B, Te, Td = enc.shape[0], enc.shape[1], dec.shape[1]
        s = self.estatico.unsqueeze(0).expand(B, -1)
        cs, ce, ch, cc = (g(s) for g in self.ctx)
        xe, we = self.vsn_enc(enc, cs)
        xd, wd = self.vsn_dec(dec, cs)
        he, estado = self.lstm_enc(xe, (ch.unsqueeze(0).contiguous(), cc.unsqueeze(0).contiguous()))
        hd, _ = self.lstm_dec(xd, estado)
        x = torch.cat([xe, xd], dim=1)
        phi = self.an_lstm(self.glu_lstm(torch.cat([he, hd], dim=1)), x)
        theta = self.enriq(phi, ce.unsqueeze(1).expand(B, Te + Td, -1))
        atn, A = self.atn(theta[:, Te:], theta, self._mascara(Te, Td, enc.device))
        delta = self.an_atn(self.glu_atn(atn), theta[:, Te:])
        psi = self.an_fin(self.glu_fin(self.ff(delta)), phi[:, Te:])
        out = self.salida(psi)
        if interpretar:
            return out, {"pesos_enc": we, "pesos_dec": wd, "atencion": A}
        return out

# ==============================================================================
# 3. PÉRDIDAS, ENTRENAMIENTO REANUDABLE Y CACHÉ
# ==============================================================================
def perdida_mse(pred, y, m):
    return (((pred[..., 0] - y) ** 2) * m).sum() / m.sum().clamp_min(1)

def perdida_cuantil(pred, y, m, q: torch.Tensor):
    e = y.unsqueeze(-1) - pred
    pb = torch.maximum(q * e, (q - 1) * e)
    return (pb * m.unsqueeze(-1)).sum() / (m.sum().clamp_min(1) * len(q))

@dataclass
class EspecRed:
    nombre: str
    tipo: str                 # lstm | tft
    lr: float
    epocas: int
    lote: int
    rol: str                  # principal | sensibilidad

    def construir(self, c3: ConfigF3, H: int) -> nn.Module:
        if self.tipo == "lstm":
            return RedLSTM(len(ENC_VARS), 2, H, c3.lstm_unidades, c3.lstm_capas, c3.lstm_dropout)
        return TFT(len(ENC_VARS), len(DEC_VARS), c3.tft_oculto, c3.tft_cabezas, c3.tft_dropout, len(c3.cuantiles))

def _a_torch(d: Datos, idx, disp):
    y = torch.from_numpy(d.y[idx]).to(disp)
    m = (~torch.isnan(y)).float()
    return (torch.from_numpy(d.enc[idx]).to(disp), torch.from_numpy(d.dec[idx]).to(disp),
            torch.from_numpy(d.est[idx]).to(disp), torch.nan_to_num(y, nan=0.0), m)

def _perdida(esp: EspecRed, pred, y, m, qt):
    return perdida_mse(pred, y, m) if esp.tipo == "lstm" else perdida_cuantil(pred, y, m, qt)

def evaluar_perdida(red, esp: EspecRed, d: Datos, disp, qt, esc: Escalas) -> Tuple[float, float]:
    """(pérdida en escala estandarizada, MAE en °C del pronóstico puntual) sobre todas las ventanas."""
    red.eval()
    tot, n, ae, nae = 0.0, 0.0, 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(d.y), 16):
            idx = np.arange(i, min(i + 16, len(d.y)))
            e, dd, s, y, m = _a_torch(d, idx, disp)
            p = red(e, dd, s)
            tot += float(_perdida(esp, p, y, m, qt)) * float(m.sum())
            n += float(m.sum())
            punto = p[..., 0] if esp.tipo == "lstm" else p[..., len(qt) // 2]
            ae += float((torch.abs(punto - y) * m).sum()) * esc.desv_y
            nae += float(m.sum())
    return tot / max(n, 1), ae / max(nae, 1)

def clave_red(esp: EspecRed, c3: ConfigF3, sha_csv: str, n_ent: int, disp) -> str:
    texto = json.dumps({"esp": dataclasses.asdict(esp), "c3": dataclasses.asdict(c3), "csv": sha_csv,
                        "tens": VERSION_TENSORES, "enc": ENC_VARS, "dec": DEC_VARS, "n": n_ent,
                        "disp": torch.device(disp).type, "torch": torch.__version__.split("+")[0]},
                       sort_keys=True, default=str)
    return hashlib.sha256(texto.encode()).hexdigest()

def entrenar_red(esp: EspecRed, ent: Datos, val: Datos, esc: Escalas, cfg: f1.Config, c3: ConfigF3,
                 disp, carpeta: Path, sha_csv: str, usar_cache: bool = True,
                 epocas: Optional[int] = None, verbose: bool = True,
                 detener_tras: Optional[int] = None) -> Tuple[nn.Module, pd.DataFrame, Dict[str, object]]:
    """Entrena con selección de época por validación. Guarda estado tras cada época
    (reanudable) y el mejor modelo. detener_tras: sólo para el test de reanudación."""
    epocas = epocas or esp.epocas
    clave = clave_red(esp, c3, sha_csv, len(ent.y), disp) + f"_e{epocas}"
    carpeta.mkdir(parents=True, exist_ok=True)
    p_final, p_estado = carpeta / "modelo_final.pt", carpeta / "estado_entrenamiento.pt"
    qt = torch.tensor(c3.cuantiles, dtype=torch.float32, device=disp)
    H = cfg.horizonte

    if usar_cache and p_final.is_file():
        fin = torch.load(p_final, map_location=disp, weights_only=False)
        if fin.get("clave") == clave:
            red = esp.construir(c3, H).to(disp)
            red.load_state_dict(fin["modelo"])
            red.eval()
            if verbose:
                print(f"  [CACHÉ] {esp.nombre}: época seleccionada {fin['mejor_epoca']}")
            return red, pd.DataFrame(fin["historial"]), {"origen": "caché", **fin["meta"]}

    f1.fijar_semilla(cfg.semilla)
    torch.use_deterministic_algorithms(True, warn_only=True)
    red = esp.construir(c3, H).to(disp)
    opt = torch.optim.Adam(red.parameters(), lr=esp.lr)
    gen = torch.Generator().manual_seed(cfg.semilla)
    hist, mejor, mejor_ep, mejor_estado, ep0 = [], float("inf"), 0, None, 0
    if usar_cache and p_estado.is_file():
        st = torch.load(p_estado, map_location=disp, weights_only=False)
        if st.get("clave") == clave:
            red.load_state_dict(st["modelo"])
            opt.load_state_dict(st["opt"])
            gen.set_state(st["gen"])
            torch.set_rng_state(st["rng"])
            if torch.cuda.is_available() and st.get("rng_cuda") is not None:
                torch.cuda.set_rng_state_all(st["rng_cuda"])
            hist, mejor, mejor_ep, mejor_estado, ep0 = (st["historial"], st["mejor"], st["mejor_epoca"],
                                                        st["mejor_estado"], st["epoca"])
            if verbose:
                print(f"  [REANUDA] {esp.nombre} desde la época {ep0}")
    n_param = sum(p.numel() for p in red.parameters())
    N = len(ent.y)
    t_ini = time.perf_counter()
    for ep in range(ep0 + 1, epocas + 1):
        t = time.perf_counter()
        red.train()
        perm = torch.randperm(N, generator=gen).numpy()
        tot, n = 0.0, 0.0
        for i in range(0, N, esp.lote):
            idx = np.sort(perm[i:i + esp.lote])
            e, dd, s, y, m = _a_torch(ent, idx, disp)
            opt.zero_grad(set_to_none=True)
            loss = _perdida(esp, red(e, dd, s), y, m, qt)
            loss.backward()
            nn.utils.clip_grad_norm_(red.parameters(), c3.clip_grad)
            opt.step()
            tot += float(loss) * float(m.sum())
            n += float(m.sum())
        perd_val, mae_val = evaluar_perdida(red, esp, val, disp, qt, esc)
        hist.append({"epoca": ep, "perdida_ent": tot / n, "perdida_val": perd_val, "MAE_val_C": mae_val,
                     "segundos": round(time.perf_counter() - t, 2)})
        if perd_val < mejor:
            mejor, mejor_ep = perd_val, ep
            mejor_estado = {k: v.detach().cpu().clone() for k, v in red.state_dict().items()}
        if verbose:
            print(f"    {esp.nombre} época {ep:2d}/{epocas}: pérdida ent {tot / n:.5f} · val {perd_val:.5f} · "
                  f"MAE val {mae_val:.4f} °C · {hist[-1]['segundos']:.1f} s{'  ★' if mejor_ep == ep else ''}")
        torch.save({"clave": clave, "modelo": red.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(),
                    "rng": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "historial": hist, "mejor": mejor, "mejor_epoca": mejor_ep, "mejor_estado": mejor_estado,
                    "epoca": ep}, p_estado)
        if detener_tras is not None and ep >= detener_tras:
            return red, pd.DataFrame(hist), {"origen": "interrumpido", "epoca": ep}
    red.load_state_dict(mejor_estado)
    red.eval()
    meta = {"mejor_epoca": mejor_ep, "mejor_perdida_val": mejor, "n_parametros": n_param,
            "segundos_entrenamiento": round(time.perf_counter() - t_ini, 1), "lr": esp.lr,
            "epocas": epocas, "lote": esp.lote, "dispositivo": str(disp)}
    torch.save({"clave": clave, "modelo": red.state_dict(), "historial": hist, "mejor_epoca": mejor_ep,
                "meta": meta}, p_final)
    return red, pd.DataFrame(hist), {"origen": "entrenado", **meta}

# ==============================================================================
# 4. ENVOLTURA CON LA INTERFAZ DE LA FASE 1
# ==============================================================================
class ModeloRed(f1.ModeloPronostico):
    def __init__(self, nombre: str, red: nn.Module, tipo: str, art, esc: Escalas, c3: ConfigF3, disp):
        self.nombre, self.red, self.tipo = nombre, red, tipo
        self.art, self.esc, self.c3, self.disp = art, esc, c3, disp
        self.red.eval()

    def _salida(self, ctx: f1.ContextoPronostico) -> np.ndarray:
        enc, dec, est = tensores_desde_contexto(ctx, self.art, self.esc, self.c3)
        with torch.no_grad():
            p = self.red(torch.from_numpy(enc)[None].to(self.disp), torch.from_numpy(dec)[None].to(self.disp),
                         torch.from_numpy(est)[None].to(self.disp))
        z = p[0].double().cpu().numpy()                                       # (H, n_q)
        clim = ctx.futuro_conocido["clim_TT"].to_numpy(dtype="float64")[:, None]
        return clim + self.esc.media_y + self.esc.desv_y * z

    def predict_cuantiles(self, ctx: f1.ContextoPronostico) -> Tuple[np.ndarray, np.ndarray]:
        """(cuantiles reordenados (H, n_q), proporción de horas con cruce antes de reordenar)."""
        q = self._salida(ctx)
        cruce = float(np.mean(np.any(np.diff(q, axis=1) < 0, axis=1))) if q.shape[1] > 1 else 0.0
        return np.sort(q, axis=1), cruce

    def predict(self, ctx: f1.ContextoPronostico) -> np.ndarray:
        q = self._salida(ctx)
        return q[:, 0] if q.shape[1] == 1 else np.sort(q, axis=1)[:, q.shape[1] // 2]

# ==============================================================================
# 5. EVALUACIÓN PUNTUAL Y PROBABILÍSTICA
# ==============================================================================
def tabla_metricas(pred: pd.DataFrame, escala: float, cfg: f1.Config) -> pd.DataFrame:
    """MAE, RMSE, MBE, MASE agregados sobre todas las horas válidas (idéntica a la Fase 2)."""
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

def predecir_ventanas(modelo: ModeloRed, serie, art, cfg, manifiestos) -> Tuple[pd.DataFrame, float]:
    filas, cruces = [], []
    h = np.arange(1, cfg.horizonte + 1)
    tramos = f1.tramo_de(h, cfg)
    for conjunto, (vent, _) in manifiestos.items():
        for _, w in vent.iterrows():
            t0 = pd.Timestamp(w["origen_t0"])
            ctx = f1.construir_contexto(serie, t0, cfg, art)
            y = serie["TT"].reindex(ctx.fechas_validas).to_numpy(dtype="float64")
            d = {"modelo": modelo.nombre, "conjunto": conjunto, "calendario": w["calendario"], "split": w["split"],
                 "ventana_k": int(w["ventana_k"]), "origen_t0": t0, "h": h, "tramo": tramos,
                 "fecha_valida": ctx.fechas_validas, "y": y}
            if modelo.tipo == "tft":
                q, cr = modelo.predict_cuantiles(ctx)
                cruces.append(cr)
                d.update({"yhat": q[:, 1], "q10": q[:, 0], "q50": q[:, 1], "q90": q[:, 2]})
            else:
                d.update({"yhat": modelo.predict(ctx), "q10": np.nan, "q50": np.nan, "q90": np.nan})
            filas.append(pd.DataFrame(d))
    return pd.concat(filas, ignore_index=True), (float(np.mean(cruces)) if cruces else 0.0)

def metricas_probabilisticas(pred: pd.DataFrame, cfg: f1.Config, cuantiles=(0.1, 0.5, 0.9)) -> pd.DataFrame:
    filas = []
    tft = pred.dropna(subset=["q10"])
    for (mod, conj), g in tft.groupby(["modelo", "conjunto"], sort=False):
        for tramo in ["global"] + [f"{a:03d}-{b:03d}" for a, b in cfg.tramos_horizonte]:
            s = g if tramo == "global" else g[g["tramo"] == tramo]
            s = s.dropna(subset=["y"])
            y = s["y"].to_numpy()
            fila = {"modelo": mod, "conjunto": conj, "tramo": tramo, "n": int(len(y)),
                    "nominal_P10_P90": cuantiles[2] - cuantiles[0],
                    "PICP": float(np.mean((y >= s["q10"]) & (y <= s["q90"]))),
                    "MPIW": float(np.mean(s["q90"] - s["q10"])),
                    "frac_bajo_P10": float(np.mean(y < s["q10"])), "frac_sobre_P90": float(np.mean(y > s["q90"]))}
            ql = []
            for q, c in zip(cuantiles, ("q10", "q50", "q90")):
                e = y - s[c].to_numpy()
                v = float(np.mean(np.maximum(q * e, (q - 1) * e)))
                fila[f"QL_{c}"] = v
                ql.append(v)
            fila["QL_media"] = float(np.mean(ql))
            filas.append(fila)
    return pd.DataFrame(filas)

def interpretabilidad_tft(modelo: ModeloRed, serie, art, cfg, vent: pd.DataFrame
                          ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Pesos medios de selección de variables (codificador/decodificador) y atención media
    por rezago respecto de t0, sobre las ventanas dadas."""
    we_l, wd_l, at_l = [], [], []
    L = modelo.c3.contexto_h
    for _, w in vent.iterrows():
        ctx = f1.construir_contexto(serie, pd.Timestamp(w["origen_t0"]), cfg, art)
        enc, dec, est = tensores_desde_contexto(ctx, art, modelo.esc, modelo.c3)
        with torch.no_grad():
            _, info = modelo.red(torch.from_numpy(enc)[None].to(modelo.disp), torch.from_numpy(dec)[None].to(modelo.disp),
                                 torch.from_numpy(est)[None].to(modelo.disp), interpretar=True)
        we_l.append(info["pesos_enc"][0].mean(0).cpu().numpy())
        wd_l.append(info["pesos_dec"][0].mean(0).cpu().numpy())
        A = info["atencion"][0].cpu().numpy()                    # (H, L + H)
        at_l.append(A[:, :L].mean(0))
    pe = pd.DataFrame({"variable": ENC_VARS, "peso_medio": np.mean(we_l, 0), "bloque": "codificador"})
    pdd = pd.DataFrame({"variable": DEC_VARS, "peso_medio": np.mean(wd_l, 0), "bloque": "decodificador"})
    at = np.mean(at_l, 0)
    ate = pd.DataFrame({"rezago_h": L - np.arange(L), "atencion_media": at})
    return pe, pdd, ate

# ==============================================================================
# 6. PRINCIPAL
# ==============================================================================
def _leer_tabla(ruta_base: Path) -> Optional[pd.DataFrame]:
    for ext in (".parquet", ".csv.gz"):
        p = ruta_base.with_name(ruta_base.name + ext)
        if p.is_file():
            return pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p, parse_dates=["origen_t0", "fecha_valida"],
                                                                         float_precision="round_trip")
    return None

class Registro(f1.RegistroTests):
    def omitir(self, codigo, nombre, detalle):
        self.resultados.append({"codigo": codigo, "test": nombre, "estado": "OMITIDO", "detalle": detalle})
        print(f"  [OMITIDO] {codigo} {nombre} · {detalle}")

    @property
    def todos_pasan(self):
        return all(r["estado"] in ("PASA", "OMITIDO") for r in self.resultados)

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="C17-2026 Ruta C · Fase 3")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--salida", default="salidas_C17_RutaC")
    ap.add_argument("--sin_sens", action="store_true", help="omite la sensibilidad de lr del TFT")
    ap.add_argument("--sin_cache", action="store_true")
    ap.add_argument("--sin_figuras", action="store_true")
    ap.add_argument("--epocas_max", type=int, default=None, help="sólo depuración: limita épocas")
    ap.add_argument("--cpu", action="store_true", help="fuerza CPU aunque haya GPU")
    args, _ = ap.parse_known_args(argv)
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

    f1.T_INICIO_GLOBAL = time.perf_counter()
    cfg, c3 = f1.Config(), ConfigF3()
    crono, reg = f1.Cronometro(), Registro()
    disp = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.set_num_threads(os.cpu_count() or 2)
    raiz = Path(args.salida)
    sufijo = f"_dep{args.epocas_max}" if args.epocas_max else ""
    out = raiz / (VERSION + sufijo)
    out.mkdir(parents=True, exist_ok=True)
    print("=" * 78)
    print(f"C17-2026 · Ruta C · {VERSION}{sufijo} · dispositivo {disp}"
          f"{' (' + torch.cuda.get_device_name(0) + ')' if disp.type == 'cuda' else ''}")
    print("=" * 78)

    with crono.etapa("0. Entorno, datos y artefactos de la Fase 1"):
        estado_semilla = f1.fijar_semilla(cfg.semilla)
        ruta_csv = f1.localizar_csv(args.csv)
        sha_csv = f1.sha256_archivo(ruta_csv)
        df_crudo = f1.leer_csv(ruta_csv)
        serie, _ = f1.preparar_serie(df_crudo, cfg)
        art = f1.ajustar_artefactos_entrenamiento(serie, cfg)
        manifiestos = {
            "validacion_corregido": f1.construir_manifiesto(cfg, serie, "validacion", "corregido"),
            "prueba_corregido": f1.construir_manifiesto(cfg, serie, "prueba", "corregido"),
            "prueba_original": f1.construir_manifiesto(cfg, serie, "prueba", "original")}
        sha_art = f1.sha256_artefactos(art)
        p_f1 = raiz / f1.VERSION / "artefactos_entrenamiento.json"
        if p_f1.is_file():
            sha_f1 = json.loads(p_f1.read_text(encoding="utf-8")).get("sha256_artefactos")
            reg.check("F3-T00", "Artefactos de entrenamiento idénticos a los de la Fase 1", sha_f1 == sha_art,
                      f"{sha_art[:16]}…")
        else:
            reg.omitir("F3-T00", "Artefactos idénticos a la Fase 1", f"no se encontró {p_f1}")
        print(f"  torch {torch.__version__} · hilos {torch.get_num_threads()} · semilla {estado_semilla}")

    with crono.etapa("1. Escalado (sólo entrenamiento) y tensores"):
        esc = ajustar_escalas(serie, art, cfg)
        rng = np.random.default_rng(cfg.semilla)
        corte = pd.Timestamp(cfg.fin_entrenamiento) + pd.Timedelta(hours=1)
        oks = []
        for tipo in ("aleatorio_plausible", "nulos"):
            s2, _ = f1.preparar_serie(f1.corromper_crudo(df_crudo, corte, tipo, art, cfg, rng), cfg)
            oks.append(ajustar_escalas(s2, art, cfg).sha() == esc.sha())
        reg.check("F3-T01", "Escalado ajustado sólo con entrenamiento (hash invariante al corromper 2024-2025)",
                  all(oks), f"sha {esc.sha()[:16]}…")
        reg.check("F3-T02", "Decodificador sólo con calendario, climatología y h; ninguna variable observada",
                  set(DEC_VARS) <= DEC_PERMITIDAS and not (set(DEC_VARS) & set(ENC_OBS + ENC_MASK)),
                  f"decodificador = {list(DEC_VARS)}")
        orig = origenes_entrenamiento(cfg, c3)
        ent = construir_datos(serie, orig, art, esc, cfg, c3)
        v_val, _ = manifiestos["validacion_corregido"]
        val = construir_datos(serie, list(v_val["origen_t0"]), art, esc, cfg, c3)
        fin_ent = pd.Timestamp(cfg.fin_entrenamiento)
        ok = (orig[-1] + pd.Timedelta(hours=cfg.horizonte - 1) <= fin_ent) and bool((orig.hour == c3.hora_origen).all())
        p_f2 = raiz / "fase2_v01" / "resumen_matriz_entrenamiento.json"
        detalle = f"{len(orig)} orígenes {orig[0].date()} → {orig[-1].date()} · {int((~np.isnan(ent.y)).sum())} objetivos"
        if p_f2.is_file():
            r2 = json.loads(p_f2.read_text(encoding="utf-8"))
            ok &= (r2["n_origenes"] == len(orig) and pd.Timestamp(r2["primer_origen"]) == orig[0]
                   and pd.Timestamp(r2["ultimo_origen"]) == orig[-1])
            detalle += " · mismos orígenes que la Fase 2"
        reg.check("F3-T03", "Muestras de entrenamiento: objetivos ≤ fin de entrenamiento, orígenes 00:00", ok, detalle)
        print(f"  enc {ent.enc.shape} · dec {ent.dec.shape} · memoria {(ent.enc.nbytes + ent.dec.nbytes) / 2**20:.0f} MB")

    especs = [EspecRed("LSTM", "lstm", c3.lstm_lr, c3.lstm_epocas, c3.lstm_lote, "principal"),
              EspecRed("TFT", "tft", c3.tft_lr, c3.tft_epocas, c3.tft_lote, "principal")]
    if not args.sin_sens:
        especs.append(EspecRed("TFT_sens_lr", "tft", c3.tft_lr_sensibilidad, c3.tft_epocas, c3.tft_lote,
                               "sensibilidad"))

    with crono.etapa("2. Determinismo y reanudación (CPU, subconjunto)"):
        sub = Datos(ent.enc[:c3.n_muestras_test_det], ent.dec[:c3.n_muestras_test_det],
                    ent.est[:c3.n_muestras_test_det], ent.y[:c3.n_muestras_test_det], ent.origenes[:c3.n_muestras_test_det])
        vsub = Datos(val.enc[:2], val.dec[:2], val.est[:2], val.y[:2], val.origenes[:2])
        cpu = torch.device("cpu")
        tmp = out / "tmp_tests"
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
        ok_det = True
        for e in especs[:2]:
            ed = dataclasses.replace(e, lote=16)
            pesos = []
            for r in range(2):
                red, _, _ = entrenar_red(ed, sub, vsub, esc, cfg, c3, cpu, tmp / f"det_{e.nombre}_{r}", sha_csv,
                                         usar_cache=False, epocas=1, verbose=False)
                pesos.append(torch.cat([p.detach().flatten() for p in red.state_dict().values()]))
            ok_det &= bool(torch.equal(pesos[0], pesos[1]))
        reg.check("F3-T04", "Dos entrenamientos con semilla 42 dan pesos idénticos bit a bit (LSTM y TFT, CPU)", ok_det)
        el = dataclasses.replace(especs[0], lote=16)
        a, _, _ = entrenar_red(el, sub, vsub, esc, cfg, c3, cpu, tmp / "rea_a", sha_csv, usar_cache=False,
                               epocas=2, verbose=False)
        entrenar_red(el, sub, vsub, esc, cfg, c3, cpu, tmp / "rea_b", sha_csv, usar_cache=True, epocas=2,
                     verbose=False, detener_tras=1)
        b, _, _ = entrenar_red(el, sub, vsub, esc, cfg, c3, cpu, tmp / "rea_b", sha_csv, usar_cache=True,
                               epocas=2, verbose=False)
        wa = torch.cat([p.flatten() for p in a.state_dict().values()])
        wb = torch.cat([p.flatten() for p in b.state_dict().values()])
        reg.check("F3-T05", "Reanudar tras interrupción reproduce el entrenamiento continuo (pesos idénticos)",
                  bool(torch.equal(wa, wb)))

    with crono.etapa("3. Entrenamiento LSTM / TFT (selección de época en validación 2024)"):
        redes, historiales, metas = {}, [], []
        for e in especs:
            ep = min(e.epocas, args.epocas_max) if args.epocas_max else None
            red, hist, meta = entrenar_red(e, ent, val, esc, cfg, c3, disp, out / "cache_redes" / e.nombre, sha_csv,
                                           usar_cache=not args.sin_cache, epocas=ep)
            redes[e.nombre] = ModeloRed(e.nombre, red, e.tipo, art, esc, c3, disp)
            historiales.append(hist.assign(modelo=e.nombre))
            metas.append({"modelo": e.nombre, "rol": e.rol, **meta})
            print(f"  → {e.nombre}: época seleccionada {meta['mejor_epoca']} · "
                  f"{meta.get('n_parametros', '—')} parámetros")
        historial = pd.concat(historiales, ignore_index=True)
        metas_df = pd.DataFrame(metas)

    with crono.etapa("4. Predicción de ventanas y métricas"):
        tablas, cruces = [], {}
        for nombre, m in redes.items():
            t, cr = predecir_ventanas(m, serie, art, cfg, manifiestos)
            tablas.append(t)
            cruces[nombre] = cr
        pred3 = pd.concat(tablas, ignore_index=True)
        reg.check("F3-T09", "Cuantiles TFT monótonos tras el reordenamiento (P10 ≤ P50 ≤ P90)",
                  bool(((pred3["q10"] <= pred3["q50"]) & (pred3["q50"] <= pred3["q90"]))[pred3["q10"].notna()].all()),
                  "cruce previo al reordenamiento: " + ", ".join(f"{k} {100 * v:.2f} %" for k, v in cruces.items() if k != "LSTM"))
        escala = art.escala_mase["m24"]
        pred2 = _leer_tabla(raiz / "fase2_v01" / "predicciones_largas")
        if pred2 is not None:
            pred2 = pred2.assign(q10=np.nan, q50=np.nan, q90=np.nan)
            comb = pd.concat([pred2, pred3], ignore_index=True)
        else:
            print("  [AVISO] No se encontró la salida de la Fase 2: la comparativa sólo incluye las redes")
            comb = pred3
        comb["origen_t0"] = pd.to_datetime(comb["origen_t0"])
        comb["fecha_valida"] = pd.to_datetime(comb["fecha_valida"])
        met = tabla_metricas(comb, escala, cfg)
        mvent = mae_por_ventana(comb)
        prob = metricas_probabilisticas(pred3, cfg, c3.cuantiles)
        g = met[met["tramo"] == "global"].pivot(index="modelo", columns="conjunto", values="MAE")
        print(g.round(4).to_string())
        print(prob[prob["tramo"] == "global"][["modelo", "conjunto", "PICP", "MPIW", "QL_media"]].round(4).to_string(index=False))

    with crono.etapa("5. Interpretabilidad TFT (selección de variables y atención)"):
        v_te, _ = manifiestos["prueba_corregido"]
        interp = []
        for nombre, m in redes.items():
            if m.tipo != "tft":
                continue
            pe, pdd, ate = interpretabilidad_tft(m, serie, art, cfg, v_te)
            interp.append((nombre, pe.assign(modelo=nombre), pdd.assign(modelo=nombre), ate.assign(modelo=nombre)))
        pesos_vsn = pd.concat([pd.concat([x[1], x[2]]) for x in interp], ignore_index=True)
        atencion = pd.concat([x[3] for x in interp], ignore_index=True)

    with crono.etapa("6. Test antifuga de las redes (cadena completa)"):
        orig_eval, vistos = [], set()
        for conj, (vent, _) in manifiestos.items():
            for t0 in vent["origen_t0"]:
                t0 = pd.Timestamp(t0)
                if t0 not in vistos:
                    vistos.add(t0)
                    orig_eval.append((conj, t0))
        tabs = []
        for i, (nombre, m) in enumerate(redes.items()):
            t = f1.verificar_antifuga(df_crudo, orig_eval, m, art, cfg, modo="causal")
            tabs.append(t)
            reg.check(f"F3-T{6 + i:02d}" if i < 3 else f"F3-T1{i}", f"Antifuga {nombre}: 720 predicciones idénticas "
                      f"bajo {len(cfg.corrupciones)} corrupciones × {len(orig_eval)} orígenes",
                      bool(t["predicciones_identicas"].all() and t["prefijo_procesado_identico"].all()),
                      f"{int(t['predicciones_identicas'].sum())}/{len(t)}")
        antifuga = pd.concat(tabs, ignore_index=True)

    with crono.etapa("7. Exportación"):
        ext = ".parquet" if f1.hay_parquet() else ".csv.gz"
        kw = {"index": False} if ext == ".parquet" else {"index": False, "compression": f1.GZIP_DETERMINISTA}
        archivos = [
            f1.guardar(pred3, out / f"predicciones_redes{ext}", **kw),
            f1.guardar(comb, out / f"predicciones_combinadas_fases2_3{ext}", **kw),
            f1.guardar(met, out / "metricas_puntuales_todas.csv", index=False),
            f1.guardar(prob, out / "metricas_probabilisticas_TFT.csv", index=False),
            f1.guardar(mvent, out / "mae_por_ventana_todas.csv", index=False),
            f1.guardar(historial, out / "historial_entrenamiento.csv", index=False),
            f1.guardar(metas_df, out / "redes_entrenadas.csv", index=False),
            f1.guardar(pesos_vsn, out / "tft_pesos_seleccion_variables.csv", index=False),
            f1.guardar(atencion, out / "tft_atencion_por_rezago.csv", index=False),
            f1.guardar(antifuga, out / "test_antifuga_redes.csv", index=False),
            f1.guardar({"escalas": dataclasses.asdict(esc), "sha256": esc.sha(), "enc": list(ENC_VARS),
                        "dec": list(DEC_VARS)}, out / "escalado_entrenamiento.json"),
            f1.guardar({"config_f1": dataclasses.asdict(cfg), "config_f3": dataclasses.asdict(c3),
                        "torch": torch.__version__, "dispositivo": str(disp), "csv_sha256": sha_csv,
                        "artefactos_sha256": sha_art, "semilla": estado_semilla,
                        "epocas_max_depuracion": args.epocas_max}, out / "config_entorno.json"),
        ]

    figuras: List[Path] = []
    if not args.sin_figuras:
        with crono.etapa("8. Figuras de las fases 1-3"):
            import c17_graficos_v01 as gr
            figuras = gr.generar_todo(raiz=raiz, dir_f3=out, serie=serie, art=art, manifiestos=manifiestos, cfg=cfg)
            reg.check("F3-T10", "Figuras generadas (PNG 300 ppp + PDF vectorial + CSV de datos por figura)",
                      len(figuras) > 0, f"{len([f for f in figuras if f.suffix == '.png'])} figuras")

    tabla_tests = reg.tabla()
    archivos.append(f1.guardar(tabla_tests, out / "tests_resultado.csv", index=False))
    tiempos = crono.tabla()
    archivos.append(f1.guardar(tiempos, out / "tiempos_ejecucion.csv", index=False))
    todos = archivos + figuras
    vol = set(f1.ARCHIVOS_VOLATILES) | {"redes_entrenadas.csv", "historial_entrenamiento.csv"}
    man = {"version": VERSION, "csv_entrada": {"ruta": str(ruta_csv), "sha256": sha_csv},
           "archivos": {str(p.relative_to(out)): {"sha256": f1.sha256_archivo(p), "bytes": p.stat().st_size,
                                                  "volatil": p.name in vol} for p in todos}}
    p_sha = f1.guardar(man, out / "manifiesto_sha256.json")
    zip_path = raiz / f"C17_RutaC_{out.name}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in todos + [p_sha]:
            z.write(p, arcname=f"{out.name}/{p.relative_to(out)}")
    print(f"[SAVE] {zip_path.name} ({f1.tam_legible(zip_path.stat().st_size)})")
    print("\n" + "=" * 78 + "\nRESUMEN DE TESTS")
    print(tabla_tests[["codigo", "estado", "test"]].to_string(index=False))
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
# ===================== CELDA 7 · EJECUTAR FASE 3 =====================
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
import c17_fase1_v01 as f1, c17_graficos_v01 as gr, c17_fase3_v01 as f3
f1, gr, f3 = importlib.reload(f1), importlib.reload(gr), importlib.reload(f3)
argumentos = ["--csv", str(CSV), "--salida", str(SALIDA)]
if not INCLUIR_SENSIBILIDAD_TFT:
    argumentos.append("--sin_sens")
if not USAR_CACHE:
    argumentos.append("--sin_cache")
if EPOCAS_DEPURACION:
    argumentos += ["--epocas_max", str(EPOCAS_DEPURACION)]
codigo_salida = f3.main(argumentos)
DIR_OUT = SALIDA / (f3.VERSION + (f"_dep{EPOCAS_DEPURACION}" if EPOCAS_DEPURACION else ""))
ZIP = SALIDA / f"C17_RutaC_{DIR_OUT.name}.zip"
if codigo_salida != 0:
    raise SystemExit("❌ Hay tests fallidos: revisa la tabla de tests.")
print("✅ Fase 3 completa. Salidas en:", DIR_OUT)
```

```python
# ===================== CELDA 8 · TABLAS =====================
from IPython.display import display
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
L = lambda n: pd.read_csv(DIR_OUT / n)
print("TESTS"); display(L("tests_resultado.csv")[["codigo", "estado", "test", "detalle"]])
met = L("metricas_puntuales_todas.csv")
orden = ["validacion_corregido", "prueba_corregido", "prueba_original"]
print("MAE global (°C) · todos los modelos")
display(met[met.tramo == "global"].pivot(index="modelo", columns="conjunto", values="MAE")[orden].round(4)
        .sort_values("prueba_corregido"))
print("Prueba corregida · MAE por tramo (°C)")
display(met[met.conjunto == "prueba_corregido"].pivot(index="modelo", columns="tramo", values="MAE").round(4))
print("TFT · métricas probabilísticas (prueba corregida)")
pr = L("metricas_probabilisticas_TFT.csv")
display(pr[pr.conjunto == "prueba_corregido"][["modelo", "tramo", "PICP", "MPIW", "frac_bajo_P10",
                                               "frac_sobre_P90", "QL_media"]].round(4))
print("Redes entrenadas"); display(L("redes_entrenadas.csv"))
print("TIEMPOS"); display(L("tiempos_ejecucion.csv"))
```

```python
# ===================== CELDA 9 · FIGURAS =====================
from IPython.display import Image, display
for p in sorted((DIR_OUT / "figuras").glob("Fig*.png")):
    print(p.name)
    display(Image(filename=str(p), width=1000))
```

```python
# ===================== CELDA 10 · DESCARGA =====================
print(f"ZIP: {ZIP} ({ZIP.stat().st_size/1e6:.2f} MB)")
if EN_COLAB and DESCARGAR_ZIP:
    from google.colab import files
    files.download(str(ZIP))
```
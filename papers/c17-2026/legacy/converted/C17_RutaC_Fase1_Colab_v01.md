# C17-2026 · Ruta C (Evaluación Corregida) · Fase 1 — Google Colab

**Ingesta, control de calidad, manifiesto temporal de ventanas y test antifuga**
Estación Huayao (IGP, Junín, 3329 m s. n. m.) · serie horaria 2018–2025 · H = 720 h

**Cómo ejecutar:** `Entorno de ejecución → Ejecutar todo`. No requiere GPU.

| Celda | Qué hace |
|---|---|
| 1 | Parámetros (Drive sí/no, carpeta de salida) |
| 2 | Verifica el entorno y monta Drive |
| 3 | Localiza el CSV en Drive o `/content`; si no lo encuentra, abre el diálogo de subida |
| 4 | Escribe el módulo completo `c17_fase1_v01.py` en el directorio de trabajo (`/content`) |
| 5 | Ejecuta la Fase 1 (≈ 35–60 s) y detiene el notebook si algún test falla |
| 6 | Muestra tests, cobertura de ventanas, test antifuga y referencias |
| 7 | Descarga el ZIP con todas las salidas y el manifiesto SHA-256 |

```python
# ===================== CELDA 1 · PARÁMETROS =====================
USAR_DRIVE = True                       # False: todo se guarda en /content (se pierde al cerrar)
CARPETA_DRIVE = "C17_2026_RutaC"        # carpeta dentro de MyDrive
NOMBRE_CSV = "IGP_EstacionEMA_data_2018_2025.csv"
CALENDARIO = "ambos"                    # "corregido" | "original" | "ambos"
DESCARGAR_ZIP = True
```

```python
# ===================== CELDA 2 · ENTORNO =====================
import sys, platform, importlib
from pathlib import Path
import numpy as np, pandas as pd

EN_COLAB = "google.colab" in sys.modules
print(f"Python {platform.python_version()} · pandas {pd.__version__} · numpy {np.__version__} · Colab={EN_COLAB}")
try:
    import pyarrow
    print(f"pyarrow {pyarrow.__version__} → la serie procesada se guardará en Parquet")
except ImportError:
    print("pyarrow no disponible → la serie procesada se guardará en CSV.GZ")

if int(pd.__version__.split(".")[0]) < 2:
    raise RuntimeError("Se requiere pandas >= 2.0 (DatetimeIndex.as_unit). Ejecuta: !pip install -U pandas")

if EN_COLAB and USAR_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    RAIZ = Path("/content/drive/MyDrive") / CARPETA_DRIVE
else:
    RAIZ = Path("/content" if EN_COLAB else ".") / CARPETA_DRIVE
RAIZ.mkdir(parents=True, exist_ok=True)
SALIDA = RAIZ / "salidas"
print("Raíz del proyecto:", RAIZ.resolve())
```

```python
# ===================== CELDA 3 · CSV DE ENTRADA =====================
candidatos = [RAIZ / NOMBRE_CSV, Path("/content") / NOMBRE_CSV, Path(NOMBRE_CSV),
              Path("/content/drive/MyDrive") / NOMBRE_CSV]
CSV = next((p for p in candidatos if p.is_file()), None)

if CSV is None and EN_COLAB:
    from google.colab import files
    print(f"No se encontró {NOMBRE_CSV}. Selecciona el archivo en el diálogo:")
    subidos = files.upload()
    if not subidos:
        raise FileNotFoundError("No se subió ningún archivo.")
    nombre = next(iter(subidos))
    destino = RAIZ / NOMBRE_CSV
    destino.write_bytes(subidos[nombre])      # se conserva en Drive para próximas ejecuciones
    CSV = destino
if CSV is None:
    raise FileNotFoundError(f"No se encontró {NOMBRE_CSV} en: {[str(c) for c in candidatos]}")

print(f"CSV: {CSV} · {CSV.stat().st_size/1e6:.2f} MB")
print(pd.read_csv(CSV, nrows=3).to_string(index=False))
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
# ===================== CELDA 5 · EJECUTAR FASE 1 =====================
import os
ruta_modulo = os.getcwd()               # en Colab: /content (donde %%writefile dejó el módulo)
if ruta_modulo not in sys.path:
    sys.path.insert(0, ruta_modulo)
import c17_fase1_v01 as f1
f1 = importlib.reload(f1)               # reinicia el cronómetro global y toma cambios del archivo

codigo_salida = f1.main(["--csv", str(CSV), "--salida", str(SALIDA), "--calendario", CALENDARIO])
DIR_OUT = SALIDA / f1.VERSION
ZIP = SALIDA / f"C17_RutaC_{f1.VERSION}.zip"
if codigo_salida != 0:
    raise SystemExit("❌ Hay tests fallidos: revisa la tabla de tests antes de continuar a la Fase 2.")
print("✅ Fase 1 completa. Salidas en:", DIR_OUT)
```

```python
# ===================== CELDA 6 · RESULTADOS =====================
import json
from IPython.display import display

print("TESTS"); display(pd.read_csv(DIR_OUT / "tests_resultado.csv").sort_values("codigo"))

cob = json.loads((DIR_OUT / "manifiesto_cobertura.json").read_text(encoding="utf-8"))
print("COBERTURA DE VENTANAS")
display(pd.DataFrame(cob).T[["horas_totales", "horas_unicas", "horas_solapadas", "fecha_valida_min",
                            "fecha_valida_max", "n_objetivo_valido", "n_objetivo_faltante"]])

for clave in cob:
    print(f"MANIFIESTO · {clave}")
    display(pd.read_csv(DIR_OUT / f"manifiesto_ventanas_{clave}.csv")[
        ["id_ventana", "origen_t0", "ultima_obs_permitida", "fecha_valida_hH",
         "n_objetivo_valido", "n_contexto_faltante_TT", "solape_con_ventanas_previas_h"]])

af = pd.read_csv(DIR_OUT / "test_antifuga_detalle.csv")
print("TEST ANTIFUGA (causal debe ser 100 % idéntico; los controles con fuga deben detectarse)")
display(af.groupby(["modelo", "modo_contexto", "corrupcion"])
          .agg(casos=("predicciones_identicas", "size"),
               identicas=("predicciones_identicas", "sum"),
               prefijo_QC_identico=("prefijo_procesado_identico", "sum"),
               max_abs_dif=("max_abs_dif", "max")).reset_index())

ref = pd.read_csv(DIR_OUT / "referencias_agregado.csv")
print("REFERENCIAS (MAE, RMSE, MBE en °C; MASE con naive estacional m=24 de entrenamiento)")
display(ref.pivot_table(index=["conjunto", "modelo"], columns="tramo", values="MAE").round(4))

qc = json.loads((DIR_OUT / "qc_resumen.json").read_text(encoding="utf-8"))
print("BANDERAS QC:", {k: v for k, v in qc["qc"]["conteo_banderas"].items() if v})
print("ZONA HORARIA:", {k: v for k, v in qc["zona_horaria"].items() if k != "perfil_diurno_TT"})
print("TIEMPOS"); display(pd.read_csv(DIR_OUT / "tiempos_ejecucion.csv"))
```

```python
# ===================== CELDA 7 · DESCARGA =====================
print(f"ZIP: {ZIP} ({ZIP.stat().st_size/1e6:.2f} MB)")
if EN_COLAB and DESCARGAR_ZIP:
    from google.colab import files
    files.download(str(ZIP))
```
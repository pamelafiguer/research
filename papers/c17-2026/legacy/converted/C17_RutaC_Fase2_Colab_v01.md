# C17-2026 · Ruta C (Evaluación Corregida) · Fase 2 — Google Colab

**Variables causales, modelos de árboles, ablación 2×2×2 y sensibilidad de precipitación**

**Cómo ejecutar:** `Entorno de ejecución → Ejecutar todo`. CPU estándar (no requiere GPU).
Duración con orígenes diarios: ≈ 15–25 min en un Colab de 2 núcleos. Los modelos se guardan en
Drive (`cache_modelos/`) con verificación de integridad: si Colab se desconecta, vuelve a
ejecutar todo y los modelos ya entrenados se recuperan sin reentrenar.

| Celda | Qué hace |
|---|---|
| 1 | Parámetros |
| 2 | Instala CatBoost, verifica versiones y monta Drive |
| 3 | Localiza el CSV (Drive o `/content`) o abre el diálogo de subida |
| 4 | Escribe `c17_fase1_v01.py` (dependencia) |
| 5 | Escribe `c17_fase2_v01.py` |
| 6 | Ejecuta la Fase 2 y se detiene si falla algún test |
| 7 | Tablas: tests, comparativa, ablación, efectos factoriales, precipitación, reconciliación, importancia |
| 8 | Descarga el ZIP |

Usa la misma carpeta de salida que el notebook de la Fase 1: así el test **F2-T00** verifica que los
artefactos de entrenamiento (climatología, escala MASE) son idénticos a los de la Fase 1.

```python
# ===================== CELDA 1 · PARÁMETROS =====================
USAR_DRIVE = True
CARPETA_DRIVE = "C17_2026_RutaC"       # la misma que en la Fase 1
NOMBRE_CSV = "IGP_EstacionEMA_data_2018_2025.csv"
MODO_RAPIDO = False                    # True: orígenes cada 168 h (sólo para depurar; NO reportar)
INCLUIR_C1 = True                      # diagnóstico NO operativo con exógenas futuras observadas
USAR_CACHE = True
DESCARGAR_ZIP = True
```

```python
# ===================== CELDA 2 · ENTORNO =====================
import sys, os, platform, importlib, subprocess
from pathlib import Path

def _instalar(paquete):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", paquete], check=True)

for mod, paquete in (("lightgbm", "lightgbm"), ("xgboost", "xgboost"), ("catboost", "catboost")):
    try:
        importlib.import_module(mod)
    except ImportError:
        print(f"Instalando {paquete} ..."); _instalar(paquete)

import numpy as np, pandas as pd, sklearn, lightgbm, xgboost, catboost
print(f"Python {platform.python_version()} · pandas {pd.__version__} · numpy {np.__version__} · "
      f"sklearn {sklearn.__version__} · lightgbm {lightgbm.__version__} · xgboost {xgboost.__version__} · "
      f"catboost {catboost.__version__} · núcleos {os.cpu_count()}")
if tuple(int(x) for x in sklearn.__version__.split(".")[:2]) < (1, 4):
    _instalar("scikit-learn>=1.4")
    raise SystemExit("scikit-learn actualizado: reinicia el entorno (Entorno de ejecución → Reiniciar) y ejecuta todo.")

EN_COLAB = "google.colab" in sys.modules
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
    print(f"No se encontró {NOMBRE_CSV}. Selecciona el archivo:")
    subidos = files.upload()
    if not subidos:
        raise FileNotFoundError("No se subió ningún archivo.")
    CSV = RAIZ / NOMBRE_CSV
    CSV.write_bytes(subidos[next(iter(subidos))])
if CSV is None:
    raise FileNotFoundError(f"No se encontró {NOMBRE_CSV} en {[str(c) for c in candidatos]}")
print(f"CSV: {CSV} · {CSV.stat().st_size/1e6:.2f} MB")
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
%%writefile c17_fase2_v01.py
# -*- coding: utf-8 -*-
"""
==============================================================================
C17-2026 · Ruta C (Evaluación Corregida) · FASE 2
Ingeniería de variables causales, modelos de árboles, ablación 2×2×2 en
LightGBM y sensibilidad de la política de precipitación (P0 / P1 / P2)
==============================================================================
Depende de: c17_fase1_v01.py (mismo directorio). No reajusta nada de la Fase 1:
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
python c17_fase2_v01.py --csv IGP_EstacionEMA_data_2018_2025.csv --salida salidas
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
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c17_fase1_v01 as f1  # noqa: E402

VERSION = "fase2_v01"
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
    ap.add_argument("--salida", default="salidas_C17_RutaC")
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
    out = raiz / (VERSION + ("_rapido" if args.rapido else ""))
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
        for e in especs:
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
        for e in especs:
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
```

```python
# ===================== CELDA 6 · EJECUTAR FASE 2 =====================
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
import c17_fase1_v01 as f1
import c17_fase2_v01 as f2
f1 = importlib.reload(f1)
f2 = importlib.reload(f2)

argumentos = ["--csv", str(CSV), "--salida", str(SALIDA)]
if MODO_RAPIDO:
    argumentos.append("--rapido")
if not INCLUIR_C1:
    argumentos.append("--sin_c1")
if not USAR_CACHE:
    argumentos.append("--sin_cache")
codigo_salida = f2.main(argumentos)

DIR_OUT = SALIDA / (f2.VERSION + ("_rapido" if MODO_RAPIDO else ""))
ZIP = SALIDA / f"C17_RutaC_{DIR_OUT.name}.zip"
if codigo_salida != 0:
    raise SystemExit("❌ Hay tests fallidos: revisa la tabla de tests antes de continuar.")
print("✅ Fase 2 completa. Salidas en:", DIR_OUT)
```

```python
# ===================== CELDA 7 · RESULTADOS =====================
from IPython.display import display
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
L = lambda n: pd.read_csv(DIR_OUT / n)

print("TESTS"); display(L("tests_resultado.csv")[["codigo", "estado", "test", "detalle"]])

met = L("metricas_todas.csv")
orden = ["validacion_corregido", "prueba_corregido", "prueba_original"]
print("COMPARATIVA · MAE global (°C)")
comp = L("tabla_comparativa_modelos.csv")
display(comp[comp.tramo == "global"].pivot(index="modelo", columns="conjunto", values="MAE")[orden].round(4))
print("COMPARATIVA · prueba corregida por tramo de horizonte (MAE °C)")
display(comp[comp.conjunto == "prueba_corregido"].pivot(index="modelo", columns="tramo", values="MAE").round(4))
print("COMPARATIVA · prueba corregida, métricas globales")
display(comp[(comp.conjunto == "prueba_corregido") & (comp.tramo == "global")]
        [["modelo", "escenario", "n", "MAE", "RMSE", "MBE", "MASE"]].round(4))

print("ABLACIÓN 2×2×2 LightGBM · MAE global y por tramo (prueba corregida)")
ab = met[met.modelo.str.startswith("LightGBM") & met.modelo.str.endswith("|P2|C0")]
display(ab[ab.conjunto == "prueba_corregido"].pivot(index="modelo", columns="tramo", values="MAE").round(4))
print("EFECTOS FACTORIALES (efecto = MAE medio con el factor '+' − MAE medio con '−'; negativo = mejora)")
display(L("ablacion_efectos_factoriales.csv").round(4))

print("PRECIPITACIÓN P0 / P1 / P2 (LightGBM principal)")
pr = L("precipitacion_P0_P1_P2.csv")
display(pr[pr.tramo == "global"][["conjunto", "politica_rr", "MAE", "RMSE", "delta_MAE_vs_P2"]].round(5))
vr = L("precipitacion_ventanas_con_RR_faltante.csv")
print("Ventanas con RR faltante en las 720 h de historia:"); display(vr[vr.horas_RR_faltante_en_lookback > 0])

print("RECONCILIACIÓN CON CIFRAS PREVIAS (MAE global, °C)"); display(L("reconciliacion_cifras_previas.csv").round(4))
print("IMPORTANCIA (LightGBM principal, top 20 por ganancia)"); display(L("importancia_LightGBM_principal.csv").head(20).round(4))
print("TIEMPOS"); display(L("tiempos_ejecucion.csv"))
```

```python
# ===================== CELDA 8 · DESCARGA =====================
print(f"ZIP: {ZIP} ({ZIP.stat().st_size/1e6:.2f} MB)")
if EN_COLAB and DESCARGAR_ZIP:
    from google.colab import files
    files.download(str(ZIP))
```
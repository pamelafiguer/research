# Leakage-free evaluation of 720-hour air temperature forecasts at a high-Andean station

**Gradient boosting, LSTM and Temporal Fusion Transformer against climatology — reproducibility notebook**

Moisés Evangelista Gamarra · Daniel Antony Chura Revilla
Servicio Nacional de Adiestramiento en Trabajo Industrial (SENATI), Lima, Peru · corresponding author: mevangelistag@senati.pe

This notebook reproduces every number, table and figure of the revised manuscript from the raw hourly
record of the Huayao automatic weather station (Geophysical Institute of Peru, 3329 m a.s.l., 2018–2025).
It runs end to end in Google Colab with `Runtime → Run all`; a GPU runtime (T4) is recommended for the
neural networks. All code is contained in this notebook: Section 3 writes the six source modules to disk
and Sections 4–7 execute them.

### Evaluation protocol (summary)

| Element | Specification |
|---|---|
| Target | Hourly air temperature $TT$, lead times $h = 1,\dots,720$; valid time $= t_0 + (h-1)$ h |
| Information set (scenario **C0**, operational) | Observations up to $t_0 - 1$ h, plus calendar, lead time and the training climatology |
| Diagnostic scenario **C1** (non-operational) | C0 plus observed $HR$, $u$, $v$, $T_{dep}$ at each valid time; reported only to explain earlier results |
| Training | 2018-01-01 00:00 – 2023-12-31 23:00 (local time, UTC−5); all climatologies, scalers and parameters fitted here |
| Validation | 12 origins every 30 days from 2024-01-01 (epoch selection of the neural networks only) |
| Test | 12 origins every 30 days from 2025-01-01 (8,640 distinct hours, no overlap); original calendar kept for reconciliation |
| Models | Month–hour climatology, daily persistence, LightGBM, XGBoost, CatBoost, Random Forest, LSTM, TFT (+ TFT with learning rate $10^{-3}$ as a declared sensitivity run) |
| Anti-leakage test | All data at or after $t_0$ replaced in 5 ways at 33 origins; forecasts must stay bitwise identical; 3 negative controls must be detected |
| Inference | Forecast origin as the unit of replication: DM-HLN and exact Wilcoxon on 12 window means; paired window bootstrap and within-window moving block bootstrap (B = 5000; blocks 24/72/168 h); Holm within secondary families |
| Seed | 42 (Python, NumPy, PyTorch) |

### Structure of this notebook

| Section | Content | Approx. time (Colab) |
|---|---|---|
| 1 | Configuration | — |
| 2 | Environment: pinned library versions, Google Drive, GPU | 1–2 min |
| 3 | Input data and integrity check (SHA-256) | < 1 min |
| 4 | Source modules (written to `c17_src/`) | < 1 min |
| 5 | **Phase 1** — ingestion, quality control, forecast-origin manifest, anti-leakage test | ≈ 1 min |
| 6 | **Phase 2** — causal predictors, tree ensembles, 2×2×2 ablation, precipitation policies, C1 | ≈ 15–25 min (CPU) |
| 7 | **Phase 3** — LSTM and TFT, probabilistic metrics, figures of phases 1–3 | ≈ 15–30 min (GPU); ≈ 45 min (CPU) |
| 8 | **Phase 4** — statistical inference, bootstrap, LaTeX/CSV/XLSX tables, figures 15–21 | ≈ 1–2 min |
| 9 | Manuscript tables regenerated from the outputs | < 1 min |
| 10 | Manuscript figures (numbered as in the article) | < 1 min |
| 11 | Reproducibility report: 44 automated tests, comparison with the reported values, hashes | < 1 min |
| 12 | Archive with code and results | ≈ 1 min |

Trained models and network checkpoints are cached with integrity checks. If Colab disconnects,
run all cells again: completed models are reloaded and training resumes at the last finished epoch.

### Data

Hourly records of the automatic weather station of the Laboratorio de Microfísica Atmosférica y Radiación
(LAMAR), Instituto Geofísico del Perú, published on the Peruvian open-data platform (Plataforma Nacional de
Datos Abiertos), dataset version of 26 May 2026, license ODC-By. File used:
`IGP_EstacionEMA_data_2018_2025.csv`, SHA-256 `16eac745a96277b467300e461a7be5fd57df07228ed9d0c798d14d4d2222f410`.
Download URL: **[to be completed by the authors]**.

### Glossary of identifiers

The source code, log messages and output file names use Spanish identifiers. The most frequent ones are:

| Identifier | Meaning | Identifier | Meaning |
|---|---|---|---|
| `fase1_v01` … `fase4_v01` | output folder of Phase 1 … 4 | `prueba_corregido` | 2025 test, corrected calendar (main) |
| `validacion_corregido` | 2024 validation windows | `prueba_original` | 2025 test, original calendar (reconciliation only) |
| `origen_t0`, `fecha_valida` | forecast origin, valid time | `tramo` | lead-time band (`001-024`, …, `337-720`, `global`) |
| `modelo` | model identifier | `LightGBM\|W1\|D1\|anom\|P2\|C0` | wind on, $T_{dep}$ on, anomaly target, policy P2, scenario C0 |
| `REF\|Climatologia` | month–hour climatology | `REF\|Persistencia_diaria` | daily persistence |
| `TFT_sens_lr` | TFT with learning rate $10^{-3}$ | `C1` / `oraculo` | diagnostic scenario with observed future predictors |
| `dMAE` | MAE(A) − MAE(B) | `IC_*_inf/sup` | lower/upper bound of a 95 % interval |
| `IC_cluster` | window (cluster) bootstrap interval | `IC_MBB24/72/168` | within-window moving block bootstrap interval |
| `n_ventanas_A_mejor` | windows in which model A has the lower MAE | `p_Holm` | Holm-adjusted p-value |
| `tests_resultado.csv` | automated test results (`PASA` = pass) | `figuras/`, `tablas/` | figures, tables |
| `manifiesto_sha256.json` | SHA-256 of every output file | `cache_modelos/`, `cache_redes/` | trained-model caches |

## 1. Configuration

Default values reproduce the manuscript. `USE_DRIVE = True` stores inputs, caches and results in
`MyDrive/C17_RutaC_reproducibility`, which allows resuming after a disconnection.

```python
# ============================== 1 · CONFIGURATION ==============================
USE_DRIVE = True                          # False: everything stays in /content (lost when the runtime ends)
PROJECT_DIR = "C17_RutaC_reproducibility" # folder inside MyDrive (or inside the working directory)
CSV_NAME = "IGP_EstacionEMA_data_2018_2025.csv"
EXPECTED_CSV_SHA256 = "16eac745a96277b467300e461a7be5fd57df07228ed9d0c798d14d4d2222f410"
STRICT_INPUT_HASH = True                  # stop if the input file differs from the one used in the article

PIN_VERSIONS = True                       # install the library versions used for the article (see Section 2)
INCLUDE_C1 = True                         # non-operational diagnostic with observed future predictors
INCLUDE_TFT_SENSITIVITY = True            # TFT with learning rate 1e-3 (declared sensitivity run)
USE_CACHE = True                          # reuse verified models/checkpoints from a previous run
B_BOOTSTRAP = 5000                        # bootstrap replicates (article: 5000)

INCLUDE_TRAINED_MODELS_IN_ARCHIVE = True  # add model caches (~30 MB) to the final archive
DOWNLOAD_ARCHIVE = True                   # download the final archive at the end (Colab)
```

## 2. Environment

The libraries that determine the fitted models are pinned to the versions used for the article.
NumPy, pandas, SciPy and PyTorch are taken from the Colab image and recorded in the report; the article
used NumPy 2.4.6, pandas 2.2.3, SciPy 1.16.3 and PyTorch 2.14.1 (CUDA) with Python 3.13.
If a library had already been imported when a pinned version is installed, the runtime restarts once
automatically; then run all cells again.

```python
# ============================== 2a · PINNED LIBRARIES ==============================
import os, sys, subprocess
from importlib import metadata

PINNED = {"lightgbm": "4.6.0", "xgboost": "3.4.1", "catboost": "1.2.10",
          "scikit-learn": "1.6.1", "openpyxl": None, "pyarrow": None}
IN_COLAB = "google.colab" in sys.modules

def _installed(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None

to_install = []
for pkg, ver in PINNED.items():
    cur = _installed(pkg)
    if cur is None or (PIN_VERSIONS and ver is not None and cur != ver):
        to_install.append(f"{pkg}=={ver}" if (PIN_VERSIONS and ver) else pkg)

if to_install:
    print("Installing:", " ".join(to_install))
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *to_install], check=True)
    preloaded = [m for m in ("numpy", "scipy", "sklearn", "lightgbm", "xgboost", "catboost") if m in sys.modules]
    if preloaded and IN_COLAB:
        print(f"{preloaded} were already imported: restarting the runtime to load the installed versions. "
              "When it reconnects, run all cells again.")
        os.kill(os.getpid(), 9)
    elif preloaded:
        raise SystemExit(f"Restart the kernel: {preloaded} were imported before the installation.")
for pkg, ver in PINNED.items():
    cur = _installed(pkg)
    flag = "" if (ver is None or cur == ver) else f"   (article: {ver})"
    print(f"{pkg:<14}{cur}{flag}")
```

```python
# ============================== 2b · RUNTIME, DRIVE AND GPU ==============================
import platform, importlib, json, hashlib, shutil, time
from pathlib import Path
import numpy as np, pandas as pd, scipy, matplotlib
import sklearn, lightgbm, xgboost, catboost
try:
    import torch
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch"], check=True)
    import torch

if int(pd.__version__.split(".")[0]) < 2:
    raise RuntimeError("pandas >= 2.0 is required.")

if IN_COLAB and USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    ROOT = Path("/content/drive/MyDrive") / PROJECT_DIR
else:
    ROOT = (Path("/content") if IN_COLAB else Path.cwd()) / PROJECT_DIR
ROOT.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "outputs"                      # phase outputs: OUT/fase1_v01 ... OUT/fase4_v01
OUT.mkdir(exist_ok=True)
SRC = Path("c17_src").resolve()             # source modules (Section 4)
SRC.mkdir(exist_ok=True)

ENV = {
    "python": platform.python_version(), "platform": platform.platform(),
    "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
    "matplotlib": matplotlib.__version__, "scikit-learn": sklearn.__version__,
    "lightgbm": lightgbm.__version__, "xgboost": xgboost.__version__, "catboost": catboost.__version__,
    "torch": torch.__version__,
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "cpu_cores": os.cpu_count(), "colab": IN_COLAB,
    "date_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
}
for k, v in ENV.items():
    print(f"{k:<13}{v}")
if not ENV["gpu"]:
    print("\nNo GPU detected: Phase 3 will run on CPU (slower). Runtime → Change runtime type → T4 GPU.")
print("\nProject folder:", ROOT)
```

## 3. Input data

The CSV is searched in the project folder, in `/content` and in `MyDrive`; if it is not found, an upload
dialog opens and the file is stored in the project folder. Its SHA-256 must match the file used for the
article; a different file (for example, a later version of the open dataset) stops the run unless
`STRICT_INPUT_HASH = False`.

```python
# ============================== 3 · INPUT DATA ==============================
candidates = [ROOT / CSV_NAME, Path("/content") / CSV_NAME, Path(CSV_NAME), Path("/content/drive/MyDrive") / CSV_NAME]
CSV = next((p for p in candidates if p.is_file()), None)
if CSV is None and IN_COLAB:
    from google.colab import files
    print(f"{CSV_NAME} not found. Select the file:")
    uploaded = files.upload()
    if not uploaded:
        raise FileNotFoundError("No file was uploaded.")
    CSV = ROOT / CSV_NAME
    CSV.write_bytes(uploaded[next(iter(uploaded))])
if CSV is None:
    raise FileNotFoundError(f"{CSV_NAME} not found in {[str(c) for c in candidates]}")
if CSV.parent != ROOT:
    shutil.copy2(CSV, ROOT / CSV_NAME)
    CSV = ROOT / CSV_NAME

def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()

CSV_SHA256 = sha256_file(CSV)
print(f"CSV     : {CSV} ({CSV.stat().st_size / 1e6:.2f} MB)")
print(f"SHA-256 : {CSV_SHA256}")
if CSV_SHA256 == EXPECTED_CSV_SHA256:
    print("✅ Identical to the file used for the article.")
elif STRICT_INPUT_HASH:
    raise SystemExit("❌ The input file differs from the one used for the article. "
                     "Use that file or set STRICT_INPUT_HASH = False (results will then differ).")
else:
    print("⚠️ Different input file: results will not match the article exactly.")
display(pd.read_csv(CSV, nrows=5))
```

## 4. Source modules

The six modules below are written to `c17_src/`. The four computational modules are byte-for-byte the code
that produced the results of the article; the two figure modules contain the English labels and captions
used in the manuscript.

| Module | Role |
|---|---|
| `c17_fase1_v01.py` | Ingestion, quality control, derived variables ($u$, $v$, $T_{dep}$), forecast-origin manifests, training-only artefacts, causal forecast context, reference forecasts, anti-leakage test |
| `c17_fase2_v01.py` | Causal predictors, direct multi-horizon tree ensembles (LightGBM, XGBoost, CatBoost, Random Forest), 2×2×2 ablation, precipitation policies P0/P1/P2, diagnostic C1 |
| `c17_graficos_v01.py` | Figures 1–14 of the pipeline (English), called by Phase 3 |
| `c17_fase3_v01.py` | LSTM and Temporal Fusion Transformer (PyTorch), quantile outputs, probabilistic metrics, interpretability |
| `c17_graficos_f4_v01.py` | Figures 15–21 of the pipeline (English), called by Phase 4 |
| `c17_fase4_v01.py` | Paired statistical inference (DM-HLN, Wilcoxon, bootstrap, HAC sensitivity, Holm) and reproducible tables |

### 4.1 `c17_fase1_v01.py` — data, quality control, manifests and anti-leakage test

```python
%%writefile c17_src/c17_fase1_v01.py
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

### 4.2 `c17_fase2_v01.py` — tree ensembles, ablation and precipitation policies

```python
%%writefile c17_src/c17_fase2_v01.py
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

### 4.3 `c17_graficos_v01.py` — figures of phases 1–3

```python
%%writefile c17_src/c17_graficos_v01.py
# -*- coding: utf-8 -*-
"""
==============================================================================
C17-2026 · Route C · Publication figures, phases 1-3 (English labels)
==============================================================================
Called at the end of Phase 3 (c17_fase3_v01.py). Writes 14 figures to
<dir_f3>/figuras/:
  FigNN_name.png (300 dpi) · FigNN_name.pdf (vector) · FigNN_name_datos.csv
  (the exact data plotted in the figure)
and the booklet figures_C17_phases1-3_EN.pdf with every figure and its caption.

Visual conventions (fixed across all figures)
--------------------------------------------
* Each model keeps its colour and marker in every figure (categorical palette
  checked for colour-vision deficiency; light tones always carry a marker).
* Reference forecasts in neutral ink; C1 (non-operational diagnostic) in
  violet with hatching and always labelled as diagnostic.
* Magnitude heat maps: sequential blue ramp; signed quantities (skill,
  effects): diverging blue-red ramp with a grey midpoint.
Widths: 190 mm (Elsevier double column) or 90 mm (single column).
Identifiers and data-file column names are in Spanish; see the glossary in the
notebook (e.g. prueba_corregido = corrected 2025 test, tramo = lead-time band).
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

def letra(ax, s: str, pad=None) -> None:
    kw = {} if pad is None else {"pad": pad}
    ax.set_title(f"({s})  " + ax.get_title(loc="left"), loc="left", **kw)

def cmap_secuencial():
    return LinearSegmentedColormap.from_list("azul", AZUL_RAMPA)

def cmap_divergente():
    return LinearSegmentedColormap.from_list("div", DIVERGENTE)

def texto_sobre(color_rgba) -> str:
    r, g, b = color_rgba[:3]
    return "white" if (0.2126 * r + 0.7152 * g + 0.0722 * b) < 0.5 else TINTA

# English captions used in the figure booklets (the Spanish 'leyenda' arguments
# passed by the plotting functions are kept only as a fallback).
CAPTIONS_EN: Dict[str, str] = {
    'Fig01_series_partition': 'Hourly air temperature at Huayao (2018-2025). (a) Daily mean and daily range with the training (2018-2023), validation (2024) and test (2025) periods. (b) Missing hours per month; every gap is a logger outage in which all six variables are missing simultaneously.',
    'Fig02_climatology': 'Month-hour climatology of air temperature fitted on the training block (2018-2023) only. It is the baseline of the anomaly decomposition, the climatological reference forecast and a known-in-advance decoder input.',
    'Fig03_window_design': 'Evaluation calendars: 12 origins x 720 h per set (h = 1 at the origin t0; last admissible observation t0 - 1 h). The corrected calendars (origins every 30 days) cover 8,640 distinct hours without overlap; the original calendar (first day of each month) covers 8,592 distinct hours, repeats 48 h between February and March and leaves days unevaluated (red marks).',
    'Fig04_antileakage_test': 'Anti-leakage test at 33 origins: every observation with time stamp >= t0 was replaced in five ways before forecasting and the 720 forecasts were compared bitwise with those obtained from clean data. All operational models (C0) produce identical forecasts; the three negative controls with deliberate leakage are detected in every case. Last column: largest absolute change in the forecasts.',
    'Fig05_MAE_by_lead_time': 'MAE by lead day in the 2025 test (corrected calendar, scenario C0); each point pools 24 lead hours over the 12 windows. Shaded bands mark the lead-time bands used in the tables. (a) Neural networks with LightGBM and the reference forecasts; (b) tree ensembles and climatology.',
    'Fig06_skill_vs_climatology': 'MAE skill relative to the month-hour climatology (%) by lead-time band in (a) the 2024 validation windows and (b) the 2025 test. Positive values (blue) indicate a lower error than climatology.',
    'Fig07_factorial_ablation': "2 x 2 x 2 ablation with LightGBM (scenario C0, precipitation policy P2). (a) Global MAE of the eight configurations in validation, corrected test and original calendar; (b) Yates effects by lead-time band in the corrected test (blue: the 'present' or anomaly level reduces the error).",
    'Fig08_reconciliation': 'Global MAE on the original 2025 calendar for all models and for the C1 diagnostic, compared with the MAE values reported in the original submission (vertical lines; table numbers refer to the original submission).',
    'Fig09_precipitation_sensitivity': 'Precipitation policies with LightGBM: MAE of P0 (no rainfall predictors) and P1 (missing hours set to 0 mm plus a missingness mask) minus the MAE of P2 (training climatology plus mask), by lead-time band, in validation, corrected test and original calendar. Panel titles give the number of windows whose 720-h history contains missing rainfall.',
    'Fig10_forecast_examples': 'Forecasts issued on 1 January 2025 (a, b) and 30 June 2025 (c, d): first 168 h hourly (a, c) and daily means over 720 h (b, d) for the observations, the climatology, LightGBM, the LSTM and the TFT (P50 and P10-P90 interval).',
    'Fig11_TFT_calibration': 'Probabilistic evaluation of the TFT by lead-time band in the 2025 test: (a) P10-P90 coverage (nominal 0.80); (b) mean interval width; (c) fractions of observations below P10 and above P90 (nominal 0.10 each). Solid: learning rate of the original submission; hatched/dashed: sensitivity run with learning rate 1e-3.',
    'Fig12_learning_curves': 'Training and validation losses by epoch for (a) the LSTM and (b) the TFT with the original learning rate and with 1e-3. Stars mark the epochs selected on the 12 validation windows of 2024.',
    'Fig13_interpretability': 'Descriptive interpretability. (a) Relative gain of the 15 most important LightGBM predictors; (b) mean variable-selection weights of the TFT (encoder and decoder); (c) mean TFT attention over the 360-h encoder window. These summaries describe model behaviour, not physical causation.',
    'Fig14_MAE_by_window': 'MAE in each of the 12 test windows (labelled by origin) for climatology, LightGBM, LSTM and TFT. Windows are the paired units of statistical inference.',
    'Fig15_LightGBM_vs_TFT': 'LightGBM versus TFT in the 2025 test. (a) Delta MAE with 95% intervals from the t interval on the 12 window means (DM-HLN), the window (cluster) bootstrap and the within-window moving block bootstrap with blocks of 24, 72 and 168 h. (b) Delta MAE by lead-time band with window-bootstrap intervals for the TFT as specified (filled) and the sensitivity run with learning rate 1e-3 (open, dashed).',
    'Fig16_secondary_comparisons': 'Secondary comparisons in the 2025 test: Delta MAE with 95% window-bootstrap intervals, unadjusted DM-HLN p-values and Holm-adjusted p-values (family of 12 tests). With 12 origins the percentile window-bootstrap interval can exclude zero while the t-based test is not significant; decisions rest on the test.',
    'Fig17_window_differences': 'Mean loss differential in each 2025 test window for LightGBM minus (a) the TFT and (b) the TFT sensitivity run. Negative bars favour LightGBM; the horizontal line marks the mean over the 12 windows.',
    'Fig18_MAE_bands_CI': 'MAE by lead-time band in the 2025 test with 95% window-bootstrap intervals (B = 5000). The interval widths, comparable to the differences between models, reflect the variability between origins.',
    'Fig19_TFT_probabilistic_CI': 'Probabilistic evaluation of the TFT by lead-time band in the 2025 test with 95% window-bootstrap intervals: (a) P10-P90 coverage (nominal 0.80); (b) mean quantile loss.',
    'Fig20_DM_bandwidth': 'Hourly Diebold-Mariano statistic for LightGBM minus TFT as a function of the HAC bandwidth L (Bartlett kernel, autocovariances computed within windows only). The shaded band marks |z| < 1.96; stars mark the window-level DM-HLN statistic, the primary specification.',
    'Fig21_ablation_precipitation_CI': '(a) Yates effects of the 2 x 2 x 2 ablation on the global test MAE with 95% window-bootstrap intervals and Holm-adjusted p-values. (b) MAE of precipitation policies P0 and P1 relative to P2 by lead-time band, with 95% window-bootstrap intervals.',
}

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
        self.figs.append((nombre, CAPTIONS_EN.get(nombre, leyenda), fig))
        print(f"[FIG] {nombre} ({(self.carpeta / (nombre + '.png')).stat().st_size / 1024:.0f} KB png)")

    def cuadernillo(self) -> Path:
        p = self.carpeta / "figures_C17_phases1-3_EN.pdf"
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
    a.set_title("Hourly air temperature at Huayao (3329 m a.s.l.) and temporal partition", pad=30)
    letra(a, "a", pad=30)
    b.bar(falt.index, falt.values, width=24, color=TINTA3, align="edge")
    b.set_ylabel("Missing\nhours / month")
    b.set_title("Missing hours (logger outages: all six variables simultaneously)")
    letra(b, "b")
    b.set_xlim(pd.Timestamp(cfg.inicio_serie), pd.Timestamp(cfg.fin_serie))
    datos = d.reset_index().rename(columns={"ts": "fecha", "mean": "TT_media", "min": "TT_min", "max": "TT_max"})
    datos = datos.merge(falt.rename("horas_faltantes_mes").reset_index().rename(columns={"ts": "fecha"}), on="fecha", how="left")
    W.guardar(fig, "Fig01_series_partition", datos,
              "Serie horaria de temperatura del aire (TT) de la EMA Huayao 2018–2025: media diaria y rango diario; "
              "sombreado: bloques de entrenamiento, validación y prueba. (b) Horas sin registro por mes; todas "
              "corresponden a caídas simultáneas de las seis variables.")

def fig02_climatologia(W: Escritor, art):
    m = art.clim["TT"]
    fig, ax = plt.subplots(figsize=(120 * MM, 62 * MM))
    im = ax.imshow(m, aspect="auto", cmap=cmap_secuencial(), origin="upper")
    ax.set_xticks(range(0, 24, 3))
    ax.set_xticklabels([f"{h:02d}" for h in range(0, 24, 3)])
    meses = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    ax.set_yticks(range(12))
    ax.set_yticklabels(meses)
    ax.set_xlabel("Local time (UTC−5)")
    ax.grid(False)
    i_max, i_min = np.unravel_index(np.argmax(m), m.shape), np.unravel_index(np.argmin(m), m.shape)
    for (r, c), t in ((i_max, "max"), (i_min, "min")):
        ax.text(c, r, f"{m[r, c]:.1f}", ha="center", va="center", fontsize=6,
                color=texto_sobre(im.cmap(im.norm(m[r, c]))))
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Mean TT (°C)")
    cb.outline.set_linewidth(0.4)
    ax.set_title("Month–hour climatology of TT (training block 2018–2023 only)")
    datos = pd.DataFrame(m, index=meses, columns=[f"h{h:02d}" for h in range(24)]).reset_index(names="mes")
    W.guardar(fig, "Fig02_climatology", datos,
              "Month–hour climatology de la temperatura ajustada exclusivamente con el bloque de entrenamiento; "
              "es la base de la descomposición en anomalía térmica, del modelo de referencia climatológico y de "
              "las entradas del decodificador del TFT. Se rotulan el máximo y el mínimo.")

def fig03_ventanas(W: Escritor, manifiestos):
    filas = [("validacion_corregido", "Validation 2024\n(every 30 days)", "#2a78d6"),
             ("prueba_corregido", "Test 2025\n(every 30 days)", "#eb6834"),
             ("prueba_original", "Test 2025\n(1st of each month)", TINTA3)]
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
        txt = f"{len(fv):,} unique h · " + (f"{sol} h overlapping" if sol else "no overlap")
        ax.text(367, y, txt.replace(",", " "), va="center", ha="left", fontsize=6.8, color=TINTA2)
    v = manifiestos["prueba_original"][0]
    k2 = v[v["solape_con_ventanas_previas_h"] > 0]
    for _, w in k2.iterrows():
        t0 = pd.Timestamp(w["origen_t0"])
        x0 = (t0 - pd.Timestamp(year=t0.year, month=1, day=1)) / pd.Timedelta(days=1)
        ax.add_patch(Rectangle((x0, -0.3), 2, 0.6, fc="none", ec=CRITICO, lw=1.0, hatch="////", zorder=4))
        ax.annotate("48 h overlap (Feb → Mar)", xy=(x0 + 1, 0.3), xytext=(x0 + 8, 0.5), fontsize=6.3, va="center",
                    color=TINTA2, arrowprops=dict(arrowstyle="-", lw=0.6, color=TINTA2))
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
    nombres = {"Climatologia_mes_hora": "Climatology", "Persistencia_diaria": "Daily persistence",
               "Oraculo_control": "Oracle (reads future TT)"}
    t["fila"] = t.apply(lambda r: (nombres.get(r["modelo"], etq(r["modelo"])) +
                                   (" · leak at t0" if r["modo_contexto"] == "fuga_t0" else "")), axis=1)
    t["control"] = t["modo_contexto"] != "causal"
    corr = ["nulos", "aleatorio_plausible", "extremo", "permutacion", "truncado"]
    corr_etq = ["Missing\n(NaN)", "Plausible\nrandom", "Extreme\n(9999)", "Permutation", "Truncation"]
    agg = (t.groupby(["fila", "control", "corrupcion"])
           .agg(n=("predicciones_identicas", "size"), iguales=("predicciones_identicas", "sum"),
                maxdif=("max_abs_dif", "max")).reset_index())
    operativos = list(dict.fromkeys(t.loc[~t["control"], "fila"]))
    controles = list(dict.fromkeys(t.loc[t["control"], "fila"]))
    filas = ([("hdr", "Operational models (C0) — expected: identical forecast")] + [("f", f) for f in operativos] +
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
    W.guardar(fig, "Fig04_antileakage_test", agg,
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
    for ax, lista, titulo in ((axs[0], pa, "Neural networks and references"),
                              (axs[1], pb, "Tree ensembles and climatology")):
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
        ax.set_xlabel("Lead day (log scale; each day pools 24 h)")
        ax.set_title(titulo, pad=16)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    axs[0].set_ylabel("MAE (°C)")
    letra(axs[0], "a", pad=16)
    letra(axs[1], "b", pad=16)
    W.guardar(fig, "Fig05_MAE_by_lead_time", d.assign(modelo_etiqueta=d["modelo"].map(etq)),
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
              "Habilidad relativa a la climatología mes-hora, 100·(1 − MAE_modelo / MAE_climatología), por tramo de "
              "horizonte. Azul: mejor que la climatología; rojo: peor. La escala se satura en ±30 % para no "
              "ocultar diferencias pequeñas (el valor exacto se rotula en cada celda).")

def fig07_ablacion(W: Escritor, met2: pd.DataFrame, efectos: pd.DataFrame):
    ids = [m for m in met2["modelo"].unique() if m.startswith("LightGBM|") and m.endswith("|P2|C0")]
    def desc(m):
        p = m.split("|")
        return f"{'+' if p[1] == 'W1' else '−'}wind  {'+' if p[2] == 'D1' else '−'}T_dep  " \
               f"{'anomaly' if p[3] == 'anom' else 'absolute'}"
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
    a.set_xlabel("Overall MAE (°C)")
    a.set_title("MAE of the 8 configurations")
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
    b.set_xticklabels([TRAMOS_ETQ[c] for c in cols], fontsize=6.0)
    b.set_xlabel("Lead-time band (h)")
    b.set_yticks(range(len(fil)))
    b.set_yticklabels(fil_etq)
    b.grid(False)
    b.tick_params(length=0)
    for s in b.spines.values():
        s.set_visible(False)
    b.set_title("Factorial effects, corrected test")
    letra(b, "b")
    cb = fig.colorbar(im, ax=b, fraction=0.04, pad=0.02)
    cb.set_label("ΔMAE (°C)\nblue: '+' level reduces error")
    cb.outline.set_linewidth(0.4)
    datos = g.assign(configuracion=g["modelo"].map(desc))
    W.guardar(fig, "Fig07_factorial_ablation", datos,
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
        ax.text(v, len(filas) - 0.5 + 0.55 * nivel, f"{('Table 8 C', 'Table 8 D', 'Table 7')[k]}: {v:.4f}", ha="center", va="bottom",
                fontsize=6.2, color=CRITICO, bbox=dict(fc="white", ec="none", pad=0.6), zorder=6)
    ax.set_yticks(range(len(filas)))
    ax.set_yticklabels([etq(m) for m in filas][::-1])
    ax.set_xlabel("Overall MAE, test 2025 with the original calendar of the article (°C)")
    ax.set_xlim(0, max(g[filas].max(), max(previos)) * 1.12)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.6, len(filas) + 1.35)
    ax.set_title("Reconciliation with the previously reported MAE values", pad=4)
    datos = pd.DataFrame({"modelo": filas, "etiqueta": [etq(m) for m in filas], "MAE_prueba_original": g[filas].values})
    datos.attrs = {}
    W.guardar(fig, "Fig08_reconciliation", datos,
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
        ax.set_xticklabels([TRAMOS_ETQ[c] for c in cols], rotation=35, ha="right", fontsize=6.2)
        ax.set_xlabel("Lead-time band (h)")
        n = None
        if vent_rr is not None:
            n = int((vent_rr[vent_rr["conjunto"] == conj]["horas_RR_faltante_en_lookback"] > 0).sum())
        ax.set_title(CONJUNTOS[conj] + (f"\n{n}/12 windows with RR gaps" if n is not None else ""), fontsize=7.5)
    axs[0].set_ylabel("ΔMAE vs. P2 (°C)")
    axs[0].legend(loc="upper left")
    for i, ax in enumerate(axs):
        letra(ax, "abc"[i])
    W.guardar(fig, "Fig09_precipitation_sensitivity", pre,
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
            ax.plot(agr(obs.loc[sl]).index, agr(obs.loc[sl]).values, color=TINTA, lw=0.9, label="Observed")
            for m, lw in mods:
                p = s[s["modelo"] == m].set_index("fecha_valida")["yhat"].loc[sl]
                if p.empty:
                    continue
                nombre, col, mk, ls = ESTILO[m]
                ax.plot(agr(p).index, agr(p).values, color=col, ls=ls, lw=lw, label=nombre if m != "TFT" else "TFT (P50)")
            fecha = f"{t0.day:02d}-{MESES_ES[t0.month - 1]}-{t0.year}"
            ax.set_title(f"t0 = {fecha} · " + ("first 168 h, hourly" if horas == 168 else "720 h, daily means"),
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
              "Evaluación probabilística del TFT en la prueba corregida: (a) cobertura empírica del intervalo "
              "P10–P90 (nominal 0.80); (b) ancho medio del intervalo; (c) fracción de observaciones por debajo de P10 "
              "y por encima de P90 (nominal 0.10 cada una).")

def fig12_curvas(W: Escritor, hist: pd.DataFrame, metas: pd.DataFrame):
    fig, axs = plt.subplots(1, 2, figsize=(ANCHO2, 60 * MM))
    grupos = (("LSTM", ["LSTM"], "MSE loss (standardized anomaly)"),
              ("TFT", [m for m in ("TFT", "TFT_sens_lr") if m in set(hist["modelo"])], "Mean quantile loss"))
    for ax, (tit, mods, ylab) in zip(axs, grupos):
        for m in mods:
            s = hist[hist["modelo"] == m]
            nombre, col, mk, ls = ESTILO[m]
            ax.plot(s["epoca"], s["perdida_ent"], color=col, ls=ls, lw=0.9, alpha=0.45, label=f"{nombre} · training")
            ax.plot(s["epoca"], s["perdida_val"], color=col, ls=ls, lw=1.4, marker=mk, markersize=3,
                    label=f"{nombre} · validation 2024")
            e = int(metas.set_index("modelo").loc[m, "mejor_epoca"])
            v = float(s.set_index("epoca").loc[e, "perdida_val"])
            ax.scatter([e], [v], s=60, marker="*", color=col, edgecolor="white", lw=0.8, zorder=5)
            ax.annotate(f"epoch {e}", (e, v), xytext=(0, -13), textcoords="offset points", fontsize=6.3,
                        color=TINTA2, ha="center")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylab)
        ax.set_title(tit + " (★ = epoch selected on validation)", fontsize=7.5)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=6, ncol=2)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    letra(axs[0], "a")
    letra(axs[1], "b")
    W.guardar(fig, "Fig12_learning_curves", hist,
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
    ax.set_xlabel("Window MAE (°C)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4)
    ax.set_title("MAE per 720-h window, corrected test (paired units of inference)")
    W.guardar(fig, "Fig14_MAE_by_window", s,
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

### 4.4 `c17_fase3_v01.py` — LSTM and Temporal Fusion Transformer

```python
%%writefile c17_src/c17_fase3_v01.py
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

### 4.5 `c17_graficos_f4_v01.py` — statistical figures

```python
%%writefile c17_src/c17_graficos_f4_v01.py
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

```

### 4.6 `c17_fase4_v01.py` — statistical inference and tables

```python
%%writefile c17_src/c17_fase4_v01.py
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
# ============================== 4.7 · MODULE CHECK ==============================
import py_compile
MODULES = ["c17_fase1_v01.py", "c17_fase2_v01.py", "c17_graficos_v01.py", "c17_fase3_v01.py",
           "c17_graficos_f4_v01.py", "c17_fase4_v01.py"]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
MODULE_SHA256 = {}
for name in MODULES:
    path = SRC / name
    py_compile.compile(str(path), doraise=True)
    MODULE_SHA256[name] = sha256_file(path)
    print(f"{name:<26}{path.stat().st_size / 1024:7.1f} KB   sha256 {MODULE_SHA256[name][:16]}…")

def load(*names):
    """Import (or reload) modules so that every run uses the files written above."""
    mods = []
    for n in names:
        m = sys.modules.get(n)
        mods.append(importlib.reload(m) if m is not None else importlib.import_module(n))
    return mods if len(mods) > 1 else mods[0]

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 90)
from IPython.display import display, Image, Markdown
```

## 5. Phase 1 — data, quality control, manifests and anti-leakage test

Audits the hourly grid, flags (without modifying) suspicious values, verifies the time zone, builds the
forecast-origin manifests of the three evaluation calendars, fits all artefacts on 2018–2023 only and runs
the anti-leakage test for the reference forecasts with three negative controls. Phase 1 runs at the start
of every session so that later phases always use artefacts computed in the same runtime.

```python
# ============================== 5 · RUN PHASE 1 ==============================
f1 = load("c17_fase1_v01")
rc = f1.main(["--csv", str(CSV), "--salida", str(OUT), "--calendario", "ambos"])
D1 = OUT / f1.VERSION
if rc != 0:
    raise SystemExit("❌ Phase 1: at least one test failed (see the test table).")
print("✅ Phase 1 complete:", D1)
```

```python
# ============================== 5 · PHASE 1 RESULTS ==============================
display(pd.read_csv(D1 / "tests_resultado.csv")[["codigo", "estado", "test", "detalle"]])
cov = json.loads((D1 / "manifiesto_cobertura.json").read_text(encoding="utf-8"))
print("Window coverage (corresponds to Table 1)")
display(pd.DataFrame(cov).T[["horas_totales", "horas_unicas", "horas_solapadas", "fecha_valida_min",
                             "fecha_valida_max", "n_objetivo_valido", "n_objetivo_faltante"]])
qc = json.loads((D1 / "qc_resumen.json").read_text(encoding="utf-8"))
print("Quality-control flags:", {k: v for k, v in qc["qc"]["conteo_banderas"].items() if v})
print("Time zone check:", {k: v for k, v in qc["zona_horaria"].items() if k != "perfil_diurno_TT"})
```

## 6. Phase 2 — tree ensembles, ablation, precipitation policies and diagnostic C1

Builds the causal predictors for 2,132 daily training origins (1,518,262 rows with an observed target),
trains the direct multi-horizon tree ensembles with the hyperparameters of the original submission, the
eight 2×2×2 ablation configurations, the precipitation policies P0/P1/P2 and the C1 diagnostic, and runs
the anti-leakage test on every operational tree model. Trained models are cached in
`outputs/fase2_v01/cache_modelos/` and reloaded only if their predictions match a stored checksum.

```python
# ============================== 6 · RUN PHASE 2 ==============================
f1, f2 = load("c17_fase1_v01", "c17_fase2_v01")
args = ["--csv", str(CSV), "--salida", str(OUT)]
if not INCLUDE_C1:
    args.append("--sin_c1")
if not USE_CACHE:
    args.append("--sin_cache")
rc = f2.main(args)
D2 = OUT / f2.VERSION
if rc != 0:
    raise SystemExit("❌ Phase 2: at least one test failed (see the test table).")
print("✅ Phase 2 complete:", D2)
```

```python
# ============================== 6 · PHASE 2 RESULTS ==============================
display(pd.read_csv(D2 / "tests_resultado.csv")[["codigo", "estado", "test", "detalle"]])
comp = pd.read_csv(D2 / "tabla_comparativa_modelos.csv")
print("Global MAE (°C) by evaluation set")
display(comp[comp.tramo == "global"].pivot(index="modelo", columns="conjunto", values="MAE")
        [["validacion_corregido", "prueba_corregido", "prueba_original"]].round(4).sort_values("prueba_corregido"))
print("Hyperparameters"); display(pd.read_csv(D2 / "hiperparametros.csv"))
```

## 7. Phase 3 — LSTM and Temporal Fusion Transformer

Trains the LSTM and the TFT (and the TFT sensitivity run) on the same training origins, selects the epoch
on the 2024 validation windows, predicts all windows, computes the probabilistic metrics of the TFT and runs
the anti-leakage test on the networks. It also writes figures 1–14 of the pipeline. Checkpoints are saved
after every epoch in `outputs/fase3_v01/cache_redes/`; an interrupted run resumes from the last epoch.

*Determinism:* the article's networks were trained on a CUDA GPU. Bitwise reproducibility is verified on CPU
(test F3-T04); GPU kernels can introduce differences in the last digits between hardware or driver versions.

```python
# ============================== 7 · RUN PHASE 3 ==============================
f1, gr, f3 = load("c17_fase1_v01", "c17_graficos_v01", "c17_fase3_v01")
args = ["--csv", str(CSV), "--salida", str(OUT)]
if not INCLUDE_TFT_SENSITIVITY:
    args.append("--sin_sens")
if not USE_CACHE:
    args.append("--sin_cache")
rc = f3.main(args)
D3 = OUT / f3.VERSION
if rc != 0:
    raise SystemExit("❌ Phase 3: at least one test failed (see the test table).")
print("✅ Phase 3 complete:", D3)
```

```python
# ============================== 7 · PHASE 3 RESULTS ==============================
display(pd.read_csv(D3 / "tests_resultado.csv")[["codigo", "estado", "test", "detalle"]])
print("Trained networks"); display(pd.read_csv(D3 / "redes_entrenadas.csv"))
met = pd.read_csv(D3 / "metricas_puntuales_todas.csv")
print("Corrected 2025 test · MAE (°C) by lead-time band")
display(met[met.conjunto == "prueba_corregido"].pivot(index="modelo", columns="tramo", values="MAE").round(4))
```

## 8. Phase 4 — statistical inference and tables

Paired loss differential $d = |e_A| - |e_B|$ with the forecast origin as the unit of replication: DM-HLN and
exact Wilcoxon on the 12 window means, minimum detectable effect, window (cluster) bootstrap and within-window
moving block bootstrap (blocks of 24, 72 and 168 h that never cross a window boundary), hourly DM with HAC
variance for bandwidths 0–719 h, and Holm's procedure within the secondary families. Writes CSV, LaTeX
(booktabs) and XLSX tables to `outputs/fase4_v01/tablas/` and figures 15–21.

```python
# ============================== 8 · RUN PHASE 4 ==============================
f1, gr, g4, f4 = load("c17_fase1_v01", "c17_graficos_v01", "c17_graficos_f4_v01", "c17_fase4_v01")
args = ["--salida", str(OUT), "--csv", str(CSV)]
if B_BOOTSTRAP != 5000:
    args += ["--B", str(B_BOOTSTRAP)]
rc = f4.main(args)
D4 = OUT / (f4.VERSION + (f"_B{B_BOOTSTRAP}" if B_BOOTSTRAP != 5000 else ""))
TAB = D4 / "tablas"
if rc != 0:
    raise SystemExit("❌ Phase 4: at least one test failed (see the test table).")
print("✅ Phase 4 complete:", D4)
display(pd.read_csv(D4 / "tests_resultado.csv")[["codigo", "estado", "test", "detalle"]])
```

## 9. Manuscript tables

The tables of the article are rebuilt from the phase outputs and saved as CSV in `manuscript_tables/`.
LaTeX versions of the statistical tables are in `outputs/fase4_v01/tablas/`.

```python
# ============================== 9 · MANUSCRIPT TABLES ==============================
MT = ROOT / "manuscript_tables"
MT.mkdir(exist_ok=True)
MAIN = "LightGBM|W1|D1|anom|P2|C0"
NAMES = {MAIN: "LightGBM", "XGBoost|W1|D1|anom|P2|C0": "XGBoost", "CatBoost|W1|D1|anom|P2|C0": "CatBoost",
         "TFT_sens_lr": "TFT (lr 1e-3, sensitivity)", "RandomForest|W1|D1|anom|P2|C0": "Random Forest",
         "LSTM": "LSTM", "REF|Climatologia": "Month-hour climatology", "TFT": "TFT",
         "REF|Persistencia_diaria": "Daily persistence", "LightGBM|W1|D1|anom|P2|C1": "LightGBM, C1 (diagnostic)"}
EN_NAME = {"Climatología": "Month-hour climatology", "Persistencia diaria": "Daily persistence",
           "TFT (lr 1e-3)": "TFT (lr 1e-3, sensitivity)", "LightGBM C1 (oráculo)": "LightGBM, C1 (diagnostic)"}
BANDS = ["001-024", "025-072", "073-168", "169-336", "337-720"]
BAND_EN = {"global": "Global", "001-024": "1-24 h", "025-072": "25-72 h", "073-168": "73-168 h",
           "169-336": "169-336 h", "337-720": "337-720 h"}
ci = lambda lo, hi, d=3: f"[{lo:+.{d}f}, {hi:+.{d}f}]"

def save(df, name, title):
    df.to_csv(MT / f"{name}.csv", index=False)
    display(Markdown(f"**{title}** — `manuscript_tables/{name}.csv`"))
    display(df)

# Table 1 · temporal partition
res2 = json.loads((D2 / "resumen_matriz_entrenamiento.json").read_text(encoding="utf-8"))
t1 = [{"Set": "Training", "Origins": f"{res2['n_origenes']:,} daily (00:00)",
       "First origin": res2["primer_origen"][:10], "Last valid time": res2["max_fecha_valida"],
       "Distinct hours": None, "Overlap (h)": None, "Valid (origin, lead) pairs or hours": res2["filas_objetivo_valido"]}]
for key, label in (("validacion_corregido", "Validation"), ("prueba_corregido", "Test"),
                   ("prueba_original", "Test, original calendar")):
    c = cov[key]
    t1.append({"Set": label, "Origins": "12", "First origin": c["fecha_valida_min"][:10],
               "Last valid time": c["fecha_valida_max"], "Distinct hours": c["horas_unicas"],
               "Overlap (h)": c["horas_solapadas"], "Valid (origin, lead) pairs or hours": c["n_objetivo_valido"]})
t1 = pd.DataFrame(t1).astype({"Distinct hours": "Int64", "Overlap (h)": "Int64"})
save(t1, "Table_01_partition", "Table 1. Temporal partition and forecast-origin manifest")

# Table 8 · point accuracy, test 2025
T1 = pd.read_csv(TAB / "T1_metricas_puntuales_IC.csv")
g = T1[T1.tramo == "global"].set_index(["conjunto", "modelo"])
rows = []
for m, lab in NAMES.items():
    r, v = g.loc[("prueba_corregido", m)], g.loc[("validacion_corregido", m)]
    rows.append({"Model": lab, "MAE (°C)": round(r.MAE, 3), "95% CI MAE": ci(r.MAE_IC_inf, r.MAE_IC_sup).replace("+", ""),
                 "RMSE (°C)": round(r.RMSE, 3), "MASE": round(r.MASE, 3), "MBE (°C)": f"{r.MBE:+.3f}",
                 "MAE 2024": round(v.MAE, 3)})
save(pd.DataFrame(rows), "Table_08_point_accuracy", "Table 8. Point accuracy, 2025 test (corrected calendar), scenario C0")

# Table 9 · MAE by lead-time band
b = T1[T1.conjunto == "prueba_corregido"].set_index(["modelo", "tramo"])
rows = [{"Model": lab, **{f"{BAND_EN[t]} (n={int(b.loc[(m, t), 'n'])})": round(b.loc[(m, t), "MAE"], 3) for t in BANDS}}
        for m, lab in NAMES.items()]
save(pd.DataFrame(rows), "Table_09_MAE_by_band", "Table 9. MAE (°C) by lead-time band, 2025 test")

# Table 10 · LightGBM vs TFT
T3 = pd.read_csv(TAB / "T3_comparacion_principal.csv")
T3 = T3[T3.conjunto == "prueba_corregido"]
fmt_ci = lambda r, k: ci(r[f"IC_{k}_inf"], r[f"IC_{k}_sup"]) if pd.notna(r[f"IC_{k}_inf"]) else "—"
rows = []
for _, r in pd.concat([T3[T3.B == "TFT"], T3[(T3.B == "TFT_sens_lr") & (T3.tramo == "global")]]).iterrows():
    rows.append({"Comparison": f"LightGBM − {NAMES[r.B]}", "Band": BAND_EN[r.tramo], "ΔMAE": f"{r.dMAE:+.3f}",
                 "t11": f"{r.DM_HLN:+.2f}", "p DM-HLN": f"{r.p_DM_HLN:.3f}", "p Wilcoxon": f"{r.p_Wilcoxon:.3f}",
                 "Wins": f"{int(r.n_ventanas_A_mejor)}/12", "Window bootstrap": fmt_ci(r, "cluster"),
                 "MBB 24 h": fmt_ci(r, "MBB24"), "MBB 72 h": fmt_ci(r, "MBB72"), "MBB 168 h": fmt_ci(r, "MBB168"),
                 "MDE80": f"{r.MDE_80:.3f}"})
save(pd.DataFrame(rows), "Table_10_LightGBM_vs_TFT", "Table 10. LightGBM minus TFT, 2025 test (12 windows)")

# Table 11 · TFT probabilistic metrics
T2 = pd.read_csv(TAB / "T2_probabilisticas_TFT_IC.csv")
rows = []
for conj, lab in (("prueba_corregido", "Test 2025"), ("validacion_corregido", "Validation 2024")):
    for _, r in T2[(T2.conjunto == conj) & (T2.tramo == "global")].iterrows():
        rows.append({"Set": lab, "Model": NAMES[r.modelo],
                     "PICP (%)": f"{100 * r.PICP:.1f} [{100 * r.PICP_IC_inf:.1f}, {100 * r.PICP_IC_sup:.1f}]",
                     "MPIW (°C)": f"{r.MPIW:.2f} [{r.MPIW_IC_inf:.2f}, {r.MPIW_IC_sup:.2f}]",
                     "< P10 (%)": round(100 * r.frac_bajo_P10, 1), "> P90 (%)": round(100 * r.frac_sobre_P90, 1),
                     "Mean QL (°C)": f"{r.QL_media:.3f} [{r.QL_media_IC_inf:.3f}, {r.QL_media_IC_sup:.3f}]"})
save(pd.DataFrame(rows), "Table_11_TFT_probabilistic", "Table 11. Probabilistic evaluation of the TFT (P10-P90, nominal 80 %)")

# Table 12 · 2x2x2 ablation
M2 = pd.read_csv(D2 / "metricas_todas.csv")
M2 = M2[M2.tramo == "global"].set_index(["modelo", "conjunto"])["MAE"]
rows = []
for w in (0, 1):
    for d in (0, 1):
        for tgt in ("abs", "anom"):
            key = f"LightGBM|W{w}|D{d}|{tgt}|P2|C0"
            rows.append({"Wind (A)": ("absent", "present")[w], "Tdep (B)": ("absent", "present")[d],
                         "Target (C)": {"abs": "absolute", "anom": "anomaly"}[tgt],
                         **{lab: round(M2[(key, conj)], 4) for conj, lab in (("validacion_corregido", "Validation 2024"),
                            ("prueba_corregido", "Test 2025"), ("prueba_original", "Test, original calendar"))}})
save(pd.DataFrame(rows), "Table_12a_ablation_MAE", "Table 12 (upper). MAE (°C) of the eight ablation configurations")
T5 = pd.read_csv(TAB / "T5_ablacion_efectos_IC.csv")
T5 = T5[(T5.conjunto == "prueba_corregido") & (T5.tramo == "global")]
EFF = {"A_viento": "A (wind)", "B_Tdep": "B (Tdep)", "C_anomalia": "C (anomaly)", "AB": "A×B", "AC": "A×C",
       "BC": "B×C", "ABC": "A×B×C"}
save(pd.DataFrame([{"Effect": EFF[r.efecto], "Estimate [95% CI] (°C)": f"{r.estimacion:+.4f} {ci(r.IC_inf, r.IC_sup, 4)}",
                    "p": round(r.p_HLN, 3), "p Holm": round(r.p_Holm, 3), "MDE80 (°C)": round(r.MDE_80, 4)}
                   for _, r in T5.iterrows()]), "Table_12b_ablation_effects", "Table 12 (lower). Yates effects on the global test MAE")

# Table 13 · reconciliation (original calendar)
T8 = pd.read_csv(TAB / "T8_reconciliacion.csv")
T8 = T8[T8.tramo == "global"].set_index("modelo")
abl = [M2[(f"LightGBM|W{w}|D{d}|{t}|P2|C0", "prueba_original")] for w in (0, 1) for d in (0, 1) for t in ("abs", "anom")]
rows = [{"Configuration": "Reported: ablation configuration C (+dew point)", "MAE (°C)": "1.1680"},
        {"Configuration": "Reported: final LightGBM (anomaly)", "MAE (°C)": "1.2935"},
        {"Configuration": "Reported: ablation configuration D (+anomaly)", "MAE (°C)": "1.4255"},
        {"Configuration": "This study, C0: eight ablation configurations", "MAE (°C)": f"{min(abl):.3f}-{max(abl):.3f}"},
        {"Configuration": "This study, C0: LightGBM (main configuration)", "MAE (°C)": f"{T8.loc[MAIN, 'MAE']:.3f}"},
        {"Configuration": "This study, C0: month-hour climatology", "MAE (°C)": f"{T8.loc['REF|Climatologia', 'MAE']:.3f}"},
        {"Configuration": "This study, C1: LightGBM with observed future predictors",
         "MAE (°C)": f"{T8.loc['LightGBM|W1|D1|anom|P2|C1', 'MAE']:.3f}"}]
save(pd.DataFrame(rows), "Table_13_reconciliation", "Table 13. Reconciliation with the values of the original submission")

# Supplementary numbers quoted in the text (secondary comparisons, precipitation, HAC sensitivity)
T4 = pd.read_csv(TAB / "T4_comparaciones_secundarias.csv")
T4 = T4[(T4.conjunto == "prueba_corregido") & (T4.tramo == "global")]
save(pd.DataFrame([{"Comparison": f"{EN_NAME.get(r.A_nombre, r.A_nombre)} − {EN_NAME.get(r.B_nombre, r.B_nombre)}",
                    "ΔMAE": f"{r.dMAE:+.3f}", "Window bootstrap": ci(r.IC_cluster_inf, r.IC_cluster_sup),
                    "p DM-HLN": round(r.p_DM_HLN, 3), "p Holm": round(r.p_Holm, 3), "p Wilcoxon": round(r.p_Wilcoxon, 3),
                    "Wins A": f"{int(r.n_ventanas_A_mejor)}/12"} for _, r in T4.iterrows()]),
     "Supp_secondary_comparisons", "Secondary comparisons (Section 4.4, Figure 10)")
T6 = pd.read_csv(TAB / "T6_precipitacion_IC.csv")
T6 = T6[(T6.conjunto == "prueba_corregido") & (T6.tramo == "global")]
save(pd.DataFrame([{"Policy": r.politica, "MAE (°C)": round(r.MAE_A, 4), "MAE P2 (°C)": round(r.MAE_B, 4),
                    "ΔMAE vs P2": f"{r.dMAE:+.4f}", "Window bootstrap": ci(r.IC_cluster_inf, r.IC_cluster_sup, 4),
                    "p DM-HLN": round(r.p_DM_HLN, 3), "p Holm": round(r.p_Holm, 3)} for _, r in T6.iterrows()]),
     "Supp_precipitation_policies", "Precipitation policies (Section 4.7, Figure 13b)")
T7 = pd.read_csv(TAB / "T7_DM_HAC_ancho_de_banda.csv")
L_NW = json.loads((D4 / "config_entorno.json").read_text(encoding="utf-8"))["L_newey_west"]
T7 = T7[T7.L.isin([0, L_NW, 24, 72, 168, 719])].pivot(index="L", columns="B", values=["z_DM_HAC", "p"])
T7.columns = [f"{a} · LightGBM − {NAMES[b]}" for a, b in T7.columns]
save(T7.reset_index().round(4), "Supp_hourly_DM_HAC", f"Hourly DM statistic vs HAC bandwidth (Figure 9; Newey-West L = {L_NW})")
```

## 10. Manuscript figures

Figures are copied to `manuscript_figures/` with the numbering of the article (vector PDF and 300-dpi PNG);
the data plotted in each figure are in the matching `*_datos.csv` file in the phase output folder.

```python
# ============================== 10 · MANUSCRIPT FIGURES ==============================
MF = ROOT / "manuscript_figures"
MF.mkdir(exist_ok=True)
F3, F4 = D3 / "figuras", D4 / "figuras"
FIGURES = [  # (number in the article, folder, pipeline name)
    ("01", F3, "Fig01_series_partition"), ("02", F3, "Fig03_window_design"), ("03", F3, "Fig04_antileakage_test"),
    ("04", F3, "Fig05_MAE_by_lead_time"), ("05", F3, "Fig06_skill_vs_climatology"), ("06", F3, "Fig14_MAE_by_window"),
    ("07", F4, "Fig15_LightGBM_vs_TFT"), ("08", F4, "Fig17_window_differences"), ("09", F4, "Fig20_DM_bandwidth"),
    ("10", F4, "Fig16_secondary_comparisons"), ("11", F4, "Fig19_TFT_probabilistic_CI"), ("12", F3, "Fig12_learning_curves"),
    ("13", F4, "Fig21_ablation_precipitation_CI"), ("14", F3, "Fig08_reconciliation"), ("15", F3, "Fig10_forecast_examples"),
    ("16", F3, "Fig13_interpretability"), ("A17", F3, "Fig02_climatology"), ("A18", F3, "Fig07_factorial_ablation"),
    ("A19", F4, "Fig18_MAE_bands_CI"),
    ("S1", F3, "Fig09_precipitation_sensitivity"), ("S2", F3, "Fig11_TFT_calibration"),
]
for num, folder, stem in FIGURES:
    for ext in ("pdf", "png"):
        shutil.copy2(folder / f"{stem}.{ext}", MF / f"Figure_{num}_{stem.split('_', 1)[1]}.{ext}")
    display(Markdown(f"**Figure {num}** · `{stem}` — {gr.CAPTIONS_EN.get(stem, '')}"))
    display(Image(filename=str(folder / f"{stem}.png"), width=950))
print(f"{len(FIGURES)} figures copied to {MF} (S1-S2: additional figures not shown in the article).")
```

## 11. Reproducibility report

Collects the 44 automated tests of the four phases, compares the key results with the values reported in
the article and records the environment and the SHA-256 of the input, the modules and every output file.
Tree models are deterministic with the pinned versions; Random Forest predictions depend on the
scikit-learn version, and GPU-trained networks may differ in the last digits on different hardware.

```python
# ============================== 11 · REPRODUCIBILITY REPORT ==============================
tests = pd.concat([pd.read_csv(d / "tests_resultado.csv").assign(phase=d.name) for d in (D1, D2, D3, D4)],
                  ignore_index=True)[["phase", "codigo", "estado", "test", "detalle"]]
n_pass = int((tests.estado == "PASA").sum())
print(f"Automated tests: {n_pass}/{len(tests)} passed")
display(tests)

# Values reported in the article (corrected 2025 test unless stated otherwise)
gl = T1[(T1.conjunto == "prueba_corregido") & (T1.tramo == "global")].set_index("modelo")
pr = T3[(T3.tramo == "global") & (T3.B == "TFT")].iloc[0]
pb = T2[(T2.conjunto == "prueba_corregido") & (T2.tramo == "global")].set_index("modelo")
REPORTED = [(f"MAE {NAMES[m]} (°C)", v, gl.loc[m, "MAE"], 3) for m, v in (
    (MAIN, 1.621), ("XGBoost|W1|D1|anom|P2|C0", 1.626), ("CatBoost|W1|D1|anom|P2|C0", 1.630),
    ("TFT_sens_lr", 1.642), ("RandomForest|W1|D1|anom|P2|C0", 1.647), ("LSTM", 1.650),
    ("REF|Climatologia", 1.651), ("TFT", 1.687), ("REF|Persistencia_diaria", 2.288),
    ("LightGBM|W1|D1|anom|P2|C1", 1.030))]
REPORTED += [("ΔMAE LightGBM − TFT (°C)", -0.066, pr.dMAE, 3), ("t11 DM-HLN", -1.80, pr.DM_HLN, 2),
             ("p DM-HLN", 0.099, pr.p_DM_HLN, 3), ("p Wilcoxon", 0.042, pr.p_Wilcoxon, 3),
             ("PICP TFT (%)", 46.1, 100 * pb.loc["TFT", "PICP"], 1),
             ("PICP TFT lr 1e-3 (%)", 77.7, 100 * pb.loc["TFT_sens_lr", "PICP"], 1)]
cmp = pd.DataFrame([{"Quantity": q, "Article": f"{a:.{d}f}", "This run": f"{r:.{d}f}",
                     "Match": f"{r:.{d}f}" == f"{a:.{d}f}"} for q, a, r, d in REPORTED])
print(f"Agreement with the article: {int(cmp.Match.sum())}/{len(cmp)} quantities identical at the reported precision")
display(cmp)

OUTPUT_SHA256 = {d.name: json.loads((d / "manifiesto_sha256.json").read_text(encoding="utf-8"))
                 for d in (D1, D2, D3, D4) if (d / "manifiesto_sha256.json").is_file()}
REPORT = {"environment": ENV, "input_csv": {"file": CSV.name, "sha256": CSV_SHA256,
          "matches_article": CSV_SHA256 == EXPECTED_CSV_SHA256},
          "module_sha256": MODULE_SHA256, "tests_passed": n_pass, "tests_total": int(len(tests)),
          "comparison_with_article": cmp.to_dict(orient="records"), "output_manifests": OUTPUT_SHA256}
(ROOT / "reproducibility_report.json").write_text(json.dumps(REPORT, indent=2, ensure_ascii=False, default=str),
                                                  encoding="utf-8")
md_lines = ["# C17-2026 · Reproducibility report", "",
            f"- Date (UTC): {ENV['date_utc']}",
            f"- Input: `{CSV.name}`, SHA-256 `{CSV_SHA256}` ({'identical to' if CSV_SHA256 == EXPECTED_CSV_SHA256 else 'DIFFERENT from'} the article's file)",
            f"- Automated tests: **{n_pass}/{len(tests)} passed**",
            f"- Agreement with the article: **{int(cmp.Match.sum())}/{len(cmp)}** quantities identical at the reported precision", "",
            "## Environment", "", "| Component | Version |", "|---|---|"]
md_lines += [f"| {k} | {v} |" for k, v in ENV.items()]
md_lines += ["", "## Source modules (SHA-256)", "", "| Module | SHA-256 |", "|---|---|"]
md_lines += [f"| `{k}` | `{v}` |" for k, v in MODULE_SHA256.items()]
md_lines += ["", "## Comparison with the article", "", "| Quantity | Article | This run | Match |", "|---|---|---|---|"]
md_lines += [f"| {r['Quantity']} | {r['Article']} | {r['This run']} | {'yes' if r['Match'] else 'no'} |" for r in cmp.to_dict("records")]
md_lines += ["", "## Automated tests", "", "| Phase | Code | Status | Test |", "|---|---|---|---|"]
md_lines += [f"| {r.phase} | {r.codigo} | {r.estado} | {r.test} |" for r in tests.itertuples()]
(ROOT / "REPRODUCIBILITY_REPORT.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
print("Report written:", ROOT / "REPRODUCIBILITY_REPORT.md")
if n_pass != len(tests):
    raise SystemExit("❌ Some tests failed: the results are not reproducible as reported.")
```

## 12. Archive with code and results

`C17_RutaC_code_and_results.zip` contains the source modules, all phase outputs (predictions, metrics,
tables, figures with their data, test results and SHA-256 manifests), the manuscript tables and figures and
the reproducibility report. Temporary files of the tests are excluded; trained models are included when
`INCLUDE_TRAINED_MODELS_IN_ARCHIVE = True`.

```python
# ============================== 12 · FINAL ARCHIVE ==============================
import zipfile
ARCHIVE = ROOT / "C17_RutaC_code_and_results.zip"
skip = {"tmp_tests"} | (set() if INCLUDE_TRAINED_MODELS_IN_ARCHIVE else {"cache_modelos", "cache_redes"})
with zipfile.ZipFile(ARCHIVE, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for name in MODULES:
        z.write(SRC / name, f"src/{name}")
    for d in (D1, D2, D3, D4):
        for p in sorted(d.rglob("*")):
            if p.is_file() and not (set(p.relative_to(d).parts) & skip):
                z.write(p, f"outputs/{d.name}/{p.relative_to(d)}")
    for folder in (MT, MF):
        for p in sorted(folder.glob("*")):
            z.write(p, f"{folder.name}/{p.name}")
    for name in ("REPRODUCIBILITY_REPORT.md", "reproducibility_report.json"):
        z.write(ROOT / name, name)
print(f"{ARCHIVE} · {ARCHIVE.stat().st_size / 1e6:.1f} MB · {len(zipfile.ZipFile(ARCHIVE).namelist())} files")
if IN_COLAB and DOWNLOAD_ARCHIVE:
    from google.colab import files
    files.download(str(ARCHIVE))
```
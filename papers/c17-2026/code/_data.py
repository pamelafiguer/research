# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Shared domain objects of the pipeline, read from the stage that owns them.

Ownership (one writer per object, every other stage reads and verifies):

| Object                          | Owner                    | Verified by            |
|---------------------------------|--------------------------|------------------------|
| processed hourly series         | 01_data_qc               | SHA-256 of its content |
| forecast-origin manifests       | 02_forecast_windows      | SHA-256 of each table  |
| training artifacts (climatology,| 03_training_artifacts    | `sha256_artefactos`    |
|   MASE scale)                   |                          |                        |
| tree models                     | 05, 06, 07 (outputs/models/trees) | control predictions |
| networks                        | 08, 09 (outputs/models/networks)  | cache key           |

Reading the processed series from the Parquet written by stage 01, instead of
re-deriving it from the CSV in every stage, is deliberate: the dew-point
computation can differ by ~1e-15 between CPUs, so a stage resumed on another
Colab VM would otherwise rebuild slightly different artifacts. Every stage now
builds on the same bytes, and the hashes below prove it.

The methodology itself is in src/ (verbatim, Spanish identifiers):
`c17_integrity as f1`, `c17_boosted_trees as f2`, `c17_deep_models as f3`.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd

import _common as C
from _progress import prog
from _stage import StageError
import c17_integrity as f1

SETS = ("validacion_corregido", "prueba_corregido", "prueba_original")
SET_SPEC = {"validacion_corregido": ("validacion", "corregido"),
            "prueba_corregido": ("prueba", "corregido"),
            "prueba_original": ("prueba", "original")}
PRINCIPAL = "LightGBM|W1|D1|anom|P2|C0"
CLIM, PERS = "REF|Climatologia", "REF|Persistencia_diaria"

# English display names for the RAG files and new figures (the verbatim legacy
# tables of src/c17_statistics.py keep their own Spanish labels).
NAMES = {CLIM: "Climatology", PERS: "Daily persistence", PRINCIPAL: "LightGBM",
         "XGBoost|W1|D1|anom|P2|C0": "XGBoost", "CatBoost|W1|D1|anom|P2|C0": "CatBoost",
         "RandomForest|W1|D1|anom|P2|C0": "Random Forest", "LSTM": "LSTM", "TFT": "TFT",
         "TFT_sens_lr": "TFT (lr 1e-3)", "LightGBM|W1|D1|anom|P2|C1": "LightGBM C1 (exogenous oracle, NOT operational)"}


def display_name(m: str) -> str:
    """English display name; residual-recalibrated models of stage 12 end in '#cal'."""
    if m.endswith("#cal"):
        return f"{NAMES.get(m[:-4], m[:-4])} + residual quantiles"
    return NAMES.get(m, m)


def cfg() -> f1.Config:
    return f1.Config()


def require_parquet() -> None:
    try:
        import pyarrow  # noqa: F401
    except ImportError as exc:
        raise StageError("pyarrow is required to read and write the pipeline tables: pip install pyarrow") from exc


# --- raw data and processed series ------------------------------------------------

def load_raw() -> pd.DataFrame:
    """The raw CSV through the validated reader (needed by the anti-leakage tests)."""
    return f1.leer_csv(C.require_csv())


def csv_sha256() -> str:
    return C.sha256_file(C.require_csv())


def series_path() -> Path:
    return C.STEPS / "01_data_qc" / "serie_procesada.parquet"


def series_frame(serie: pd.DataFrame, c: f1.Config) -> pd.DataFrame:
    """The processed series as written to disk: `ts` as a column plus the split label."""
    out = serie.copy()
    out.insert(0, "split", np.where(out.index <= pd.Timestamp(c.fin_entrenamiento), "entrenamiento",
                                    np.where(out.index < pd.Timestamp(c.inicio_prueba), "validacion", "prueba")))
    return out.reset_index()


def load_series() -> pd.DataFrame:
    """The processed series of stage 01, verified against the hash it recorded."""
    require_parquet()
    path = series_path()
    if not path.is_file():
        raise StageError(f"missing {path}: run 01_data_qc first")
    df = pd.read_parquet(path)
    serie = df.drop(columns=["split"]).set_index("ts")
    serie.index = pd.DatetimeIndex(serie.index, name="ts")
    meta = C.read_json(C.STEPS / "01_data_qc" / "serie_meta.json")
    sha = f1.sha256_dataframe(serie)
    if sha != meta["sha256_contenido"]:
        raise StageError(f"processed series changed since 01_data_qc wrote it "
                         f"({sha[:16]}… vs {meta['sha256_contenido'][:16]}…): re-run 01_data_qc")
    return serie


# --- manifests ---------------------------------------------------------------------

def build_manifests(serie: pd.DataFrame, c: f1.Config) -> dict:
    """The three evaluation calendars, in the order the legacy phases used."""
    return {k: f1.construir_manifiesto(c, serie, *SET_SPEC[k]) for k in SETS}


def manifest_hashes(manifests: dict) -> dict:
    return {k: {"ventanas": f1.sha256_dataframe(v.reset_index(drop=True)),
                "horizontes": f1.sha256_dataframe(l.reset_index(drop=True))}
            for k, (v, l) in manifests.items()}


def load_manifests(serie: pd.DataFrame, c: f1.Config) -> dict:
    """Rebuild the manifests and verify them against the hashes recorded by stage 02."""
    man = build_manifests(serie, c)
    path = C.STEPS / "02_forecast_windows" / "manifiesto_hashes.json"
    if not path.is_file():
        raise StageError(f"missing {path}: run 02_forecast_windows first")
    if manifest_hashes(man) != C.read_json(path):
        raise StageError("forecast-origin manifests differ from the ones recorded by 02_forecast_windows: "
                         "re-run 02_forecast_windows")
    return man


def eval_origins(manifests: dict) -> list:
    """Unique origins over the three calendars, first occurrence wins (33 origins)."""
    out, seen = [], set()
    for conj, (vent, _) in manifests.items():
        for t0 in vent["origen_t0"]:
            t0 = pd.Timestamp(t0)
            if t0 not in seen:
                seen.add(t0)
                out.append((conj, t0))
    return out


# --- training artifacts --------------------------------------------------------------

def load_artifacts(serie: pd.DataFrame, c: f1.Config) -> f1.ArtefactosEntrenamiento:
    """Refit the training-only artifacts and verify them against stage 03."""
    art = f1.ajustar_artefactos_entrenamiento(serie, c)
    path = C.STEPS / "03_training_artifacts" / "artefactos_entrenamiento.json"
    if not path.is_file():
        raise StageError(f"missing {path}: run 03_training_artifacts first")
    recorded = C.read_json(path)["sha256_artefactos"]
    if f1.sha256_artefactos(art) != recorded:
        raise StageError("training artifacts differ from 03_training_artifacts: re-run 03_training_artifacts")
    return art


def bundle():
    """(cfg, serie, artifacts, manifests): what almost every stage needs, verified."""
    c = cfg()
    serie = load_series()
    art = load_artifacts(serie, c)
    man = load_manifests(serie, c)
    return c, serie, art, man


# --- long prediction tables -----------------------------------------------------------

def read_long(path: Path) -> pd.DataFrame:
    require_parquet()
    if not Path(path).is_file():
        raise StageError(f"missing {path}")
    d = pd.read_parquet(path)
    d["origen_t0"] = pd.to_datetime(d["origen_t0"])
    d["fecha_valida"] = pd.to_datetime(d["fecha_valida"])
    return d


# --- tree models -------------------------------------------------------------------------

def tree_cache() -> Path:
    return C.MODELS / "trees"


def tree_step(c2, smoke: bool) -> int:
    return int(C.CONFIG["smoke"]["tree_origin_step_h"]) if smoke else c2.paso_origen_entrenamiento_h


def use_cache() -> bool:
    return bool((C.CONFIG.get("models") or {}).get("use_cache", True))


def tree_specs(c2) -> dict:
    """The legacy model specifications, by role (src/c17_boosted_trees.main, step 1)."""
    import c17_boosted_trees as f2
    principal = f2.EspecModelo("LightGBM", c2.viento_principal, c2.tdep_principal,
                               c2.objetivo_principal, c2.politica_rr_principal, "C0")
    return {
        "principal": principal,
        "familias": [dataclasses.replace(principal, familia=f)
                     for f in ("LightGBM", "XGBoost", "CatBoost", "RandomForest")],
        "ablacion": [f2.EspecModelo("LightGBM", w, d, o, c2.politica_rr_principal, "C0")
                     for w in (False, True) for d in (False, True) for o in ("absoluto", "anomalia")],
        "precipitacion": [dataclasses.replace(principal, politica_rr=p) for p in ("P0", "P1", "P2")],
        "c1": dataclasses.replace(principal, escenario="C1"),
    }


def control_inputs(serie, art, c, c2, manifests):
    """X_control and its climatology: the fixed probe that proves a cached model is the trained one."""
    import c17_boosted_trees as f2
    v_val, _ = manifests["validacion_corregido"]
    ctx = f1.construir_contexto(serie, pd.Timestamp(v_val["origen_t0"].iloc[0]), c, art)
    cols = f2.columnas_superset(c2)
    X = f2.construir_caracteristicas(ctx, art, c2, cols[:-len(f2.VARS_ORACULO)])
    X = np.hstack([X, f2.oraculo_desde_serie(serie, ctx.fechas_validas)])
    return X, ctx.futuro_conocido["clim_TT"].to_numpy(dtype="float64"), ctx, cols


def load_tree(esp, serie, art, c, c2, manifests, sha_csv: str, resumen: dict):
    """Load a cached tree model WITHOUT rebuilding the training matrix.

    The cache key only needs the matrix summary that stage 05 recorded; the
    model is accepted only if its control predictions are bitwise identical to
    the ones stored when it was trained (src/c17_boosted_trees.entrenar_o_cargar).
    """
    import c17_boosted_trees as f2
    cols = f2.columnas_modelo(esp, c2)
    params = c2.params(esp.familia)
    clave = f2.clave_cache(esp, cols, params, sha_csv, resumen, c.semilla)
    folder = tree_cache() / f"{esp.id.replace('|', '_')}__{clave[:12]}"
    path, meta_path = folder / f"modelo.{f2.EXT[esp.familia]}", folder / "meta.json"
    if not (path.is_file() and meta_path.is_file()):
        raise StageError(f"no cached model for {esp.id} (expected {folder}); run the stage that trains it")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("clave_cache") != clave:
        raise StageError(f"cache key mismatch for {esp.id}: retrain it")
    modelo = f2.ModeloArbol(esp, f2.cargar_estimador(esp.familia, path), art, c2)
    Xc, clim_c, _, sup = control_inputs(serie, art, c, c2, manifests)
    idx = [sup.index(col) for col in cols]
    if f2._sha_pred(modelo.predict_X(Xc[:, idx], clim_c)) != meta["sha_pred_control"]:
        raise StageError(f"cached model {esp.id} does not reproduce its control predictions: retrain it")
    return modelo


def training_matrix(serie, art, c, c2, smoke: bool):
    """The direct multi-horizon training matrix (about 20 s and 0.6 GB in full mode).

    Stages 05, 06 and 07 each rebuild it rather than share a 0.6 GB file: it is
    a deterministic function of the stored series, and its summary must equal
    the one stage 05 recorded (that summary enters every tree cache key).
    """
    import c17_boosted_trees as f2
    return f2.construir_matriz_entrenamiento(serie, art, c, c2, tree_step(c2, smoke))


def verify_matrix_summary(M) -> None:
    path = C.STEPS / "05_trees_benchmark" / "resumen_matriz_entrenamiento.json"
    if not path.is_file():
        raise StageError(f"missing {path}: run 05_trees_benchmark first")
    if C.to_plain(M.resumen) != C.read_json(path):
        raise StageError("training matrix differs from the one recorded by 05_trees_benchmark "
                         "(different mode or data): re-run 05_trees_benchmark in this mode")


def train_trees(especs, M, serie, art, c, c2, man, sha_csv: str):
    """Train or load every specification with the legacy cache semantics; (models, info table)."""
    import c17_boosted_trees as f2
    Xc, climc, _, _ = control_inputs(serie, art, c, c2, man)
    modelos, info = {}, []
    for i, e in enumerate(especs, 1):
        prog("model", i, len(especs), "fitting configurations")
        m, inf = f2.entrenar_o_cargar(e, M, art, c, c2, tree_cache(), sha_csv, use_cache(), Xc, climc)
        modelos[e.id] = m
        info.append(inf)
    info = pd.DataFrame(info)
    info["hiperparametros"] = info.pop("params").map(str)
    return modelos, info


def predict_trees(modelos: dict, especs: list, serie, art, c, man) -> pd.DataFrame:
    """Window predictions of tree models, C1 through the oracle context (legacy step 5)."""
    import c17_boosted_trees as f2
    tablas = []
    for e in especs:
        modo = "fuga_total" if e.escenario == "C1" else "causal"
        tablas.append(f2.predecir_ventanas(modelos[e.id], serie, art, c, man, e.id, modo=modo))
    return pd.concat(tablas, ignore_index=True)


# --- networks ------------------------------------------------------------------------------

def net_cache(name: str, smoke: bool) -> Path:
    """Smoke networks (2 epochs) live apart so a smoke run never replaces a full model."""
    return C.MODELS / "networks" / ("smoke" if smoke else "full") / name


def device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_network(name: str, tipo: str, art, esc, c3, record: dict, smoke: bool):
    """Load a trained network whose cache key was recorded by stage 08/09."""
    import torch
    import c17_deep_models as f3
    p = net_cache(name, smoke) / "modelo_final.pt"
    if not p.is_file():
        raise StageError(f"no trained network {name} at {p}: run the stage that trains it")
    disp = device()
    fin = torch.load(p, map_location=disp, weights_only=False)
    if fin.get("clave") != record["clave_cache"]:
        raise StageError(f"network {name}: cache key differs from the one recorded at training time; retrain it")
    esp = f3.EspecRed(name, tipo, float(record["lr"]), int(record["epocas"]), int(record["lote"]), record["rol"])
    red = esp.construir(c3, cfg().horizonte).to(disp)
    red.load_state_dict(fin["modelo"])
    red.eval()
    return f3.ModeloRed(name, red, tipo, art, esc, c3, disp)


def load_scaler(serie, art, c):
    """Refit the training-only network scaler and verify it against stage 08."""
    import c17_deep_models as f3
    esc = f3.ajustar_escalas(serie, art, c)
    path = C.STEPS / "08_lstm" / "escalado_entrenamiento.json"
    if not path.is_file():
        raise StageError(f"missing {path}: run 08_lstm first")
    if esc.sha() != C.read_json(path)["sha256"]:
        raise StageError("network scaler differs from the one recorded by 08_lstm: re-run 08_lstm")
    return esc


def network_records() -> dict:
    """name -> training record (cache key, lr, epochs, batch, role, selected epoch) from 08 and 09."""
    out = {}
    for st in ("08_lstm", "09_tft"):
        p = C.STEPS / st / "redes_entrenadas.csv"
        if not p.is_file():
            raise StageError(f"missing {p}: run {st} first")
        for r in pd.read_csv(p).to_dict("records"):
            out[r["modelo"]] = r
    return out


def load_networks(serie, art, c, smoke: bool) -> dict:
    import c17_deep_models as f3
    c3 = f3.ConfigF3()
    esc = load_scaler(serie, art, c)
    return {name: load_network(name, "lstm" if name == "LSTM" else "tft", art, esc, c3, r, smoke)
            for name, r in network_records().items()}

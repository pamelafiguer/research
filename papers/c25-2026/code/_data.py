# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Verified shared loaders of the c25-2026 pipeline.

Stages never re-derive a shared table: stage 01 writes the clean records once,
stage 02 the cell panel with rates, stage 04 the clustering features and
stage 05 the labels. These helpers read them back with the column contract
checked, so a stage fails with a clear message instead of a KeyError deep in a
model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import _common as C

KEYS = ["REGION", "YEAR", "MONTH", "MODALIDAD"]


def _need(df: pd.DataFrame, cols: list[str], what: str) -> pd.DataFrame:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise RuntimeError(f"{what} lacks columns {missing}; re-run the stage that writes it")
    return df


# --- raw records (stage 01) --------------------------------------------------------

def read_raw_records(path) -> tuple[pd.DataFrame, dict]:
    """Read the MININTER CSV trying the configured encodings; map headers by folded name."""
    last = None
    for enc in C.CONFIG["data"]["encodings"]:
        try:
            df = pd.read_csv(path, encoding=enc, low_memory=False, dtype=str)
            break
        except UnicodeDecodeError as exc:
            last = exc
    else:  # pragma: no cover - every encoding failed
        raise RuntimeError(f"cannot decode {path}: {last}")
    folded = {C.fold(c).replace(" ", "_"): c for c in df.columns}
    mapping, found = {}, {}
    for canon, options in C.CONFIG["data"]["columns"].items():
        for opt in options:
            key = C.fold(opt).replace(" ", "_")
            if key in folded:
                mapping[folded[key]] = canon
                found[canon] = folded[key]
                break
    required = ["MODALIDAD", "YEAR", "MONTH", "DPTO_HECHO", "CANTIDAD"]
    absent = [c for c in required if c not in found]
    if absent:
        raise RuntimeError(f"columns {absent} not found by name; headers are {list(df.columns)}. "
                           "Add the spelling to config.yaml data.columns (no positional fallback).")
    return df.rename(columns=mapping), {"encoding": enc, "header_map": found}


def normalise_department(series: pd.Series) -> pd.Series:
    aliases = {C.fold(k): v for k, v in C.CONFIG["data"]["department_aliases"].items()}
    folded = series.map(C.fold)
    return folded.map(lambda x: aliases.get(x, x))


def load_records() -> pd.DataFrame:
    df = pd.read_parquet(C.STEPS / "01_data_qc" / "records_clean.parquet")
    return _need(df, ["REGION", "YEAR", "MONTH", "MODALIDAD", "CANTIDAD"], "records_clean.parquet")


# --- panel (stage 02) ---------------------------------------------------------------

def load_states() -> pd.DataFrame:
    df = pd.read_parquet(C.STEPS / "02_population_rates" / "panel_states.parquet")
    return _need(df, KEYS + ["STATE", "TOTAL_CASOS", "DATE"], "panel_states.parquet")


def rates_available() -> bool:
    p = C.STEPS / "02_population_rates" / "denominator_status.json"
    return bool(C.read_json(p).get("rates_available")) if p.is_file() else False


def load_panel() -> pd.DataFrame:
    df = pd.read_parquet(C.STEPS / "02_population_rates" / "panel_rates.parquet")
    return _need(df, KEYS + ["TOTAL_CASOS", "NUM_REGISTROS", "POP", "TASA_100K"], "panel_rates.parquet")


# --- features (stage 04) -------------------------------------------------------------

SPLITS = ("train", "validation", "test")


def basis() -> dict:
    """Primary clustering basis written by stage 04: rates if complete, else counts (flagged)."""
    return C.read_json(C.STEPS / "04_features_split" / "basis.json")


def feature_names(which: str | None = None) -> list[str]:
    """Clustering features of a basis (default: the primary basis of this run)."""
    return list(C.CONFIG["features"][which or basis()["primary"]])


def load_features() -> pd.DataFrame:
    df = pd.read_parquet(C.STEPS / "04_features_split" / "features.parquet")
    cols = feature_names()
    return _need(df, KEYS + ["SPLIT", "LOAD", "TOTAL_CASOS", "ROW"] + cols + [f"Z_{c}" for c in cols], "features.parquet")


def matrix(df: pd.DataFrame, cols: list[str] | None = None) -> np.ndarray:
    cols = cols or feature_names()
    return df[[f"Z_{c}" for c in cols]].to_numpy(dtype=float)


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit (2018-2023), validation (2024) and test (2025) rows, in that order."""
    return tuple(df[df["SPLIT"] == s].reset_index(drop=True) for s in SPLITS)


def scaler() -> dict:
    return C.read_json(C.STEPS / "04_features_split" / "scaler.json")


def standardise(df: pd.DataFrame, cols: list[str], fit_mask=None) -> np.ndarray:
    """Standardise `cols` with mean/sd estimated on the rows in `fit_mask` (default: all)."""
    X = df[cols].to_numpy(dtype=float)
    ref = X if fit_mask is None else X[np.asarray(fit_mask)]
    mu, sd = ref.mean(axis=0), ref.std(axis=0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd


# --- labels (stage 05) ----------------------------------------------------------------

def load_labels() -> pd.DataFrame:
    df = pd.read_parquet(C.STEPS / "05_cluster_competition" / "labels.parquet")
    return _need(df, ["ROW", "SPLIT", "kmeans", "HIGH"], "labels.parquet")


def selection() -> dict:
    return C.read_json(C.STEPS / "05_cluster_competition" / "selection.json")


def features_with_labels() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit, validation and test feature tables with the label columns of stage 05 attached."""
    feats = load_features()
    labels = load_labels()
    if len(feats) != len(labels) or not (feats["ROW"].to_numpy() == labels["ROW"].to_numpy()).all():
        raise RuntimeError("features.parquet and labels.parquet are out of sync; re-run 05_cluster_competition")
    df = pd.concat([feats, labels.drop(columns=["ROW", "SPLIT"])], axis=1)
    return split(df)


def all_with_labels() -> pd.DataFrame:
    return pd.concat(features_with_labels(), ignore_index=True)

# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Forecasting primitives for stages 12-14: the state-aware grid, causal features, models and baselines.

Equal information is the rule (observations 8 and 9). Every method that
forecasts month t sees the same history and nothing from month t itself:

* one-step-ahead (h = 1): the observed months up to t-1;
* multi-step from an origin o: the observed months up to o; beyond o the
  learners and the moving averages feed back their own predictions, while the
  seasonal baselines use observed values from at least 12 months earlier,
  which are known at o for h <= 12.

The grid is department x type x month built from stage 02 states: observed and
zero cells carry their count; not-recorded and residual cells are NaN, never 0
(observation 4). A pair is *active* at t if its previous 12 months are all
known and add up to at least one report; only active pairs are trained on,
forecast and scored, and every method is scored on the same rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import _common as C

FEATURES = ["lag1", "lag2", "lag3", "lag12", "roll3", "roll12", "max12", "msin", "mcos", "trend",
            "region_code", "type_code"]
# Columns of Y that each feature reads, relative to the target month t (audit, observation 9).
FEATURE_SOURCES = {"lag1": "t-1", "lag2": "t-2", "lag3": "t-3", "lag12": "t-12", "roll3": "t-3..t-1",
                   "roll12": "t-12..t-1", "max12": "t-12..t-1", "msin": "calendar of t", "mcos": "calendar of t",
                   "trend": "index of t", "region_code": "static", "type_code": "static"}
MODELS = ["ridge", "lasso", "random_forest", "xgboost", "lightgbm"]
BASELINES = ["seasonal_naive", "historical_mean_12m", "moving_average_3", "seasonal_moving_average_3"]
BASELINE_DEFINITIONS = {
    "seasonal_naive": "value of the same month one year earlier, y[t-12]",
    "historical_mean_12m": "mean of the previous 12 months, mean(y[t-12..t-1])",
    "moving_average_3": "mean of the previous 3 months, mean(y[t-3..t-1])",
    "seasonal_moving_average_3": "mean of the same month in the previous 3 years, mean(y[t-12], y[t-24], y[t-36])",
}


class Grid:
    """Wide matrix Y[pair, month] from the stage 02 states (NaN = not recorded / residual)."""

    def __init__(self, states: pd.DataFrame, absence_policy="inferred_zero"):
        if absence_policy not in ("inferred_zero", "unknown"):
            raise ValueError(f"Unknown absence policy: {absence_policy}")
        self.absence_policy = absence_policy
        p = states.copy()
        allowed = ["observed", "zero"] if absence_policy == "inferred_zero" else ["observed"]
        self.dates = pd.date_range(p["DATE"].min(), p["DATE"].max(), freq="MS")
        self.pairs = p[["REGION", "MODALIDAD"]].drop_duplicates().sort_values(["REGION", "MODALIDAD"]).reset_index(drop=True)
        p["VALUE"] = np.where(p["STATE"].isin(allowed), p["TOTAL_CASOS"], np.nan)
        wide = (p.pivot_table(index=["REGION", "MODALIDAD"], columns="DATE", values="VALUE", aggfunc="sum", dropna=False)
                .reindex(index=pd.MultiIndex.from_frame(self.pairs), columns=self.dates))
        known = (p.assign(K=p["STATE"].isin(allowed))
                 .pivot_table(index=["REGION", "MODALIDAD"], columns="DATE", values="K", aggfunc="max")
                 .reindex(index=pd.MultiIndex.from_frame(self.pairs), columns=self.dates).fillna(False).astype(bool))
        self.Y = np.where(known.to_numpy(), wide.to_numpy(float), np.nan)
        self.region_code = self.pairs["REGION"].astype("category").cat.codes.to_numpy(float)
        self.type_code = self.pairs["MODALIDAD"].astype("category").cat.codes.to_numpy(float)

    def t(self, date) -> int:
        return int(self.dates.get_loc(pd.Timestamp(date)))

    def date_of(self, t: int) -> pd.Timestamp:
        return self.dates[0] + pd.DateOffset(months=t)

    def features(self, Y: np.ndarray, t: int) -> np.ndarray:
        """Feature matrix for every pair at month index t, computed from columns < t of Y only."""
        month = self.date_of(t).month
        n = Y.shape[0]
        past12 = Y[:, t - 12:t]
        cols = [Y[:, t - 1], Y[:, t - 2], Y[:, t - 3], Y[:, t - 12], Y[:, t - 3:t].mean(axis=1), past12.mean(axis=1),
                past12.max(axis=1), np.full(n, np.sin(2 * np.pi * month / 12)), np.full(n, np.cos(2 * np.pi * month / 12)),
                np.full(n, float(t)), self.region_code, self.type_code]
        return np.column_stack(cols)

    def active(self, Y: np.ndarray, t: int) -> np.ndarray:
        past = Y[:, t - 12:t]
        return np.isfinite(past).all(axis=1) & (np.nansum(past, axis=1) > 0)

    def eligible(self, Y: np.ndarray, t: int, need_seasonal_ma: bool = True) -> np.ndarray:
        """Rows every method can forecast at t with known history (same rows for all methods)."""
        ok = self.active(Y, t)
        if need_seasonal_ma and t >= 36:
            ok &= np.isfinite(Y[:, t - 24]) & np.isfinite(Y[:, t - 36])
        elif need_seasonal_ma:
            ok &= False
        return ok

    def extend(self, months: int) -> np.ndarray:
        return np.hstack([self.Y, np.full((self.Y.shape[0], months), np.nan)])


def training_set(grid: Grid, first_t: int, last_t: int) -> tuple[np.ndarray, np.ndarray]:
    Xs, ys = [], []
    for t in range(max(first_t, 12), last_t + 1):
        ok = grid.active(grid.Y, t) & np.isfinite(grid.Y[:, t])
        X = grid.features(grid.Y, t)[ok]
        Xs.append(X)
        ys.append(grid.Y[ok, t])
    X, y = np.vstack(Xs), np.concatenate(ys)
    fin = np.isfinite(X).all(axis=1)
    return X[fin], y[fin]


def make_model(name: str):
    fc = C.CONFIG["forecast"]
    n_est = fc["smoke_estimators"] if C.MODE == "smoke" else None
    if name in ("ridge", "lasso"):
        from sklearn.linear_model import Lasso, Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0) if name == "ridge" else Lasso(alpha=0.1, max_iter=20000))
    if name == "random_forest":
        from sklearn.ensemble import RandomForestRegressor
        p = dict(fc["random_forest"])
        if n_est:
            p["n_estimators"] = n_est
        return RandomForestRegressor(random_state=C.SEED, n_jobs=-1, **p)
    if name == "xgboost":
        from xgboost import XGBRegressor
        p = dict(fc["xgboost"])
        if n_est:
            p["n_estimators"] = n_est
        return XGBRegressor(random_state=C.SEED, n_jobs=-1, verbosity=0, **p)
    if name == "lightgbm":
        from lightgbm import LGBMRegressor
        p = dict(fc["lightgbm"])
        if n_est:
            p["n_estimators"] = n_est
        return LGBMRegressor(random_state=C.SEED, n_jobs=-1, verbose=-1, subsample_freq=1, **p)
    raise ValueError(name)


def baseline(name: str, Y: np.ndarray, t: int) -> np.ndarray:
    if name == "seasonal_naive":
        return Y[:, t - 12]
    if name == "historical_mean_12m":
        return Y[:, t - 12:t].mean(axis=1)
    if name == "moving_average_3":
        return Y[:, t - 3:t].mean(axis=1)
    if name == "seasonal_moving_average_3":
        return np.column_stack([Y[:, t - 12], Y[:, t - 24], Y[:, t - 36]]).mean(axis=1)
    raise ValueError(name)


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = y - p
    pos = y > 0
    ss = np.sum((y - y.mean()) ** 2)
    return {"n": int(len(y)), "mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))),
            "r2": float(1 - np.sum(e ** 2) / ss) if ss > 0 else np.nan,
            "mape_pct": float(100 * np.mean(np.abs(e[pos]) / y[pos])) if pos.any() else np.nan,
            "wape_pct": float(100 * np.sum(np.abs(e)) / np.sum(np.abs(y))) if np.sum(np.abs(y)) > 0 else np.nan,
            "bias": float(np.mean(p - y))}

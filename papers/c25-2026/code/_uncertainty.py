"""Temporal selection and uncertainty helpers. No selection reads its calibration year."""
from __future__ import annotations

import numpy as np
import pandas as pd
import _stats as S


def select_annual_method(metrics, target_year, fallback="seasonal_naive"):
    """Reserve Y-1 for calibration; select on completed annual targets <= Y-2.

    Use the most recent eligible year. If none exists, use a declared baseline,
    never a winner from the future. This also applies to the 2026 simulation.
    """
    m = metrics[metrics["protocol"] == "MS"].copy()
    m["target_year"] = m["period"].str.extract(r"origin (\d{4})-12")[0].astype(float) + 1
    m = m[(m["target_year"] <= target_year - 2) & np.isfinite(m["mae"])]
    if m.empty:
        return {"method": fallback, "selection_target_year": None,
                "selection_rule": "predeclared fallback: no earlier selection year",
                "calibration_target_year": target_year - 1}
    last = int(m["target_year"].max())
    best = m[m["target_year"] == last].sort_values(["mae", "method"]).iloc[0]
    return {"method": str(best["method"]), "selection_target_year": last,
            "selection_rule": "lowest cell MAE in latest target year preceding calibration",
            "calibration_target_year": target_year - 1}


def select_h1_method(metrics, selection_year):
    m = metrics[(metrics["protocol"] == "H1") & (metrics["period"].astype(str) == str(selection_year))]
    m = m[np.isfinite(m["mae"])].sort_values(["mae", "method"])
    if m.empty:
        raise ValueError(f"No H1 selection predictions for {selection_year}; rerun stage 12")
    return str(m.iloc[0]["method"])


def national(predictions, method, origin):
    p = predictions[(predictions["protocol"] == "MS") & (predictions["method"] == method)
                    & (predictions["origin"] == pd.Timestamp(str(origin) + "-01"))]
    g = p.groupby("DATE")[["y_true", "y_pred"]].sum(min_count=1).sort_index()
    g["err"] = g["y_true"] - g["y_pred"]
    return g


def block_sum(series, length, block, B, rng):
    valid = [np.asarray(s, float) for s in series if len(s) and np.isfinite(s).all()]
    if not valid or length <= 0:
        raise ValueError("Annual intervals require finite earlier calibration errors and a positive horizon")
    out = np.empty(B)
    for b in range(B):
        s = valid[rng.integers(len(valid))]
        out[b] = s[S.block_indices(len(s), block, rng, length)].sum()
    return out


def independent_sum(residuals, n_cells, B, rng):
    r = np.asarray(residuals, float)
    r = r[np.isfinite(r)]
    if not len(r) or n_cells <= 0:
        raise ValueError("Independent comparison requires residuals and forecast cells")
    return np.array([rng.choice(r, size=n_cells, replace=True).sum() for _ in range(B)])


def same_horizon_ranges(predictions, method, historical_origins, horizon):
    """Descriptive historical min/max for THIS method; not a 95% interval."""
    errors = []
    for o in historical_origins:
        g = national(predictions, method, o)
        date = pd.Timestamp(str(o) + "-01") + pd.DateOffset(months=int(horizon))
        if date in g.index and np.isfinite(g.loc[date, "err"]):
            errors.append(float(g.loc[date, "err"]))
    if len(errors) < 2:
        return np.nan, np.nan, len(errors)
    return min(errors), max(errors), len(errors)

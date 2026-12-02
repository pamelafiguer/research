# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 28 · Adaptive conformal inference for one-month-ahead intervals (FQ4).

Every month from the first ACI origin, each method of stages 25-26 issues a one-month-
ahead forecast of every series (log1p counts). The interval is the point forecast plus or
minus a radius taken from the absolute errors of the previous 12 issues:

* static split conformal: the radius at the fixed level 0.90 (gamma = 0);
* adaptive conformal inference (Gibbs and Candes, 2021): the level is updated after each
  outcome, alpha_{t+1} = alpha_t + gamma (0.10 - miss_t), gamma = 0.05 (primary; the
  sequences are short) with 0.01 and 0.10 as sensitivity.

Coverage, interval width (in cases) and the share of unbounded intervals (the adaptive
level can exceed what 12 past errors support) are counted over the issues of December
2023 to November 2025, per series and level. Only months before each issue enter its
radius (FA-01); the static and adaptive rules see the same errors (FA-02). Amendment F2
(after the first results showed many unbounded adaptive intervals): the same rules with
a 24-issue window, reported as a sensitivity on the same evaluated issues. Amendment F6 (v7,
declared before running): quantile tracking, a bounded adaptive radius (P-control of
conformal PID, step 0.1 x the largest recent error; 0.05 and 0.2 as sensitivity), on the
same issues; the combinations of amendment F4 are scored like every other method.
"""

from __future__ import annotations

import importlib

import _common as C
import _fsys as F
import numpy as np
import pandas as pd
from _stage import run_stage

RESULTS_VERSION = 2


def main(ctx) -> None:
    fs = C.FSYS
    ac = fs["aci"]
    h = importlib.import_module("24_fs_hierarchy").load_hierarchy()
    counts = h.counts
    Ylog = np.log1p(counts)
    dates = h.dates
    plan = F.plan_origins(dates, fs["rolling"], ac, C.MODE == "smoke")
    pred, origins, _, _, _ = importlib.import_module("27_fs_evaluate").all_methods(h)
    pos = {s: k for k, s in enumerate(origins)}
    seq = plan["aci"]
    ctx.check("FA-00", "one-month-ahead origins are consecutive and all have forecasts",
              all(b == a + 1 for a, b in zip(seq, seq[1:], strict=False)) and all(s in pos for s in seq), f"{len(seq)} issues")
    target = float(ac["target_coverage"])
    gammas = [0.0, float(ac["gamma"])] + [float(g) for g in ac["gamma_sensitivity"]]
    ev_from = plan["aci_evaluate_from"]
    evalmask = np.array([s >= ev_from for s in seq])
    first_eval = int(np.argmax(evalmask))
    windows = [plan["aci_window"]] + [int(w) for w in ac.get("window_sensitivity", []) if int(w) <= first_eval]
    if len(windows) < 1 + len(ac.get("window_sensitivity", [])):
        ctx.note("window sensitivity skipped: not enough issues before the evaluated period (smoke mode)")
    levels = np.array(h.level)
    summary, paths = [], []
    leak_ok = True
    for m, P in pred.items():
        with ctx.step(m):
            yhat = np.stack([P[pos[s]][0] for s in seq])                 # issues x series (log1p)
            yobs = np.stack([Ylog[s + 1] for s in seq])
            scores = np.abs(yobs - yhat)
            qt = fs["v7"]["quantile_tracking"]
            specs = [(w, "aci", g) for w in windows for g in gammas] + \
                    [(plan["aci_window"], "qt", float(lr)) for lr in [qt["lr"]] + list(qt["lr_sensitivity"])]
            for window, kind, g in specs:
                cov = np.full(scores.shape, np.nan)
                rad = np.full(scores.shape, np.nan)
                alp = np.full(scores.shape, np.nan)
                for j in range(h.n):
                    if kind == "aci":
                        out = F.aci(scores[:, j], window, target, g)
                        cov[:, j], rad[:, j], alp[:, j] = out["covered"], out["radius"], out["alpha_t"]
                    else:
                        out = F.quantile_tracking(scores[:, j], window, target, g)
                        cov[:, j], rad[:, j] = out["covered"], out["radius"]
                if kind == "aci" and g == 0.0:
                    t = max(window, first_eval) + 3
                    leak_ok &= bool(rad[t, 0] == F.conformal_radius(scores[t - window:t, 0], 1 - target))
                lo = np.expm1(yhat - rad)
                hi = np.expm1(yhat + rad)
                width = np.where(np.isfinite(rad), hi - np.maximum(lo, 0), np.inf)
                rule = "static split conformal" if g == 0 else f"ACI gamma={g:g}"
                role = ("primary" if g == float(ac["gamma"]) else "reference" if g == 0 else "sensitivity")
                if window != plan["aci_window"]:
                    role = "window sensitivity (F2)"
                if kind == "qt":
                    rule = f"quantile tracking lr={g:g}"
                    role = "primary (F6)" if g == float(qt["lr"]) else "sensitivity (F6)"
                for lv in ("national", "type", "department", "bottom"):
                    cols = levels == lv
                    c = cov[evalmask][:, cols]
                    w = width[evalmask][:, cols]
                    per_series = np.nanmean(c, axis=0)
                    summary.append({"method": m, "rule": rule, "gamma": g if kind == "aci" else float("nan"),
                                    "lr": g if kind == "qt" else float("nan"), "window": window, "role": role, "level": lv,
                                    "issues": int(evalmask.sum()), "series": int(cols.sum()),
                                    "coverage": float(np.nanmean(c)),
                                    "mean_abs_coverage_gap": float(np.mean(np.abs(per_series - target))),
                                    "series_within_5pp": float(np.mean(np.abs(per_series - target) <= 0.05)),
                                    "median_width_cases": float(np.median(w[np.isfinite(w)])) if np.isfinite(w).any()
                                    else float("inf"),
                                    "share_unbounded": float(np.mean(~np.isfinite(w)))})
                keep = [i for i, n in enumerate(h.names) if levels[i] in ("national", "type")]
                for j in keep:
                    paths.append(pd.DataFrame({"method": m, "rule": rule, "gamma": g if kind == "aci" else float("nan"),
                                               "lr": g if kind == "qt" else float("nan"), "window": window,
                                               "series": h.names[j],
                                               "issue": [f"{dates[s]:%Y-%m}" for s in seq],
                                               "target": [f"{dates[s + 1]:%Y-%m}" for s in seq],
                                               "y": counts[np.array(seq) + 1, j], "pred": np.expm1(yhat[:, j]),
                                               "lower": np.maximum(lo[:, j], 0), "upper": hi[:, j],
                                               "radius": rad[:, j], "alpha_t": alp[:, j], "covered": cov[:, j],
                                               "evaluated": evalmask}))
    ctx.check("FA-01", "radius at issue t uses only the errors of issues before t (static rule reproduced)", leak_ok)
    SUM = pd.DataFrame(summary)
    ctx.check("FA-02", "static and adaptive rules scored on the same issues and series",
              SUM.groupby(["method", "level"])["issues"].nunique().max() == 1)
    qtp = SUM[SUM["role"] == "primary (F6)"]
    ctx.check("FA-03", "quantile-tracking intervals are always bounded (F6)", bool((qtp["share_unbounded"] == 0).all()))
    w0 = SUM["window"] == plan["aci_window"]
    ctx.save_table(SUM, "aci_coverage.csv", "coverage, gap to 90 %, width and unbounded share of one-month-ahead "
                   "intervals, static vs adaptive, by method and level (issues Dec 2023 - Nov 2025)")
    ctx.save_table(pd.concat(paths, ignore_index=True), "aci_paths.parquet",
                   "issue-by-issue intervals of the national and type series")
    src = "steps/28_fs_adaptive_calibration/aci_coverage.csv"
    for lv in ("national", "department", "bottom"):
        ctx.result(f"coverage_gap_qt_{lv}", round(float(qtp[qtp["level"] == lv]["mean_abs_coverage_gap"].mean()), 4),
                   "fraction", f"mean |coverage - 0.90| of quantile tracking (F6), averaged over methods, {lv}",
                   "steps/28_fs_adaptive_calibration/aci_coverage.csv")
        ctx.result(f"unbounded_share_aci_{lv}",
                   round(float(SUM[(SUM["level"] == lv) & w0 & (SUM["role"] == "primary")]["share_unbounded"].mean()), 4),
                   "fraction", f"share of unbounded ACI intervals (primary), {lv}", "steps/28_fs_adaptive_calibration/aci_coverage.csv")
        a = SUM[(SUM["level"] == lv) & w0]
        st = a[a["gamma"] == 0.0]["mean_abs_coverage_gap"].mean()
        ad = a[a["role"] == "primary"]["mean_abs_coverage_gap"].mean()
        ctx.result(f"coverage_gap_static_{lv}", round(float(st), 4), "fraction",
                   f"mean |coverage - 0.90| of the static rule, averaged over methods, {lv}", src)
        ctx.result(f"coverage_gap_aci_{lv}", round(float(ad), 4), "fraction",
                   f"mean |coverage - 0.90| of ACI (primary gamma), averaged over methods, {lv}", src)


if __name__ == "__main__":
    raise SystemExit(run_stage("28_fs_adaptive_calibration", main, RESULTS_VERSION))

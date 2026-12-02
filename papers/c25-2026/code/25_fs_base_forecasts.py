# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 25 · Rolling-origin base forecasts of every series of the hierarchy (FQ1).

At every origin s (the months listed by `_fsys.plan_origins`: evaluation origins, the
origins of their residual pools and the one-month-ahead origins of stage 28), every one
of the 104 series receives a 12-month path on y = log(1 + registered cases) from:

* rules: seasonal naive, mean of the last 12 months, mean of the last 3 months;
* ETS: damped additive trend, additive seasonality (statsmodels), one fit per series
  and origin on the history up to s; a failed fit falls back to the 12-month mean and is
  counted (fit_audit.csv);
* count_glm: pooled Poisson GLM per horizon on counts with exposure = mean count of the
  last 12 months (+0.5), negative-binomial dispersion by moments;
* lightgbm: one global model per origin over all series and horizons (target = y(s+h)
  minus the 12-month mean; features relative to that mean, the horizon, the level and
  the type group). Hyperparameters fixed in forecast_system.yaml before any run: no
  tuning, so there is no selection to leak.

Global models are refitted at every origin on rows whose target month is <= s (FB-02).
Features at s use months <= s only (FB-01). Every method has a path for every needed
origin (FB-03). Seasonal naive equals the value 12 months before (FB-04).
"""

from __future__ import annotations

import importlib
import time

import _common as C
import _fsys as F
import _trajectory as TJ
import numpy as np
import pandas as pd
from _stage import run_stage

RESULTS_VERSION = 2
LEVELS = ("national", "type", "department", "bottom")


def design_rows(Ylog: np.ndarray, counts: np.ndarray, dates, h: F.Hierarchy, s_idx, H: int) -> pd.DataFrame:
    """Direct rows (series, origin, horizon) with relative features, level and group dummies and exposure."""
    rows = TJ.direct_rows(Ylog, dates, np.asarray(s_idx), range(1, H + 1))
    rows["t"] = rows["s"] + rows["h"]
    lv = np.array(h.level)[rows["dep"].to_numpy()]
    for L in LEVELS[1:]:
        rows[f"lv_{L}"] = (lv == L).astype(float)
    grp = np.array([n.split("|")[-1] if n.startswith(("TYPE|", "CELL|")) else "ALL" for n in h.names])
    g = grp[rows["dep"].to_numpy()]
    for G in h.groups:
        rows[f"gr_{G}"] = (g == G).astype(float)
    s = rows["s"].to_numpy()
    d = rows["dep"].to_numpy()
    csum = np.vstack([np.zeros((1, counts.shape[1])), np.cumsum(counts, axis=0)])
    rows["exposure"] = (csum[s + 1, d] - csum[s - 11, d]) / 12.0 + 0.5
    t = rows["t"].to_numpy()
    rows["count_y"] = np.where(t < counts.shape[0], counts[np.minimum(t, counts.shape[0] - 1), d], np.nan)
    return rows


def global_features(h: F.Hierarchy) -> list[str]:
    return TJ.FEATURES + ["base"] + [f"lv_{L}" for L in LEVELS[1:]] + [f"gr_{G}" for G in h.groups]


def main(ctx) -> None:
    fs = C.FSYS
    ro, me = fs["rolling"], fs["methods"]
    h = importlib.import_module("24_fs_hierarchy").load_hierarchy()
    counts = h.counts
    Ylog = np.log1p(counts)
    dates = h.dates
    plan = F.plan_origins(dates, ro, fs["aci"], C.MODE == "smoke")
    H, needed = plan["H"], plan["needed"]
    n = h.n
    rng = np.random.default_rng(C.SEED)
    with ctx.step("FB-01 leakage"):
        ok = True
        for s in (needed[0], needed[len(needed) // 2], needed[-1]):
            a = TJ.direct_rows(Ylog, dates, np.array([s]), range(1, H + 1), target=False)
            Yp = Ylog.copy()
            Yp[s + 1:] = rng.normal(size=Yp[s + 1:].shape) * 5
            b = TJ.direct_rows(Yp, dates, np.array([s]), range(1, H + 1), target=False)
            ok &= bool(np.allclose(a[TJ.FEATURES + ["base", "last", "seas"]].to_numpy(),
                                   b[TJ.FEATURES + ["base", "last", "seas"]].to_numpy()))
        ctx.check("FB-01", "features unchanged when every month after the origin is altered", ok)

    methods = list(me["rules"]) + (["ets"] if me["ets"]["use"] else []) + \
        (["count_glm"] if me["count_glm"]["use"] else []) + (["lightgbm"] if me["lightgbm"]["use"] else [])
    pred = {m: np.full((len(needed), H, n), np.nan) for m in methods}
    glm_mu = np.full((len(needed), H, n), np.nan)
    glm_alpha = np.full((len(needed), H), np.nan)
    audit = []
    pos = {s: k for k, s in enumerate(needed)}

    with ctx.step("rules"):
        for s in needed:
            for r in me["rules"]:
                pred[r][pos[s]] = F.rule_forecast(Ylog, s, H, r)
        k = pos[needed[-1]]
        ctx.check("FB-04", "seasonal naive equals the value 12 months before",
                  np.allclose(pred["seasonal_naive"][k], Ylog[needed[-1] - 11:needed[-1] + 1]))

    if "ets" in methods:
        with ctx.step("ets"):
            from joblib import Parallel, delayed
            e = me["ets"]
            t0 = time.time()
            jobs = [(s, j) for s in needed for j in range(n)]
            out = Parallel(n_jobs=-1, batch_size=64)(
                delayed(F.ets_path)(Ylog[:s + 1, j], H, e["trend"], e["damped"], e["seasonal"], e["min_obs_seasonal"])
                for s, j in jobs)
            fallback = 0
            for (s, j), path in zip(jobs, out, strict=True):
                if not np.all(np.isfinite(path)):
                    path = pred["mean_12m"][pos[s], :, j]
                    fallback += 1
                pred["ets"][pos[s], :, j] = path
            audit.append({"method": "ets", "fits": len(jobs), "fallbacks_to_mean_12m": fallback,
                          "seconds": round(time.time() - t0, 1)})
            ctx.note(f"ETS: {len(jobs)} fits, {fallback} fell back to the 12-month mean")

    allrows = design_rows(Ylog, counts, dates, h, np.arange(plan["first"], needed[-1] + 1), H)
    feats = global_features(h)
    leak_ok = True
    if "count_glm" in methods:
        with ctx.step("count_glm"):
            t0 = time.time()
            glm_feats = [f for f in feats if f not in ("h", "base")]
            for s in needed:
                for hh in range(1, H + 1):
                    tr = allrows[(allrows["t"] <= s) & (allrows["h"] == hh) & allrows["count_y"].notna()]
                    te = allrows[(allrows["s"] == s) & (allrows["h"] == hh)].sort_values("dep")
                    leak_ok &= bool(tr["t"].max() <= s) and len(te) == n
                    Xtr = np.column_stack([tr[glm_feats].to_numpy(), np.log(tr["exposure"].to_numpy())])
                    Xte = np.column_stack([te[glm_feats].to_numpy(), np.log(te["exposure"].to_numpy())])
                    g = F.CountGLM(float(me["count_glm"]["l2"])).fit(Xtr, tr["count_y"].to_numpy(), tr["exposure"].to_numpy())
                    mu = g.predict_mean(Xte, te["exposure"].to_numpy())
                    glm_mu[pos[s], hh - 1] = mu
                    glm_alpha[pos[s], hh - 1] = g.alpha
                    pred["count_glm"][pos[s], hh - 1] = np.log1p(mu)
            audit.append({"method": "count_glm", "fits": len(needed) * H, "fallbacks_to_mean_12m": 0,
                          "seconds": round(time.time() - t0, 1),
                          "median_nb_dispersion": float(np.nanmedian(glm_alpha))})
    if "lightgbm" in methods:
        with ctx.step("lightgbm"):
            from lightgbm import LGBMRegressor
            t0 = time.time()
            prm = dict(me["lightgbm"]["params"])
            if C.MODE == "smoke":
                prm["n_estimators"] = int(me["lightgbm"]["smoke_estimators"])
            for s in needed:
                tr = allrows[(allrows["t"] <= s) & allrows["y"].notna()]
                te = allrows[allrows["s"] == s].sort_values(["h", "dep"])
                leak_ok &= bool(tr["t"].max() <= s) and len(te) == n * H
                mdl = LGBMRegressor(random_state=C.SEED, n_jobs=-1, verbose=-1, **prm)
                mdl.fit(tr[feats], tr["y"] - tr["base"])
                p = te["base"].to_numpy() + mdl.predict(te[feats])
                pred["lightgbm"][pos[s]] = p.reshape(H, n)
            audit.append({"method": "lightgbm", "fits": len(needed), "fallbacks_to_mean_12m": 0,
                          "seconds": round(time.time() - t0, 1)})
    ctx.check("FB-02", "global models trained only on targets <= origin; one prediction per series and horizon", leak_ok)
    complete = all(np.isfinite(v).all() for v in pred.values())
    ctx.check("FB-03", "every method has a finite path for every needed origin", complete,
              ", ".join(f"{m}: {int((~np.isfinite(v)).sum())} missing" for m, v in pred.items()))

    np.savez_compressed(ctx.out / "base_forecasts.npz", origins=np.array(needed), names=np.array(h.names),
                        methods=np.array(methods), glm_mu=glm_mu, glm_alpha=glm_alpha,
                        **{f"pred_{m}": v for m, v in pred.items()})
    ctx.register(ctx.out / "base_forecasts.npz", "log1p point paths (origins x horizons x series) of every method; "
                 "count-GLM means and dispersions")
    rows = []
    for s in plan["eval"]:
        k = pos[s]
        tgt = np.arange(s + 1, s + H + 1)
        for m in methods:
            rows.append(pd.DataFrame({"origin": f"{dates[s]:%Y-%m}", "method": m,
                                      "series": np.tile(h.names, H), "level": np.tile(h.level, H),
                                      "h": np.repeat(np.arange(1, H + 1), n),
                                      "DATE": np.repeat(dates[tgt], n),
                                      "y_true": counts[tgt].ravel(), "y_pred": np.expm1(pred[m][k]).ravel()}))
    ctx.save_table(pd.concat(rows, ignore_index=True), "forecast_rows.parquet",
                   "base point forecasts (registered cases) of the evaluation origins")
    ctx.save_table(pd.DataFrame(audit), "fit_audit.csv", "fits, fallbacks and time per method")
    ctx.save_json(plan | {"pools": {str(k): v for k, v in plan["pools"].items()},
                          "dates": [f"{d:%Y-%m}" for d in dates]}, "design.json",
                  "origins of the evaluation, residual pools and the adaptive-calibration study")
    ctx.result("evaluation_origins", len(plan["eval"]), "origins", "rolling evaluation origins",
               "steps/25_fs_base_forecasts/design.json")
    ctx.result("methods", len(methods), "methods", "base methods of this stage", "steps/25_fs_base_forecasts/fit_audit.csv")


if __name__ == "__main__":
    raise SystemExit(run_stage("25_fs_base_forecasts", main, RESULTS_VERSION))

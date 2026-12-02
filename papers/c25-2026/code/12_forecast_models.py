# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 12 · Information audit and fair forecasting competition on identical observations; legacy protocol replicated.

Answers RQ6. Target: monthly registered cases per department x type cell (state-aware
grid from stage 02: not-recorded and residual cells are excluded, never zeros).

Periods (observation 5): models are fitted on target months from
`forecast.train_start` (2021-01, after the 2019 reclassification has left the
lag-12 window) to December 2023; 2023 selects methods using a separate fit through 2022; the final fit ends
in 2023, 2024 calibrates intervals (stage 13), and 2025 is the test
year, used once.

Protocol H1 (one month ahead): every month of 2024-2025 is forecast from the
observed months before it.

Protocol MS (multi-step, recursive): successive historical origins
(Dec 2021 ... Dec 2024) retrain the models on all months up to the origin and
forecast 12 months; the two declared issuance origins forecast 2026: Dec 2025
(Jan-Mar 2026 then serve as a genuine out-of-sample check) and Mar 2026
(update for Apr-Dec).

Fair competition (observation 8): the same-month-last-year rule and a clearly
defined historical mean (previous 12 months) are always in the race, with the
3-month and seasonal 3-year means, and every method is scored on exactly the
same rows (check FC-03). Errors are broken down by department, type and period.

Information audit (observation 9): features read only months before the
target; the check FC-04 recomputes them after overwriting the target month
and everything after it, and requires identical values. No contemporaneous
quantity (cases or NUM_REGISTROS of the month forecast) is an input.

Legacy protocol: the manuscript's set-up is replicated as written (cells with
cases only, year, month and label codes, no lags; train <= 2023, test
2024-2025) next to history-based rules, to show the unequal information.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import _common as C
import _data as D
import _forecast as F
from _progress import prog
from _stage import run_stage

RESULTS_VERSION = 4


def run_h1(grid: F.Grid, first_t: int, train_end_t: int, test_ts: list[int], methods: list[str]) -> pd.DataFrame:
    X, y = F.training_set(grid, first_t, train_end_t)
    fitted = {m: F.make_model(m).fit(X, y) for m in methods if m in F.MODELS}
    rows = []
    for t in test_ts:
        ok = grid.eligible(grid.Y, t) & np.isfinite(grid.Y[:, t])
        Xt = grid.features(grid.Y, t)[ok]
        ok_idx = np.flatnonzero(ok)
        fin = np.isfinite(Xt).all(axis=1)
        Xt, ok_idx = Xt[fin], ok_idx[fin]
        scale = Xt[:, F.FEATURES.index("roll12")]
        for m in methods:
            pred = fitted[m].predict(Xt) if m in fitted else F.baseline(m, grid.Y, t)[ok_idx]
            rows.append(pd.DataFrame({"protocol": "H1", "origin": grid.date_of(t - 1), "training_end": grid.date_of(train_end_t), "method": m, "pair": ok_idx,
                                      "DATE": grid.date_of(t), "horizon": 1, "y_true": grid.Y[ok_idx, t],
                                      "y_pred": np.maximum(pred, 0), "scale": scale}))
    return pd.concat(rows, ignore_index=True)


def run_ms(grid: F.Grid, first_t: int, origin_t: int, horizon: int, methods: list[str]) -> pd.DataFrame:
    X, y = F.training_set(grid, first_t, origin_t)
    n_obs = grid.Y.shape[1]
    act0 = grid.eligible(grid.Y, origin_t + 1) if origin_t + 1 < n_obs else None
    if act0 is None:
        Yx = grid.extend(1)
        act0 = grid.eligible(Yx, origin_t + 1)
    rows = []
    for m in methods:
        model = F.make_model(m).fit(X, y) if m in F.MODELS else None
        Yw = grid.extend(max(0, origin_t + horizon + 1 - n_obs))
        Yw[:, origin_t + 1:] = np.nan
        for h in range(1, horizon + 1):
            t = origin_t + h
            feats = grid.features(Yw, t)
            pred = model.predict(np.nan_to_num(feats, nan=0.0)) if model is not None else F.baseline(m, Yw, t)
            pred = np.where(np.isfinite(pred), np.maximum(pred, 0), np.nan)   # a baseline without history stays missing
            pred[~act0] = np.nan
            Yw[:, t] = pred
            truth = grid.Y[act0, t] if t < n_obs else np.full(act0.sum(), np.nan)
            rows.append(pd.DataFrame({"protocol": "MS", "origin": grid.date_of(origin_t), "method": m,
                                      "training_end": grid.date_of(origin_t), "pair": np.flatnonzero(act0), "DATE": grid.date_of(t), "horizon": h,
                                      "y_true": truth, "y_pred": pred[act0],
                                      "scale": feats[act0, F.FEATURES.index("roll12")]}))
    return pd.concat(rows, ignore_index=True)


def information_audit(grid: F.Grid, ts: list[int]) -> pd.DataFrame:
    rows = []
    for t in ts:
        base = grid.features(grid.Y, t)
        Yc = grid.Y.copy()
        Yc[:, t:] = 1e9            # the month forecast and everything after it
        masked = grid.features(Yc, t)
        diff = np.nanmax(np.abs(np.nan_to_num(base, nan=0) - np.nan_to_num(masked, nan=0)), axis=0)
        for f, d in zip(F.FEATURES, diff):
            rows.append({"target_month": grid.date_of(t).strftime("%Y-%m"), "feature": f, "reads": F.FEATURE_SOURCES[f],
                         "max_change_when_future_overwritten": float(d), "uses_future": bool(d > 0)})
    return pd.DataFrame(rows)


def legacy_protocol(panel: pd.DataFrame) -> pd.DataFrame:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Lasso, LinearRegression, Ridge
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from xgboost import XGBRegressor
    sp = C.CONFIG["split"]
    df = panel[panel["YEAR"] <= sp["test_year"]].sort_values(["REGION", "MODALIDAD", "YEAR", "MONTH"]).copy()
    df["R"] = LabelEncoder().fit_transform(df["REGION"])
    df["M"] = LabelEncoder().fit_transform(df["MODALIDAD"])
    df["MA3"] = df.groupby(["REGION", "MODALIDAD"])["TOTAL_CASOS"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    df["SN"] = df.groupby(["REGION", "MODALIDAD"])["TOTAL_CASOS"].shift(1)
    feats = ["YEAR", "MONTH", "R", "M"]
    tr = df[df["YEAR"] <= sp["train_years"][1]]
    te = df[df["YEAR"].isin([sp["validation_year"], sp["test_year"]])]
    sc = StandardScaler().fit(tr[feats])
    Xtr, Xte, ytr, yte = sc.transform(tr[feats]), sc.transform(te[feats]), tr["TOTAL_CASOS"].to_numpy(), te["TOTAL_CASOS"].to_numpy()
    n_est = C.CONFIG["forecast"]["smoke_estimators"] if C.MODE == "smoke" else 200
    models = {"linear_regression": LinearRegression(), "ridge": Ridge(alpha=1.0), "lasso": Lasso(alpha=0.1, max_iter=5000),
              "random_forest": RandomForestRegressor(n_estimators=n_est, random_state=C.SEED, n_jobs=-1),
              "xgboost": XGBRegressor(n_estimators=n_est, learning_rate=0.05, random_state=C.SEED, verbosity=0)}
    rows = []
    for name, m in models.items():
        p = np.maximum(m.fit(Xtr, ytr).predict(Xte), 0)
        rows.append({"method": name, "information": "year, month, codes (no history)", **F.metrics(yte, p)})
    ok = te["MA3"].notna()
    rows.append({"method": "moving_average_3", "information": "three preceding observed months of the pair",
                 **F.metrics(yte[ok.to_numpy()], te.loc[ok, "MA3"].to_numpy()), "note": f"{int((~ok).sum())} cells without history dropped"})
    ok = te["SN"].notna()
    rows.append({"method": "last_observed", "information": "previous observed month of the pair",
                 **F.metrics(yte[ok.to_numpy()], te.loc[ok, "SN"].to_numpy())})
    return pd.DataFrame(rows)


def main(ctx) -> None:
    sp, fc = C.CONFIG["split"], C.CONFIG["forecast"]
    methods = F.MODELS + F.BASELINES
    states = D.load_states()
    src = "steps/12_forecast_models/"

    with ctx.step("grid"):
        grid = F.Grid(states)
        last = grid.dates[-1]
        first_t = grid.t(f"{fc['train_start']}-01")
        known = np.isfinite(grid.Y)
        ctx.note(f"grid {grid.Y.shape[0]} pairs x {grid.Y.shape[1]} months ({grid.dates[0]:%Y-%m}..{last:%Y-%m}); "
                 f"{int((~known).sum())} cells not recorded/residual kept as missing, not zero")
        ctx.check("FC-01", "grid conserves every report of observed and zero cells",
                  abs(np.nansum(grid.Y) - states.loc[states["STATE"].isin(["observed", "zero"]), "TOTAL_CASOS"].sum()) < 1e-6)

    with ctx.step("information audit"):
        audit_ts = [grid.t(f"{y}-{m:02d}-01") for y in (sp["validation_year"], sp["test_year"]) for m in (1, 6, 12)]
        audit = information_audit(grid, audit_ts)
        import importlib.util
        spec = importlib.util.spec_from_file_location("panel_stage_audit", C.HERE / "02_population_rates.py")
        panel_stage = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(panel_stage)
        rec = D.load_records()
        periods = pd.PeriodIndex.from_fields(year=rec["YEAR"], month=rec["MONTH"], freq="M")
        months = pd.period_range(periods.min(), periods.max(), freq="M")
        original = panel_stage.modality_states(rec, months)
        changed = rec.copy()
        changed.loc[periods > pd.Period(C.CONFIG["panel"]["state_fit_end"], "M"), "CANTIDAD"] = 10**9
        invariant = original.equals(panel_stage.modality_states(changed, months))
        ctx.check("FC-06", "state inference is invariant to future count changes", invariant)
        ctx.save_table(audit, "info_audit.csv", "per feature: months it reads, and change when the target month and later are overwritten")
        ctx.check("FC-04", "no feature reads the month forecast or later", not audit["uses_future"].any(),
                  f"{int(audit['uses_future'].sum())} feature-months use the future")
        ctx.result("features_used", F.FEATURES, "", "forecasting inputs (all from months before the target)", src + "info_audit.csv")

    with ctx.step("protocol H1"):
        train_end = grid.t(f"{sp['train_years'][1]}-12-01")
        tests = [grid.t(d) for d in grid.dates if d.year in (sp["validation_year"], sp["test_year"])]
        selection_year = int(fc["selection_year"])
        ctx.check("FC-05", "selection < calibration < test",
                  selection_year < int(fc["calibration_year"]) < sp["test_year"])
        selection_ts = [grid.t(d) for d in grid.dates if d.year == selection_year]
        selection = run_h1(grid, first_t, grid.t(f"{selection_year - 1}-12-01"), selection_ts, methods)
        h1 = pd.concat([selection, run_h1(grid, first_t, train_end, tests, methods)], ignore_index=True)
        prog("protocols", 1, 2, "H1")

    with ctx.step("protocol MS"):
        origins = list(fc["rolling_origins"]) + [fc["issuance"]["primary"], fc["issuance"]["update"]]
        ms = []
        for i, o in enumerate(dict.fromkeys(origins), 1):
            ot = grid.t(f"{o}-01")
            horizon = 12 if ot < grid.Y.shape[1] - 1 else 12 - last.month
            if horizon <= 0:
                continue
            ms.append(run_ms(grid, first_t, ot, horizon, methods))
            prog("origins", i, len(origins), o)
        ms = pd.concat(ms, ignore_index=True)

    with ctx.step("metrics"):
        pred = pd.concat([h1, ms], ignore_index=True)
        pred = pred.merge(grid.pairs.reset_index().rename(columns={"index": "pair"}), on="pair", how="left")
        scored = pred[pred["y_true"].notna()].copy()
        scored["period"] = np.where(scored["protocol"] == "H1", scored["DATE"].dt.year.astype(str),
                                    "origin " + scored["origin"].dt.strftime("%Y-%m"))
        # Observation 8: score every method on the intersection of rows all methods could forecast.
        keys = ["protocol", "origin", "pair", "DATE"]
        n_methods = scored["method"].nunique()
        complete = scored.assign(ok=scored["y_pred"].notna()).groupby(keys)["ok"].agg(["sum", "size"])
        complete = complete[(complete["sum"] == n_methods) & (complete["size"] == n_methods)].reset_index()[keys]
        before = len(scored)
        scored = scored.merge(complete, on=keys, how="inner")
        ctx.note(f"{before - len(scored)} prediction rows dropped because some method had no forecast for that cell")
        sets = scored.groupby(["protocol", "period", "method"]).size().groupby(level=[0, 1]).nunique()
        ctx.check("FC-03", "every method scored on exactly the same observations", bool((sets == 1).all()))
        pred = pred.merge(complete.assign(scored=True), on=keys, how="left")
        pred["scored"] = pred["scored"].fillna(False).astype(bool)
        ctx.check("FC-02", "no scored prediction is negative", bool((scored["y_pred"] >= 0).all()))
        ctx.save_table(pred, "predictions.parquet", "cell forecasts of every method, protocol, origin and horizon")
        rows = []
        for (proto, period, m), g in scored.groupby(["protocol", "period", "method"]):
            nat = g.groupby("DATE")[["y_true", "y_pred"]].sum()
            rows.append({"protocol": proto, "period": period, "method": m,
                         "kind": "model" if m in F.MODELS else "baseline",
                         "definition": F.BASELINE_DEFINITIONS.get(m, "learner on lags 1-3 and 12, 3/12-month mean and max, calendar, codes"),
                         **F.metrics(g["y_true"], g["y_pred"]),
                         "national_monthly_mae": float(np.mean(np.abs(nat["y_true"] - nat["y_pred"]))),
                         "months": int(g["DATE"].nunique())})
        met = pd.DataFrame(rows)
        ctx.save_table(met, "metrics.csv", "MAE, RMSE, R2, MAPE, WAPE and bias by protocol, period and method")
        for proto, period in (("H1", str(sp["validation_year"])), ("H1", str(sp["test_year"])),
                              ("MS", f"origin {sp['validation_year']}-12")):
            sub = met[(met["protocol"] == proto) & (met["period"] == period)].set_index("method")
            if sub.empty:
                continue
            bm = sub[sub["kind"] == "model"]["mae"].idxmin()
            bb = sub[sub["kind"] == "baseline"]["mae"].idxmin()
            key = f"{proto.lower()}_{period.replace('origin ', 'o').replace('-', '')}"
            ctx.result(f"{key}_best_model", bm, "", f"lowest MAE among learners, {proto} {period}", src + "metrics.csv",
                       mae=float(sub.loc[bm, "mae"]))
            ctx.result(f"{key}_best_baseline", bb, "", f"lowest MAE among baselines, {proto} {period}", src + "metrics.csv",
                       mae=float(sub.loc[bb, "mae"]))
            ctx.result(f"{key}_mae_ratio", float(sub.loc[bm, "mae"] / sub.loc[bb, "mae"]), "",
                       f"MAE best learner / best baseline, {proto} {period} (< 1: learner better)", src + "metrics.csv")

    with ctx.step("errors by group"):
        rows = []
        focus = scored[((scored["protocol"] == "H1") & (scored["DATE"].dt.year == sp["test_year"])) |
                       ((scored["protocol"] == "MS") & (scored["origin"] == pd.Timestamp(f"{sp['validation_year']}-12-01")))]
        for gt in ("REGION", "MODALIDAD"):
            for (proto, grp, m), g in focus.groupby(["protocol", gt, "method"]):
                rows.append({"protocol": proto, "group_type": gt, "group": grp, "method": m,
                             "kind": "model" if m in F.MODELS else "baseline", "n": len(g),
                             "mae": float(np.mean(np.abs(g["y_true"] - g["y_pred"]))),
                             "cases": float(g["y_true"].sum())})
        for (proto, period, m), g in scored.groupby(["protocol", "period", "method"]):
            rows.append({"protocol": proto, "group_type": "PERIOD", "group": period, "method": m,
                         "kind": "model" if m in F.MODELS else "baseline", "n": len(g),
                         "mae": float(np.mean(np.abs(g["y_true"] - g["y_pred"]))), "cases": float(g["y_true"].sum())})
        bg = pd.DataFrame(rows)
        best = (bg.sort_values("mae").groupby(["protocol", "group_type", "group", "kind"]).first()["mae"].unstack("kind")
                  .reset_index())
        best["learner_better"] = best["model"] < best["baseline"]
        bg = bg.merge(best[["protocol", "group_type", "group", "learner_better"]], on=["protocol", "group_type", "group"], how="left")
        ctx.save_table(bg, "metrics_by_group.csv", "MAE by department, type and period for every method (H1 2025 and MS from Dec 2024)")
        b = best[(best["protocol"] == "H1") & (best["group_type"] == "REGION")]
        ctx.result("h1_test_departments_learner_better", int(b["learner_better"].sum()), "departments",
                   "departments where the best learner beats the best baseline (H1, 2025)", src + "metrics_by_group.csv",
                   of=int(len(b)))

    with ctx.step("absence-policy sensitivity"):
        strict = F.Grid(states, absence_policy="unknown")
        test_ts = [grid.t(d) for d in grid.dates if d.year == sp["test_year"]]
        a = run_h1(strict, first_t, train_end, test_ts, methods)
        o = grid.t(f"{sp['test_year'] - 1}-12-01")
        b = run_ms(strict, first_t, o, 12, methods)
        alt = pd.concat([a, b], ignore_index=True)
        primary = pred[((pred.protocol == "H1") & (pred.DATE.dt.year == sp["test_year"])) |
                       ((pred.protocol == "MS") & (pred.origin == grid.date_of(o)))].copy()
        join = ["protocol", "origin", "method", "pair", "DATE"]
        common = primary.merge(alt, on=join, suffixes=("_primary", "_strict"))
        common = common[np.isfinite(common.y_true_primary) & np.isfinite(common.y_true_strict)
                        & np.isfinite(common.y_pred_primary) & np.isfinite(common.y_pred_strict)]
        ctx.check("FC-07", "absence policies compared against identical target values",
                  bool(np.allclose(common.y_true_primary, common.y_true_strict)))
        rows = []
        for (proto, method), g in common.groupby(["protocol", "method"]):
            full = primary[(primary.protocol == proto) & (primary.method == method) & primary.scored]
            for policy, suffix in [("inferred_zero", "primary"), ("unknown", "strict")]:
                rows.append({"protocol": proto, "method": method, "absence_policy": policy,
                             "primary_eligible_n": len(full), "common_n": len(g),
                             "primary_cases": float(full.y_true.sum()), "common_cases": float(g.y_true_primary.sum()),
                             **F.metrics(g.y_true_primary, g[f"y_pred_{suffix}"])})
        ctx.save_table(pd.DataFrame(rows), "absence_sensitivity.csv", "absence policies evaluated on common cells; eligibility loss reported")
        ctx.save_table(common, "absence_sensitivity_predictions.parquet", "paired predictions for independently checking absence sensitivity")

    with ctx.step("legacy protocol"):
        leg = legacy_protocol(D.load_panel())
        ctx.save_table(leg, "legacy_protocol_metrics.csv", "manuscript protocol replicated: no-history learners vs history-based rules")
        lg = leg.set_index("method")
        ctx.result("legacy_mae_ma3", float(lg.loc["moving_average_3", "mae"]), "cases", "legacy protocol MAE, 3-month moving average",
                   src + "legacy_protocol_metrics.csv")
        ctx.result("legacy_mae_xgboost", float(lg.loc["xgboost", "mae"]), "cases", "legacy protocol MAE, XGBoost without lags",
                   src + "legacy_protocol_metrics.csv")


if __name__ == "__main__":
    raise SystemExit(run_stage("12_forecast_models", main, RESULTS_VERSION))

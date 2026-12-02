# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 13: separate selection, calibration, and empirical evaluation.
H1 selects in 2023, fits through 2023, calibrates in 2024 and tests in 2025.
For annual target Y, selection uses targets <= Y-2, calibration uses Y-1;
without earlier selection data, use a predeclared seasonal-naive baseline.
These are retrospective simulations from one data vintage. Nominal bootstrap
ranges do not imply proven operational or exchangeable 95% coverage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import _common as C
import _stats as S
import _uncertainty as U
from _stage import run_stage

RESULTS_VERSION = 4


def block_sum(series: list[np.ndarray], length: int, block: int, B: int, rng) -> np.ndarray:
    out = np.empty(B)
    for b in range(B):
        ser = series[rng.integers(0, len(series))]
        out[b] = ser[S.block_indices(len(ser), block, rng, length)].sum()
    return out


def independent_sum(residuals: np.ndarray, n_cells: int, B: int, rng) -> np.ndarray:
    return np.array([rng.choice(residuals, size=n_cells, replace=True).sum() for _ in range(B)])


def main(ctx) -> None:
    fc, sp = C.CONFIG["forecast"], C.CONFIG["split"]
    alpha = fc["conformal_alpha"]
    B = C.budget(fc["annual_replicates"])
    block = fc["annual_block_months"]
    rng = np.random.default_rng(C.SEED)
    pred = pd.read_parquet(C.STEPS / "12_forecast_models" / "predictions.parquet")
    pred = pred[pred["scored"] | pred["y_true"].isna()]
    met = pd.read_csv(C.STEPS / "12_forecast_models" / "metrics.csv")
    pred["resid"] = pred["y_true"] - pred["y_pred"]
    cal_y, test_y, now_y = fc["calibration_year"], sp["test_year"], sp["nowcast_year"]
    selection_year = fc["selection_year"]
    states = pd.read_parquet(C.STEPS / "02_population_rates/panel_states.parquet")
    selection_audit = []
    lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)
    src = "steps/13_forecast_uncertainty/"

    with ctx.step("selection before calibration"):
        ctx.check("UNC-01", "selection precedes calibration and test", selection_year < cal_y < test_y)
        sel_h1 = U.select_h1_method(met, selection_year)
        sel_test_info = U.select_annual_method(met, test_y, fc["annual_fallback"])
        sel_ms = sel_test_info["method"]
        issue_info = U.select_annual_method(met, now_y, fc["annual_fallback"])
        sel_issue = issue_info["method"]
        selection_audit.append({"protocol":"H1", "target_year":test_y, "method":sel_h1,
                                "selection_target_year":selection_year, "calibration_target_year":cal_y,
                                "selection_rule":"lowest MAE in separate selection year"})
        ctx.result("selected_h1_method", sel_h1, "", f"lowest H1 MAE in selection year {selection_year}", src+"selection_audit.csv")
        ctx.result("selected_ms_method", sel_ms, "", "method selected before calibration year", src+"selection_audit.csv")
        ctx.result("issuance_method", sel_issue, "", "method selected before reserved calibration year", src+"selection_audit.csv")

    with ctx.step("cell conformal"):
        p = pred[(pred["protocol"] == "H1") & (pred["method"] == sel_h1) & pred["y_true"].notna()]
        cal, test = p[p["DATE"].dt.year == cal_y], p[p["DATE"].dt.year == test_y]
        ctx.check("UNC-02", "calibration and test use the same fitted model on disjoint years",
                  len(cal)>0 and len(test)>0 and cal.training_end.nunique()==1 and test.training_end.nunique()==1
                  and cal.training_end.iloc[0]==test.training_end.iloc[0])
        q_abs = S.conformal_quantile(np.abs(cal["resid"]), alpha)
        q_rel = S.conformal_quantile(np.abs(cal["resid"]) / np.sqrt(1 + cal["scale"]), alpha)
        size_bin = pd.qcut(test["scale"].rank(method="first"), 3, labels=["small", "medium", "large"])
        rows = []
        for score, lo, hi in (("absolute", test["y_pred"] - q_abs, test["y_pred"] + q_abs),
                              ("scaled", test["y_pred"] - q_rel * np.sqrt(1 + test["scale"]), test["y_pred"] + q_rel * np.sqrt(1 + test["scale"]))):
            lo = np.maximum(lo, 0)
            cov = (test["y_true"] >= lo) & (test["y_true"] <= hi)
            rows.append({"score": score, "group": "all", "coverage_pct": 100 * float(cov.mean()),
                         "mean_width": float((hi - lo).mean()), "n": int(len(test))})
            for g in ("small", "medium", "large"):
                m = (size_bin == g).to_numpy()
                rows.append({"score": score, "group": g, "coverage_pct": 100 * float(cov[m].mean()),
                             "mean_width": float((hi - lo)[m].mean()), "n": int(m.sum())})
        conf = pd.DataFrame(rows)
        conf["method"], conf["fit"], conf["calibration"], conf["evaluation"] = sel_h1, f"{fc['train_start']}..{cal_y - 1}-12", cal_y, test_y
        conf["selection_year"] = selection_year
        conf["coverage_status"] = "empirical; temporal dependence prevents an automatic exchangeability guarantee"
        conf["nominal_pct"] = 100 * (1 - alpha)
        ctx.save_table(conf, "conformal_cells.csv", f"split-conformal coverage and width on {test_y}, overall and by cell-size tercile")
        a = conf[(conf["score"] == "absolute") & (conf["group"] == "all")].iloc[0]
        b = conf[(conf["score"] == "scaled") & (conf["group"] == "all")].iloc[0]
        ctx.result("cell_coverage_pct", float(a["coverage_pct"]), "%", f"{test_y} coverage, constant-width conformal",
                   src + "conformal_cells.csv", method=sel_h1, width=float(a["mean_width"]))
        ctx.result("cell_coverage_scaled_pct", float(b["coverage_pct"]), "%", f"{test_y} coverage, scaled-width conformal",
                   src + "conformal_cells.csv", width=float(b["mean_width"]))
        spread = conf[conf["group"] != "all"].groupby("score")["coverage_pct"].agg(lambda s: s.max() - s.min())
        ctx.result("coverage_spread_absolute_pp", float(spread["absolute"]), "pp", "coverage range across size terciles, constant width",
                   src + "conformal_cells.csv")
        ctx.result("coverage_spread_scaled_pp", float(spread["scaled"]), "pp", "coverage range across size terciles, scaled width",
                   src + "conformal_cells.csv")

    q = pred[(pred["protocol"] == "MS") & (pred["method"] == sel_ms)]

    def national(origin: str) -> pd.DataFrame:
        g = q[q["origin"] == pd.Timestamp(f"{origin}-01")].groupby("DATE")[["y_true", "y_pred"]].sum(min_count=1)
        g["err"] = g["y_true"] - g["y_pred"]
        return g

    origins = [o for o in fc["rolling_origins"]]
    nat = {o: national(o) for o in origins}
    qi = pred[(pred["protocol"] == "MS") & (pred["method"] == sel_issue)]

    def national_issue(origin: str) -> pd.DataFrame:
        g = qi[qi["origin"] == pd.Timestamp(f"{origin}-01")].groupby("DATE")[["y_true", "y_pred"]].sum(min_count=1)
        g["err"] = g["y_true"] - g["y_pred"]
        return g

    nat_issue = {o: national_issue(o) for o in origins}

    with ctx.step("annual coverage over successive origins"):
        rows = []
        for i, o in enumerate(origins):
            target_year = int(o[:4])+1
            calibration_origins = [p for p in origins if int(p[:4])+1 == target_year-1]
            if not calibration_origins:
                continue
            choice = U.select_annual_method(met, target_year, fc["annual_fallback"])
            selection_audit.append({"protocol":"MS", "target_year":target_year, **choice})
            chosen = choice["method"]
            q = pred[(pred["protocol"] == "MS") & (pred["method"] == chosen)]
            nat = {p: national(p) for p in origins}
            prev = [nat[p]["err"].dropna().to_numpy() for p in calibration_origins]
            if any(len(e)!=12 for e in prev):
                raise ValueError("Annual calibration requires all 12 monthly residuals")
            if not prev:
                continue
            g = nat[o]
            target_year = int(o[:4]) + 1
            point_sum = float(g["y_pred"].sum())
            observed = float(g["y_true"].sum())
            blk = block_sum(prev, len(g), block, B, rng)
            cell_res = q[q["origin"].isin([pd.Timestamp(f"{p}-01") for p in calibration_origins])]["resid"].dropna().to_numpy()
            n_cells = int(q[q["origin"] == pd.Timestamp(f"{o}-01")].shape[0])
            ind = independent_sum(cell_res, n_cells, B, rng)
            bias_corrected = point_sum + float(np.median(blk))
            bi = [point_sum + float(np.percentile(blk, lo_q)), point_sum + float(np.percentile(blk, hi_q))]
            ii = [point_sum + float(np.percentile(ind, lo_q)), point_sum + float(np.percentile(ind, hi_q))]
            rows.append({"target_year": target_year, "origin": o, "method": chosen, "calibration_origins": ", ".join(calibration_origins),
                         "selection_target_year":choice["selection_target_year"],
                         "calibration_target_year":choice["calibration_target_year"],
                         "selection_rule":choice["selection_rule"],
                         "official_total":float(states.loc[states.YEAR==target_year,"TOTAL_CASOS"].sum()),
                         "excluded_cases":float(states.loc[states.YEAR==target_year,"TOTAL_CASOS"].sum())-observed,
                         "universe":"eligible department-type subtotal, not complete national total",
                         "point_sum": point_sum, "bias_corrected": bias_corrected, "observed": observed,
                         "block_low": bi[0], "block_high": bi[1], "observed_in_block": bi[0] <= observed <= bi[1],
                         "independent_low": ii[0], "independent_high": ii[1], "observed_in_independent": ii[0] <= observed <= ii[1],
                         "block_width_pct": 100 * (bi[1] - bi[0]) / bias_corrected,
                         "independent_width_pct": 100 * (ii[1] - ii[0]) / point_sum,
                         "error_point_sum_pct": 100 * (point_sum - observed) / observed,
                         "error_bias_corrected_pct": 100 * (bias_corrected - observed) / observed})
        ann = pd.DataFrame(rows)
        if ann.empty:
            raise ValueError("No annual evaluations with earlier calibration data")
        ctx.check("UNC-03", "annual selection precedes calibration and target",
                  bool((ann.selection_target_year.isna() | (ann.selection_target_year<ann.calibration_target_year)).all()
                       and (ann.calibration_target_year<ann.target_year).all()))
        ctx.check("UNC-04", "eligible subtotal reconciles with full total",
                  bool(np.allclose(ann.observed+ann.excluded_cases,ann.official_total)))
        ctx.save_table(ann[["target_year","official_total","observed","excluded_cases","universe"]],
                       "annual_reconciliation.csv", "full totals and excluded cases alongside evaluated subtotals")
        ann["note"] = "interval centred on the bias-corrected total; point_sum = plain sum of monthly forecasts"
        ctx.save_table(ann, "annual_coverage.csv", "annual national total: point sum, bias-corrected total, block and independent intervals, coverage per year")
        ctx.result("annual_block_coverage", f"{int(ann['observed_in_block'].sum())}/{len(ann)}", "years",
                   "years whose observed total falls inside the block interval", src + "annual_coverage.csv",
                   years=ann["target_year"].tolist())
        ctx.result("annual_independent_coverage", f"{int(ann['observed_in_independent'].sum())}/{len(ann)}", "years",
                   "years whose observed total falls inside the independent-cells interval", src + "annual_coverage.csv")
        last = ann[ann["target_year"] == test_y]
        if len(last):
            r = last.iloc[0]
            ctx.result("retro_2025_observed_in_block_interval", bool(r["observed_in_block"]), "",
                       f"observed {test_y} total inside the block interval", src + "annual_coverage.csv")
            ctx.result("width_ratio_block_vs_independent", float(r["block_width_pct"] / max(r["independent_width_pct"], 1e-9)), "x",
                       "how many times wider the block interval is", src + "annual_coverage.csv")

    with ctx.step("issuance Dec 2025: out-of-sample Jan-Mar 2026"):
        o1 = fc["issuance"]["primary"]
        allms = pred[(pred["protocol"] == "MS") & (pred["origin"] == pd.Timestamp(f"{o1}-01")) & pred["y_true"].notna()]
        issue_cal_origins = [o for o in origins if int(o[:4])+1 == issue_info["calibration_target_year"]]
        hist_err = [nat_issue[o]["err"].dropna().to_numpy() for o in issue_cal_origins]
        if not hist_err or any(len(e)!=12 for e in hist_err):
            raise ValueError("2026 interval requires a complete earlier calibration year")
        rows = []
        for m, g in allms.groupby("method"):
            nm = g.groupby("DATE")[["y_true", "y_pred"]].sum()
            for d, r in nm.iterrows():
                h = (d.year - int(o1[:4])) * 12 + d.month - int(o1[5:7])
                low_err, high_err, n_err = U.same_horizon_ranges(pred, m, origins, h)
                full_total = float(states.loc[states.DATE==d,"TOTAL_CASOS"].sum())
                rows.append({"method": m, "DATE": d, "horizon": h, "observed": r["y_true"], "forecast": r["y_pred"],
                             "error_pct": 100 * (r["y_pred"] - r["y_true"]) / r["y_true"],
                             "cell_mae": float(np.mean(np.abs(g.loc[g["DATE"] == d, "resid"]))),
                             "low_same_horizon": r["y_pred"] + low_err,
                             "high_same_horizon": r["y_pred"] + high_err,
                             "range_n":n_err, "range_status":"historical min/max of this method; not a 95% interval",
                             "official_total":full_total, "excluded_cases":full_total-r["y_true"],
                             "selected": m == sel_issue, "chosen_for_test": m == sel_ms})
        now = pd.DataFrame(rows)
        now["observed_in_range"] = (now["observed"] >= now["low_same_horizon"]) & (now["observed"] <= now["high_same_horizon"])
        ctx.save_table(now, "nowcast_check.csv", f"Jan-Mar {now_y} forecast issued at the close of {o1} against observed registered cases")
        s = now[now["selected"]]
        ctx.result("nowcast_error_pct", float(100 * (s["forecast"].sum() - s["observed"].sum()) / s["observed"].sum()), "%",
                   f"error of the {sel_issue} total for the observed {now_y} months (issued {o1})", src + "nowcast_check.csv")
        cm = now.groupby("method")["cell_mae"].mean().sort_values()
        ctx.result("nowcast_best_method", cm.index[0], "", f"lowest cell MAE on the observed {now_y} months", src + "nowcast_check.csv",
                   ranking=cm.round(2).to_dict())

    selection_audit.append({"protocol":"MS", "target_year":now_y, **issue_info})
    ctx.save_table(pd.DataFrame(selection_audit), "selection_audit.csv", "selection/calibration/target chronology for every decision")
    with ctx.step("retrospective Mar 2026 update"):
        o2 = fc["issuance"]["update"]
        states = pd.read_parquet(C.STEPS / "02_population_rates" / "panel_states.parquet")
        obs26 = float(states.loc[states["YEAR"] == now_y, "TOTAL_CASOS"].sum())
        months_obs = int(states.loc[states["YEAR"] == now_y, "MONTH"].nunique())
        prev_total = float(states.loc[states["YEAR"] == test_y, "TOTAL_CASOS"].sum())
        fut = qi[qi["origin"] == pd.Timestamp(f"{o2}-01")].groupby("DATE")["y_pred"].sum()
        point_sum = obs26 + float(fut.sum())
        blk = block_sum(hist_err, len(fut), block, B, rng)
        cell_res = qi[qi["origin"].isin([pd.Timestamp(f"{o}-01") for o in issue_cal_origins])]["resid"].dropna().to_numpy()
        ind = independent_sum(cell_res, int(qi[qi["origin"] == pd.Timestamp(f"{o2}-01")].shape[0]), B, rng)
        f26 = pd.DataFrame({"DATE": list(fut.index), "forecast": fut.to_numpy(), "method": sel_issue, "issued": o2})
        ctx.save_table(f26, "forecast_2026.csv", f"national monthly forecast for the remaining months of {now_y} (issued {o2})")
        out = {"method": sel_issue, "method_rule": issue_info["selection_rule"],
               "issued": o2, **issue_info,
               "issuance_status":"retrospective simulation; historical availability and revisions not verified",
               "universe":"full observed Jan-Mar plus eligible future pairs Apr-Dec; other future pairs not predicted",
               "forecast_pairs":int(qi[qi.origin==pd.Timestamp(o2+"-01")].pair.nunique()),
               "coverage_status":"exploratory nominal range, not validated operational 95% coverage",
               "observed_months": months_obs, "observed_cases": obs26,
               "forecast_remaining": float(fut.sum()), "point_sum": point_sum,
               "bias_corrected": point_sum + float(np.median(blk)),
               "block_interval": [point_sum + float(np.percentile(blk, lo_q)), point_sum + float(np.percentile(blk, hi_q))],
               "independent_interval": [point_sum + float(np.percentile(ind, lo_q)), point_sum + float(np.percentile(ind, hi_q))],
               "previous_year_total": prev_total,
               "change_vs_previous_year_pct": 100 * (point_sum + float(np.median(blk)) - prev_total) / prev_total,
               "calibration": f"eligible-subtotal errors of origins {issue_cal_origins}, blocks of {block} months, {B} replicates",
               "reconciliation": "point_sum = observed months + sum of monthly forecasts; bias_corrected adds the median "
                                 "resampled error; the interval is centred on bias_corrected",
               "coverage_record": ann.to_dict("records")}
        upd = pred[(pred["protocol"] == "MS") & (pred["origin"] == pd.Timestamp(f"{o2}-01"))]
        by_method = (obs26 + upd.groupby("method")["y_pred"].sum()).sort_values()
        out["totals_by_method"] = {m: float(t) for m, t in by_method.items()}
        out["method_dependence_pct"] = float(100 * (by_method.max() - by_method.min()) / by_method.median())
        ctx.result("annual_2026_range_by_method", [float(by_method.min()), float(by_method.max())], "cases",
                   f"{now_y} total across all methods (observed months + each method's forecast)", src + "annual_interval.json",
                   spread_pct=out["method_dependence_pct"])
        ctx.save_json(out, "annual_interval.json", f"{now_y} national total: point, bias-corrected, block and independent intervals")
        ctx.result("annual_2026_point_sum", point_sum, "cases", f"{now_y} total: observed months + forecasts", src + "annual_interval.json")
        ctx.result("annual_2026_median", out["bias_corrected"], "cases", f"{now_y} total, bias-corrected", src + "annual_interval.json",
                   interval=out["block_interval"])


if __name__ == "__main__":
    raise SystemExit(run_stage("13_forecast_uncertainty", main, RESULTS_VERSION))

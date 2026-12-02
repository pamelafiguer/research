# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 21: forecasting, independent calibration and attribution (revision A3).

For each December origin T, select hyperparameters and family using targets
T-23..T-12 and an inner fit ending T-24 (as in A2). Calibration errors come from
the selected configurations fitted on targets <= T-12 and scored on T-11..T
(as in A2). The point forecasts for T+1..T+12 then come from the same
configurations refitted on every target <= T (A3, primary): split-conformal
practice of calibrating a model that never saw the calibration year and refitting
for the final forecast. A2 (the T-12 fit frozen for the test year) is kept as a
sensitivity and exported to a2_sensitivity_*.csv; its point forecasts are one
year older than the reference rules they are compared with. Neither policy reuses
the selection year for calibration. Lag inputs use the latest available history:
at T for MS, monthly for H1. Both are post-review amendments, not blind tests.

RMS of point paths and A1 predictive-mean separation are both retained. Ranges
use joint moving blocks of independent-year residuals, all departments together.
Only one 12-month calibration path exists per origin: block exchangeability of
horizons and transfer between years are assumptions, not guarantees. Block 3
is primary; lengths 1 and 6 are separately reported sensitivity, never selected
from test coverage. Low coverage must be reported, not tuned away.

Exports include per-pair means and interval bounds for every block, seeds,
calibration residuals, chronology, and individual SHAP values with independently
obtained expected values. All aggregate A1 scores reconstruct from the exports.
Attribution explains predictions and signed mean gaps, not RMS or causes.
"""

from __future__ import annotations

import itertools

import _common as C
import _trajectory as TJ
import numpy as np
import pandas as pd
from _stage import run_stage
from scipy.stats import spearmanr

RESULTS_VERSION = 4
POLICIES = {"refit_at_origin_A3": "primary", "frozen_before_calibration_A2": "sensitivity"}
FEATURE_LABELS = {"lag0_rel": "Last month - 12-month mean", "lag1_rel": "Month t-1 - 12-month mean",
                  "lag2_rel": "Month t-2 - 12-month mean", "mean3_rel": "3-month mean - 12-month mean",
                  "slope12": "12-month slope", "seas_rel": "Same month last year - 12-month mean",
                  "msin": "Target month (sine)", "mcos": "Target month (cosine)", "h": "Horizon"}


def make(name: str, params: dict):
    fc = C.DIVERGENCE["forecast"]
    p = dict(params)
    if C.MODE == "smoke" and "n_estimators" in p:
        p["n_estimators"] = int(fc["smoke_estimators"])
    if name in ("ridge", "lasso"):
        from sklearn.linear_model import Lasso, Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        est = Ridge(alpha=p["alpha"]) if name == "ridge" else Lasso(alpha=p["alpha"], max_iter=50000)
        return make_pipeline(StandardScaler(), est)
    if name == "random_forest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(random_state=C.SEED, n_jobs=-1, **p)
    if name == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(random_state=C.SEED, n_jobs=-1, verbosity=0, subsample=0.8, colsample_bytree=0.8, **p)
    if name == "lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(random_state=C.SEED, n_jobs=-1, verbose=-1, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, **p)
    raise ValueError(name)


def grid(name: str) -> list[dict]:
    g = C.DIVERGENCE["forecast"]["grids"][name]
    keys = list(g)
    return [dict(zip(keys, v)) for v in itertools.product(*[g[k] for k in keys])]


def fit_predict(name: str, params: dict, train: pd.DataFrame, test: pd.DataFrame):
    m = make(name, params)
    m.fit(train[TJ.FEATURES].to_numpy(), (train["y"] - train["base"]).to_numpy())
    return m, test["base"].to_numpy() + m.predict(test[TJ.FEATURES].to_numpy())


def paths(rows: pd.DataFrame, pred: np.ndarray, n_dep: int) -> np.ndarray:
    """(12 x departments) path from MS rows (one per department and horizon) or H1 rows."""
    df = rows[["dep"]].assign(k=rows["h"] if rows["h"].nunique() > 1 else rows["s"], p=pred)
    return df.pivot(index="k", columns="dep", values="p").reindex(columns=range(n_dep)).to_numpy()


def attributions(model, name: str, X: np.ndarray) -> tuple[np.ndarray, float]:
    """Attributions and independently obtained expected value of the residual model."""
    if name in ("ridge", "lasso"):
        sc, est = model[0], model[-1]
        return est.coef_[None, :] * (X - sc.mean_[None, :]) / sc.scale_[None, :], float(est.intercept_)
    import shap
    explainer = shap.TreeExplainer(model)
    return np.asarray(explainer.shap_values(X)), float(np.asarray(explainer.expected_value).reshape(-1)[0])


def temporal_split(Y, dates, first, end, horizons):
    """Select in T-23..T-12; fit through T-12 and calibrate in T-11..T; refit through T (A3).

    Returns (train <= T-12, inner <= T-24, selection rows, calibration rows, full <= T).
    Observed lag inputs can still be updated at each issuance (and monthly in H1).
    """
    if horizons != 12 or end - 24 <= first:
        raise ValueError("The independent annual design needs H=12 and training data before T-24")
    rows = TJ.direct_rows(Y, dates, np.arange(first, end), range(1, horizons + 1))
    rows["t"] = rows["s"] + rows["h"]
    full = rows[rows.t <= end].copy()
    train = rows[rows.t <= end - 12].copy()
    inner = rows[rows.t <= end - 24].copy()
    select = TJ.direct_rows(Y, dates, np.array([end - 24]), range(1, horizons + 1))
    calibrate = TJ.direct_rows(Y, dates, np.array([end - 12]), range(1, horizons + 1))
    if inner.empty or train.empty or full.empty:
        raise ValueError("Insufficient historical targets for independent model selection")
    return train, inner, select, calibrate, full


def nonzero_coefficients(model, name: str) -> float:
    """Number of non-zero coefficients of a fitted linear model (nan for trees)."""
    if name not in ("ridge", "lasso"):
        return float("nan")
    return float(np.sum(np.abs(model[-1].coef_) > 1e-12))


def interval_table(tab, draws, origin, method, kind, selected_model, level, seed, block, dates_meta):
    """Per-pair evidence; all aggregate interval metrics must be rebuilt from this table."""
    if not np.isfinite(draws).all() or draws.ndim != 2 or draws.shape[1] != len(tab):
        raise ValueError("Invalid predictive separation draws")
    out = tab[["origin", "a", "b", "selected", "D_W", "D_P"]].copy()
    out["protocol"], out["method"], out["kind"] = "MS", method, kind
    out["estimator"] = "predictive_mean_with_calibration_errors (amendment A1)"
    out["Dhat_P"] = draws.mean(axis=0)
    out["lower"], out["upper"] = np.quantile(draws, [(1-level)/2, 1-(1-level)/2], axis=0)
    out["covered"] = out.D_P.between(out.lower, out.upper)
    out["width"] = out.upper-out.lower
    out["level"], out["draws"], out["seed"], out["block_months"] = level, len(draws), seed, block
    out["inner_validation_choice"] = method == selected_model
    for key, value in dates_meta.items(): out[key] = value
    return out


def separation_rows(tab: pd.DataFrame, Dhat: np.ndarray, origin: str, protocol: str, method: str, kind: str,
                    estimator: str = "rms_of_point_forecasts") -> list[dict]:
    out = []
    for subset, m in (("selected", tab["selected"].to_numpy()), ("all", np.ones(len(tab), bool))):
        e = Dhat[m] - tab["D_P"].to_numpy()[m]
        pred_dD = Dhat[m] - tab["D_W"].to_numpy()[m]
        rho = (float(spearmanr(pred_dD, tab["dD"].to_numpy()[m])[0])
               if np.nanstd(pred_dD) > 0 else float("nan"))
        out.append({"origin": origin, "protocol": protocol, "method": method, "kind": kind, "estimator": estimator,
                    "pairs": subset,
                    "n_pairs": int(m.sum()), "mae_DP": float(np.abs(e).mean()), "bias_DP": float(e.mean()),
                    "spearman_pred_vs_obs_dD": rho})
    return out


def main(ctx) -> None:
    dv = C.DIVERGENCE
    ds, fc = dv["design"], dv["forecast"]
    if fc.get("fit_policy") != "refit_at_origin_A3":
        raise ValueError("This revision expects fit_policy=refit_at_origin_A3 (A2 is computed as a sensitivity)")
    primary_policy = "refit_at_origin_A3"
    p = int(ds["post_months"])
    H = int(fc["horizons"])
    level = float(fc["interval_level"])
    n_draws = int(C.budget(fc["interval_draws"]))
    series = pd.read_parquet(C.STEPS / "18_trajectory_panel/series.parquet")
    Yw = TJ.wide(series)
    regs = list(Yw.columns)
    n_dep = len(regs)
    Y = Yw.to_numpy()
    dates = Yw.index
    pairs = pd.read_csv(C.STEPS / "19_similarity_divergence/pairs_all.csv")
    refp = pd.read_csv(C.STEPS / "20_divergence_reference/reference_pairs.csv")
    s_first = int(np.flatnonzero(dates == pd.Timestamp(fc["train_first_origin"] + "-01"))[0])
    rng = np.random.default_rng(C.SEED)

    with ctx.step("FD-02 leakage"):
        ok = True
        for s in (s_first, len(dates) // 2, len(dates) - 13):
            a = TJ.direct_rows(Y, dates, np.array([s]), range(1, H + 1), target=False)
            Yp = Y.copy()
            Yp[s + 1:] = rng.normal(size=Yp[s + 1:].shape) * 10
            b = TJ.direct_rows(Yp, dates, np.array([s]), range(1, H + 1), target=False)
            ok &= bool(np.allclose(a[TJ.FEATURES + ["base", "last", "seas"]].to_numpy(),
                                   b[TJ.FEATURES + ["base", "last", "seas"]].to_numpy()))
        ctx.check("FD-02", "features unchanged when every month after the forecast origin is altered", ok)

    out = {pol: {k: [] for k in ("fc_rows", "mon", "sep", "cov", "pair_out", "predictive_pairs", "block_sensitivity")}
           for pol in POLICIES}
    hyp, shp_f, shp_p, calibration_rows, selection_audit, shap_rows = [], [], [], [], [], []
    for origin in ds["origins"]:
        iT = int(np.flatnonzero(dates == pd.Timestamp(origin + "-01"))[0])
        tab = pairs[pairs["origin"] == origin].reset_index(drop=True)
        with ctx.step(f"{origin} data"):
            train, inner_train, val, calibration, full = temporal_split(Y, dates, s_first, iT, H)
            ms = TJ.direct_rows(Y, dates, np.array([iT]), range(1, H + 1))
            h1 = TJ.direct_rows(Y, dates, np.arange(iT, iT + p), [1])
            ctx.check(f"FD-03-{origin}", "selection before calibration before evaluation; calibration model fitted "
                      "through T-12, final model through T (A3)",
                      int(train["t"].max()) <= iT-12 and int(inner_train["t"].max()) <= iT-24 and
                      int(full["t"].max()) <= iT and
                      int((val["s"]+val["h"]).max()) < int((calibration["s"]+calibration["h"]).min()) and
                      int((calibration["s"]+calibration["h"]).max()) < int((ms["s"]+ms["h"]).min()),
                      f"calibration fit to {dates[int(train['t'].max())]:%Y-%m} ({len(train)} rows), "
                      f"final fit to {dates[int(full['t'].max())]:%Y-%m} ({len(full)} rows)")
            ctx.check(f"FD-04-{origin}", "H1 features from months <= t-1",
                      bool(((h1["s"] + 1) == (h1["s"] + h1["h"])).all() and h1["s"].max() == iT + p - 1))
        obs_ms = paths(ms, ms["y"].to_numpy(), n_dep)
        obs_h1 = paths(h1, h1["y"].to_numpy(), n_dep)
        preds = {pol: {"MS": {}, "H1": {}} for pol in POLICIES}
        best, best_mae, final_models, cal = None, np.inf, {}, {}
        for name in fc["models"]:
            with ctx.step(f"{origin} {name}"):
                scores = []
                for params in grid(name):
                    _, pv = fit_predict(name, params, inner_train, val)
                    scores.append((float(np.abs(pv - val["y"].to_numpy()).mean()), params, pv))
                vmae, params, pv = min(scores, key=lambda r: r[0])
                model_cal = make(name, params)
                model_cal.fit(train[TJ.FEATURES].to_numpy(), (train["y"] - train["base"]).to_numpy())
                pc = calibration["base"].to_numpy() + model_cal.predict(calibration[TJ.FEATURES].to_numpy())
                cal[name] = paths(calibration, calibration["y"].to_numpy() - pc, n_dep)
                model_final = make(name, params)
                model_final.fit(full[TJ.FEATURES].to_numpy(), (full["y"] - full["base"]).to_numpy())
                for pol, mdl in (("refit_at_origin_A3", model_final), ("frozen_before_calibration_A2", model_cal)):
                    preds[pol]["MS"][name] = ms["base"].to_numpy() + mdl.predict(ms[TJ.FEATURES].to_numpy())
                    preds[pol]["H1"][name] = h1["base"].to_numpy() + mdl.predict(h1[TJ.FEATURES].to_numpy())
                final_models[name] = model_final
                hyp.append({"origin": origin, "method": name, "params": str(params), "inner_val_mae_y": vmae,
                            "nonzero_coefficients_final": nonzero_coefficients(model_final, name),
                            "features": len(TJ.FEATURES)})
                if vmae < best_mae:
                    best, best_mae = name, vmae
        for b in fc["baselines"]:
            for pol in POLICIES:
                preds[pol]["MS"][b] = TJ.baseline_pred(ms, b)
                preds[pol]["H1"][b] = TJ.baseline_pred(h1, b)
            cal[b] = paths(calibration, calibration["y"].to_numpy() - TJ.baseline_pred(calibration, b), n_dep)
        meta = {"selection_start": str(dates[iT-23].date()), "selection_end": str(dates[iT-12].date()),
                "inner_fit_end": str(dates[iT-24].date()), "calibration_fit_end": str(dates[iT-12].date()),
                "calibration_start": str(dates[iT-11].date()), "calibration_end": str(dates[iT].date()),
                "final_fit_end": str(dates[iT].date()),
                "evaluation_start": str(dates[iT+1].date()), "evaluation_end": str(dates[iT+H].date())}
        collapsed = nonzero_coefficients(final_models[best], best) == 0
        selection_audit.append({"origin": origin, "chosen_model": best, "selection_metric": "monthly_MAE_log1p_rate",
                                "chosen_model_collapsed_to_12m_mean": bool(collapsed), **meta,
                                "fit_policy": primary_policy})
        if collapsed:
            ctx.note(f"{origin}: the selected {best} has no non-zero coefficient: its forecast is the 12-month mean "
                     "plus a constant (selection preferred the null model)")
        for method, E in cal.items():
            calibration_rows.append(pd.DataFrame({"origin": origin, "method": method,
                "DATE": np.repeat(dates[iT-11:iT+1], n_dep), "h": np.repeat(np.arange(1,H+1), n_dep),
                "REGION": np.tile(regs,H), "residual": E.ravel(), **meta}))
        for pol in POLICIES:
            pm = dict(meta, fit_policy=pol)
            o = out[pol]
            pr_all = preds[pol]
            ctx.check(f"FD-01-{origin}-{pol[-2:]}", "every method scored on the same department-months",
                      all(len(v) == len(ms) for v in pr_all["MS"].values()) and all(len(v) == len(h1) for v in pr_all["H1"].values())
                      and len(ms) == n_dep * H and len(h1) == n_dep * p, f"MS {len(ms)} rows, H1 {len(h1)} rows")
            for protocol, rows, obs in (("MS", ms, obs_ms), ("H1", h1, obs_h1)):
                yt = rows["y"].to_numpy()
                for method, pr in pr_all[protocol].items():
                    kind = "learner" if method in fc["models"] else "reference rule"
                    o["mon"].append({"origin": origin, "protocol": protocol, "method": method, "kind": kind, "n": len(yt),
                                     "mae_y": float(np.abs(pr - yt).mean()),
                                     "mae_rate": float(np.abs(np.expm1(pr) - np.expm1(yt)).mean()),
                                     "bias_y": float((pr - yt).mean()), "fit_policy": pol})
                    tgt_dates = dates[(rows["s"] + rows["h"]).to_numpy()]
                    o["fc_rows"].append(pd.DataFrame({"origin": origin, "protocol": protocol, "method": method,
                                                      "REGION": [regs[d] for d in rows["dep"]], "DATE": tgt_dates,
                                                      "h": rows["h"].to_numpy(), "y_true": yt, "y_pred": pr,
                                                      "final_fit_end": pm["final_fit_end"] if pol == primary_policy
                                                      else pm["calibration_fit_end"], "fit_policy": pol}))
                    Dhat = TJ.pair_rms(paths(rows, pr, n_dep))
                    o["sep"] += separation_rows(tab, Dhat, origin, protocol, method, kind)
                    o["pair_out"].append(pd.DataFrame({"origin": origin, "protocol": protocol, "method": method,
                                                       "a": tab["a"], "b": tab["b"], "selected": tab["selected"],
                                                       "D_W": tab["D_W"], "D_P": tab["D_P"], "Dhat_P": Dhat,
                                                       "fit_policy": pol}))
                if pol == primary_policy:
                    ok_obs = np.allclose(TJ.pair_rms(obs), tab["D_P"].to_numpy())
                    ctx.check(f"FD-06-{origin}-{protocol}", "observed separation from the scored rows equals D_P of stage 19", ok_obs)
            for protocol in ("MS", "H1"):
                o["sep"] += separation_rows(tab, tab["D_W"].to_numpy(), origin, protocol, "stable_distance",
                                            "separation reference", "direct")
            for variant, tag in (("R1_stable_levels", "reference_R1_expectation"), ("R2_continued_trends", "reference_R2_expectation")):
                rp = refp[(refp["origin"] == origin) & (refp["variant"] == variant)].set_index(["a", "b"])
                Dhat = rp.loc[list(zip(tab["a"], tab["b"])), "ref_mean_DP"].to_numpy()
                for protocol in ("MS", "H1"):
                    o["sep"] += separation_rows(tab, Dhat, origin, protocol, tag,
                                                "separation reference" if tag.endswith("R1_expectation") else
                                                "separation reference (secondary)", "direct")
            with ctx.step(f"{origin} predictive separation and intervals ({pol})"):
                # Amendment A1 (DIVERGENCE_PROTOCOL.md section 11): the RMS of two point forecasts omits the
                # month-to-month variation of the gap, so it is biased low; the predictive mean of D_P adds the
                # method's own calibration errors (joint draws, all departments together) before taking the RMS.
                for method in pr_all["MS"]:
                    E = cal[method]
                    path = paths(ms, pr_all["MS"][method], n_dep)
                    kind = "learner" if method in fc["models"] else "reference rule"
                    primary_block = int(fc["interval_block_months"])
                    blocks = ([primary_block] + list(fc["interval_block_sensitivity"]) if pol == primary_policy
                              else [primary_block])
                    for block in dict.fromkeys(blocks):
                        seed = TJ.seed_for(C.SEED, "interval_A2", origin, method, block)
                        interval_rng = np.random.default_rng(seed)
                        draws = np.empty((n_draws, len(tab)))
                        for k in range(n_draws):
                            idx = TJ._blocks(E.shape[0], H, block, interval_rng)
                            draws[k] = TJ.pair_rms(path + E[idx])
                        pt = interval_table(tab, draws, origin, method, kind, best, level, seed, block, pm)
                        pt["role"] = "primary" if block == primary_block else "block_sensitivity"
                        o["predictive_pairs"].append(pt)
                        for subset, mask in (("selected", pt.selected), ("all", np.ones(len(pt), bool))):
                            z = pt.loc[mask]
                            o["block_sensitivity"].append({"origin": origin, "method": method, "pairs": subset,
                                "role": pt.role.iloc[0], "block_months": block, "level": level,
                                "coverage": float(z.covered.mean()), "mean_width": float(z.width.mean()),
                                "mae_DP": float((z.Dhat_P-z.D_P).abs().mean()), "n_pairs": len(z),
                                "inner_validation_choice": method == best, "fit_policy": pol})
                        if block == primary_block:
                            primary = pt
                    # Use the primary block estimator (not the last sensitivity draw).
                    o["sep"] += separation_rows(tab, primary.Dhat_P.to_numpy(), origin, "MS", method, kind,
                                                "predictive_mean_with_calibration_errors (amendment A1)")
                    for subset, m in (("selected", tab["selected"].to_numpy()), ("all", np.ones(len(tab), bool))):
                        o["cov"].append({"origin": origin, "method": method, "kind": kind,
                                         "inner_validation_choice": method == best, "pairs": subset, "level": level,
                                         "coverage": float(primary.loc[m, "covered"].mean()),
                                         "mean_width": float(primary.loc[m, "width"].mean()), "n_pairs": int(m.sum()),
                                         "draws": n_draws, "block_months": primary_block,
                                         "calibration_status": "empirical_exploratory_no_coverage_guarantee",
                                         "fit_policy": pol})
        pr_primary = preds[primary_policy]
        models = final_models
        if origin == fc["explain_origin"]:
            with ctx.step(f"{origin} attributions ({best})"):
                X = ms[TJ.FEATURES].to_numpy()
                phi, expected_value = attributions(models[best], best, X)
                pred = pr_primary["MS"][best]
                reconstructed = ms["base"].to_numpy() + expected_value + phi.sum(axis=1)
                row_error = float(np.max(np.abs(pred-reconstructed)))
                ctx.check("FD-05-row", "SHAP sums against independently obtained model expected value", row_error < 1e-5,
                          f"max error {row_error:.2e}")
                # Prefix contribution names: feature "h" must not be overwritten
                # by the metadata horizon column saved below.
                sr = pd.DataFrame(phi, columns=[f"shap_{f}" for f in TJ.FEATURES])
                sr["origin"], sr["method"] = origin, best
                sr["REGION"] = [regs[d] for d in ms["dep"]]
                sr["h"] = ms["h"].to_numpy()
                sr["DATE"] = dates[(ms["s"]+ms["h"]).to_numpy()]
                sr["expected_value"], sr["base"], sr["prediction"] = expected_value, ms["base"].to_numpy(), pred
                shap_rows.append(sr)
                for j, f in enumerate(TJ.FEATURES):
                    shp_f.append({"origin": origin, "method": best, "feature": f, "label": FEATURE_LABELS[f],
                                  "mean_abs": float(np.abs(phi[:, j]).mean()), "mean": float(phi[:, j].mean())})
                dep_of = {r: k for k, r in enumerate(regs)}
                byd = {d: ms["dep"].to_numpy() == d for d in range(n_dep)}
                worst = 0.0
                for r in tab[tab["selected"]].itertuples():
                    ia, ib = byd[dep_of[r.a]], byd[dep_of[r.b]]
                    comp = {"Last 12-month mean gap": float(ms["base"].to_numpy()[ia].mean() - ms["base"].to_numpy()[ib].mean())}
                    for j, f in enumerate(TJ.FEATURES):
                        comp[FEATURE_LABELS[f]] = float(phi[ia, j].mean() - phi[ib, j].mean())
                    total = float(pred[ia].mean() - pred[ib].mean())
                    worst = max(worst, abs(sum(comp.values()) - total))
                    for k, v in comp.items():
                        shp_p.append({"origin": origin, "method": best, "a": r.a, "b": r.b, "component": k, "value": v,
                                      "predicted_mean_gap": total, "observed_mean_gap": float(r.L_P)})
                ctx.check("FD-05", "pair attribution adds up to the predicted mean gap", worst < 1e-4, f"max error {worst:.1e}")
        ctx.note(f"{origin}: learner selected by the inner validation = {best}")
    P_, S_ = out[primary_policy], out["frozen_before_calibration_A2"]
    ctx.save_table(pd.concat(P_["fc_rows"], ignore_index=True), "forecasts.parquet",
                   "every forecast (MS, H1) of every method; final models refitted through the origin (A3)")
    M = pd.DataFrame(P_["mon"])
    ctx.save_table(M, "monthly_metrics.csv", "MAE of y and of the monthly rate per origin, protocol and method (A3)")
    SEP = pd.DataFrame(P_["sep"])
    ctx.save_table(SEP, "separation_metrics.csv", "error of the predicted separation D_P (selected and all pairs) and "
                   "ranking of predicted vs observed dD; descriptive (3 overlapping origins); A3")
    ctx.save_table(pd.concat(P_["pair_out"], ignore_index=True), "pair_forecasts.csv", "predicted and observed D_P per pair (A3)")
    ctx.save_table(pd.DataFrame(P_["cov"]), "interval_coverage.csv", "coverage and width of the 90 % intervals of D_P "
                   "(joint block draws of calibration errors of the T-12 fit); A3 point paths")
    ctx.save_table(pd.DataFrame(hyp), "hyperparameters.csv", "hyperparameters chosen in T-23..T-12; T-11..T reserved for "
                   "calibration; non-zero coefficients of the final linear fits")
    PP = pd.concat(P_["predictive_pairs"], ignore_index=True)
    ctx.save_table(PP, "pair_predictive_intervals.csv", "A1 and predictive interval per pair, primary and block "
                   "sensitivity; all chronology and seeds (A3)")
    ctx.save_table(pd.concat(calibration_rows, ignore_index=True), "calibration_residuals.parquet",
                   "independent calibration year; model fitted through T-12; residual matrix by horizon and region")
    ctx.save_table(pd.DataFrame(selection_audit), "selection_audit.csv", "selection, calibration fit, calibration, final "
                   "fit and test dates; whether the chosen learner collapsed to the 12-month mean")
    ctx.save_table(pd.concat(shap_rows, ignore_index=True), "shap_values.parquet", "per-row contributions with independently obtained expected value and predictions")
    ctx.save_table(pd.DataFrame(P_["block_sensitivity"]), "interval_block_sensitivity.csv", "coverage, width and A1 MAE for predeclared block lengths; no data-driven block selection")
    # A2 sensitivity: same selection and calibration, point forecasts from the frozen T-12 fit
    ctx.save_table(pd.DataFrame(S_["mon"]), "a2_sensitivity_monthly_metrics.csv",
                   "monthly MAE with the T-12 fit frozen for the test year (A2 sensitivity)")
    ctx.save_table(pd.DataFrame(S_["sep"]), "a2_sensitivity_separation.csv", "separation errors under A2 (sensitivity)")
    ctx.save_table(pd.DataFrame(S_["cov"]), "a2_sensitivity_coverage.csv", "interval coverage under A2 (sensitivity)")
    max_error = 0.0
    for r in pd.DataFrame(P_["cov"]).itertuples():
        q = PP[(PP.origin==r.origin)&(PP.method==r.method)&(PP.role=="primary")]
        if r.pairs == "selected":
            q = q[q.selected]
        score = SEP[(SEP.origin==r.origin)&(SEP.protocol=="MS")&(SEP.method==r.method)&(SEP.pairs==r.pairs)
                    & SEP.estimator.str.startswith("predictive_mean")].iloc[0]
        max_error = max(max_error, abs(float(q.covered.mean())-r.coverage), abs(float(q.width.mean())-r.mean_width),
                        abs(float((q.Dhat_P-q.D_P).abs().mean())-score.mae_DP))
    ctx.check("FD-07", "A1 errors, widths and coverage reconstruct from per-pair export", max_error < 1e-10,
              f"max error {max_error:.2e}")
    ctx.save_table(pd.DataFrame(shp_f), "shap_features.csv", "mean |attribution| per feature of the MS forecasts "
                   "(information used by the model, not causes)")
    ctx.save_table(pd.DataFrame(shp_p), "shap_pairs.csv", "decomposition of the predicted mean gap of each selected pair")
    src = "steps/21_divergence_forecast/separation_metrics.csv"
    ms_sel = SEP[(SEP["protocol"] == "MS") & (SEP["pairs"] == "selected")
                 & SEP["estimator"].isin(["rms_of_point_forecasts", "direct"])]
    piv = ms_sel.pivot(index="origin", columns="method", values="mae_DP")
    learners = [m for m in fc["models"] if m in piv.columns]
    refs = [m for m in piv.columns if m not in learners]
    wins = int((piv[learners].min(axis=1) < piv[refs].min(axis=1)).sum())
    ctx.result("origins_learner_beats_every_reference_MS_selected", wins, "origins",
               "origins (of 3) where the best learner's MAE of D_P (selected pairs, MS) is below every reference's", src)
    am = SEP[(SEP["protocol"] == "MS") & (SEP["pairs"] == "selected")
             & (SEP["estimator"] != "rms_of_point_forecasts")]
    piv2 = am.pivot_table(index="origin", columns="method", values="mae_DP", aggfunc="first")
    learn2 = [m for m in fc["models"] if m in piv2.columns]
    ref2 = [m for m in piv2.columns if m not in learn2]
    ctx.result("origins_learner_beats_every_reference_MS_selected_A1",
               int((piv2[learn2].min(axis=1) < piv2[ref2].min(axis=1)).sum()), "origins",
               "same count with the predictive-mean separation of amendment A1", src)
    A2M = pd.DataFrame(S_["mon"])
    for pol_tag, mm_ in (("A3", M), ("A2", A2M)):
        msm = mm_[mm_["protocol"] == "MS"].pivot(index="origin", columns="method", values="mae_y")
        chosen = pd.DataFrame(selection_audit).set_index("origin")["chosen_model"]
        refs_m = [b for b in fc["baselines"] if b in msm.columns]
        wins_m = int(sum(msm.loc[o, chosen[o]] < msm.loc[o, refs_m].min() for o in msm.index))
        ctx.result(f"origins_chosen_learner_beats_every_rule_monthly_MS_{pol_tag}", wins_m, "origins",
                   f"origins where the learner chosen before evaluation has lower monthly MAE (MS) than every "
                   f"reference rule; fit policy {pol_tag}", "steps/21_divergence_forecast/monthly_metrics.csv")
    ctx.result("origins_chosen_learner_collapsed", int(sum(r["chosen_model_collapsed_to_12m_mean"] for r in selection_audit)),
               "origins", "origins where the selected learner has no non-zero coefficient (12-month mean + constant)",
               "steps/21_divergence_forecast/selection_audit.csv")
    for o, r in piv.iterrows():
        ctx.result(f"mae_DP_selected_MS_{o}_best_learner", round(float(r[learners].min()), 4), "log1p-rate units",
                   f"lowest learner MAE of D_P, selected pairs, MS, origin {o}", src)
        ctx.result(f"mae_DP_selected_MS_{o}_stable_distance", round(float(r["stable_distance"]), 4), "log1p-rate units",
                   f"stable-distance MAE of D_P, selected pairs, origin {o}", src)


if __name__ == "__main__":
    raise SystemExit(run_stage("21_divergence_forecast", main, RESULTS_VERSION))

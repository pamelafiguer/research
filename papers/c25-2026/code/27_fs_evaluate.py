# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 27 · Predictive paths, reconciliation, proper scores and tests (FQ1, FQ2, FQ3, FQ5).

For every evaluation origin s and method (stages 25 and, when available, 26):

1. Predictive paths: the point path plus residual paths of the same method at the
   `pool_paths` most recent origins whose 12 targets were all observed at s (FE-02),
   resampled in blocks of 3 horizons with all series together, 500 draws; the same
   random choices for every method at an origin (common random numbers). Amendment F1
   (after the first results): the same paths with each horizon's pool mean removed
   ("centred"), reported as a sensitivity only.
2. Reconciliation of every draw in counts: none (base), bottom-up, OLS, structural WLS
   and MinT-shrink (covariance of the one-month-ahead residuals of every earlier origin,
   shrunk towards its diagonal, as in the standard MinT estimator);
   negative cells are set to 0 and the hierarchy re-summed, so every reconciled draw is
   coherent and non-negative (FE-01).
3. Scores on the observed counts of s+1..s+12: absolute error of the median, CRPS,
   weighted interval score (11 central intervals + median), 80 % and 95 % coverage; the
   same scores for the 12-month total of every series.
4. Skill relative to the seasonal naive rule without reconciliation, by level and
   horizon; Diebold-Mariano tests at horizons 1 and 3 (Newey-West lag h-1, HLN
   correction) of the CRPS per origin, for the national series and for all series scaled
   by their 2021-2022 seasonal variation, with Holm's correction within each family.

v7 (amendments F3, F4, F7, declared before running): the combinations `ens_equal` and
`ens_select` are scored like any method; every method is tested against EACH simple rule
at horizons 1-3; each series' 12-month total also gets a split-conformal 80 % interval.

All evaluation targets (2024-01 to 2025-12) had been examined by earlier stages of this
project: the exercise is retrospective, not a test on unseen data (FE-04: no target after
the evaluation end; the prospective origin of March 2026 is never scored here).
"""

from __future__ import annotations

import importlib
import json

import _common as C
import _fsys as F
import _trajectory as TJ
import numpy as np
import pandas as pd
from _stage import run_stage
from scipy import stats

RESULTS_VERSION = 2
LEVELS = ["national", "type", "department", "bottom"]


def load_methods() -> tuple[dict, list[int], list[str], dict]:
    base = np.load(C.STEPS / "25_fs_base_forecasts/base_forecasts.npz")
    origins = [int(s) for s in base["origins"]]
    pred = {str(m): base[f"pred_{m}"] for m in base["methods"]}
    extra = {"glm_mu": base["glm_mu"], "glm_alpha": base["glm_alpha"]}
    status = json.loads((C.STEPS / "26_fs_foundation/foundation_status.json").read_text(encoding="utf-8"))
    found = []
    if status.get("available"):
        fz = np.load(C.STEPS / "26_fs_foundation/foundation_forecasts.npz")
        if [int(s) for s in fz["origins"]] != origins:
            raise ValueError("foundation origins differ from stage 25")
        for m in fz["methods"]:
            pred[str(m)] = fz[f"pred_{m}"]
            extra[f"q10_{m}"], extra[f"q90_{m}"] = fz[f"q10_{m}"], fz[f"q90_{m}"]
            found.append(str(m))
    return pred, origins, found, extra


def all_methods(h) -> tuple[dict, list[int], list[str], dict, pd.DataFrame]:
    """Every base and foundation method plus the two combinations of amendment F4."""
    pred, origins, found, extra = load_methods()
    e = C.FSYS["v7"]["ensembles"]
    eq, sel, choices = F.ensemble_paths(pred, origins, np.log1p(h.counts), np.array(h.level),
                                        int(e["select_window"]), int(e["select_min_origins"]))
    pred[e["equal_weight"]] = eq
    pred[e["select_by_horizon"]] = sel
    return pred, origins, found, extra, choices


def main(ctx) -> None:
    fs = C.FSYS
    ro, ev = fs["rolling"], fs["evaluation"]
    h = importlib.import_module("24_fs_hierarchy").load_hierarchy()
    counts = h.counts
    Ylog = np.log1p(counts)
    dates = h.dates
    plan = F.plan_origins(dates, ro, fs["aci"], C.MODE == "smoke")
    H = plan["H"]
    pred, origins, found, extra, choices = all_methods(h)
    pos = {s: k for k, s in enumerate(origins)}
    ev_end = int(np.flatnonzero(dates == pd.Timestamp(fs["hierarchy"]["evaluation_end"] + "-01"))[0])
    ctx.check("FE-04", "no evaluation target after the evaluation end (the prospective origin is not scored)",
              max(plan["eval"]) + H <= ev_end and max(plan["aci"]) + 1 <= ev_end,
              f"last target {dates[max(plan['eval']) + H]:%Y-%m}")
    methods = list(pred)
    recons = list(fs["reconciliation"])
    D = int(C.budget(ro["draws"]))
    block = int(ro["block_months"])
    levels = np.array(h.level)
    S = h.S
    ref = ev["reference_method"]
    scale = np.abs(counts[12:36] - counts[:24]).mean(axis=0)           # 2021-2022 seasonal variation (pre-evaluation)
    scale = np.where(scale > 0, scale, 1.0)
    ctx.check("FE-02", "every residual pool uses only paths whose targets precede the origin",
              all(max(p) + H <= s for s, p in plan["pools"].items()))
    rows, tots, neg_rec, lam_rec, cen_rows, cen_tots, fans, tconf = [], [], [], [], [], [], [], []
    upper = np.isin(levels, ["national", "type"])
    worst_coh = 0.0
    for s in plan["eval"]:
        y = counts[s + 1:s + H + 1]
        seed = TJ.seed_for(C.SEED, "fsys", s)
        one_step = [p for p in origins if p + 1 <= s]
        for m in methods:
            with ctx.step(f"{dates[s]:%Y-%m} {m}"):
                point = pred[m][pos[s]]
                pool = np.stack([Ylog[p + 1:p + H + 1] - pred[m][pos[p]] for p in plan["pools"][s]])
                resid1 = np.stack([counts[p + 1] - np.expm1(pred[m][pos[p]][0]) for p in one_step])
                samples = np.maximum(np.expm1(F.draw_paths(point, pool, D, block, np.random.default_rng(seed))), 0.0)
                # F7: split-conformal 80 % interval of the 12-month total from the pool origins
                lvl7 = float(fs["v7"]["totals_conformal"]["level"])
                tot_hat = np.expm1(point).sum(axis=0)
                sc = np.stack([np.abs(np.log1p(counts[p + 1:p + H + 1].sum(axis=0))
                                      - np.log1p(np.expm1(pred[m][pos[p]]).sum(axis=0))) for p in plan["pools"][s]])
                rad = np.array([F.conformal_radius(sc[:, j], 1 - lvl7) for j in range(h.n)])
                lo7 = np.expm1(np.log1p(tot_hat) - rad)
                hi7 = np.expm1(np.log1p(tot_hat) + rad)
                yt7 = y.sum(axis=0)
                tconf.append(pd.DataFrame({"origin": f"{dates[s]:%Y-%m}", "method": m, "series": h.names,
                                           "level": levels, "y": yt7, "lower": lo7, "upper": hi7,
                                           "covered": (yt7 >= lo7) & (yt7 <= hi7), "bounded": np.isfinite(rad)}))
                centred = np.maximum(np.expm1(F.draw_paths(point, pool - pool.mean(axis=0, keepdims=True), D, block,
                                                           np.random.default_rng(seed))), 0.0)
                for rc in recons:
                    if rc == "base":
                        G, info = None, {}
                    else:
                        G, info = F.reconciler(S, rc, resid1 if rc == "mint_shrink" else None)
                    rc_c, _ = F.reconcile_samples(centred, S, G)
                    clo80, chi80 = F.interval_samples(rc_c, 0.80)
                    clo95, chi95 = F.interval_samples(rc_c, 0.95)
                    cen_rows.append(pd.DataFrame({"method": m, "reconciliation": rc, "level": np.tile(levels, H),
                                                  "crps": F.crps_samples(rc_c, y).ravel(),
                                                  "cov80": ((y >= clo80) & (y <= chi80)).ravel(),
                                                  "cov95": ((y >= clo95) & (y <= chi95)).ravel()}))
                    ct = rc_c.sum(axis=1)
                    yt_ = y.sum(axis=0)
                    ctl80, cth80 = F.interval_samples(ct, 0.80)
                    ctl95, cth95 = F.interval_samples(ct, 0.95)
                    cen_tots.append(pd.DataFrame({"method": m, "reconciliation": rc, "level": levels,
                                                  "cov80": (yt_ >= ctl80) & (yt_ <= cth80),
                                                  "cov95": (yt_ >= ctl95) & (yt_ <= cth95)}))
                    rs, neg = F.reconcile_samples(samples, S, G)
                    if G is not None:
                        worst_coh = max(worst_coh, float(np.abs(rs - rs[..., -h.m:] @ S.T).max()))
                    neg_rec.append({"origin": f"{dates[s]:%Y-%m}", "method": m, "reconciliation": rc,
                                    "negative_bottom_share": neg})
                    if "lambda" in info:
                        lam_rec.append({"origin": f"{dates[s]:%Y-%m}", "method": m, "lambda": info["lambda"]})
                    med = np.median(rs, axis=0)
                    lo80, hi80 = F.interval_samples(rs, 0.80)
                    lo95, hi95 = F.interval_samples(rs, 0.95)
                    if rc in ("base", "mint_shrink"):
                        for j in np.flatnonzero(upper):
                            fans.append(pd.DataFrame({"origin": f"{dates[s]:%Y-%m}", "method": m, "reconciliation": rc,
                                                      "series": h.names[j], "DATE": dates[s + 1:s + H + 1],
                                                      "h": np.arange(1, H + 1), "y": y[:, j], "median": med[:, j],
                                                      "lo80": lo80[:, j], "hi80": hi80[:, j],
                                                      "lo95": lo95[:, j], "hi95": hi95[:, j]}))
                    rows.append(pd.DataFrame({
                        "origin": f"{dates[s]:%Y-%m}", "method": m, "reconciliation": rc,
                        "series": np.tile(h.names, H), "level": np.tile(levels, H),
                        "h": np.repeat(np.arange(1, H + 1), h.n), "y": y.ravel(),
                        "median": med.ravel(), "ae": np.abs(med - y).ravel(),
                        "crps": F.crps_samples(rs, y).ravel(), "wis": F.wis_samples(rs, y, ev["wis_alphas"]).ravel(),
                        "cov80": ((y >= lo80) & (y <= hi80)).ravel(), "cov95": ((y >= lo95) & (y <= hi95)).ravel(),
                        "width80": (hi80 - lo80).ravel(), "scale": np.tile(scale, H)}))
                    tot = rs.sum(axis=1)
                    yt = y.sum(axis=0)
                    tl80, th80 = F.interval_samples(tot, 0.80)
                    tl95, th95 = F.interval_samples(tot, 0.95)
                    tots.append(pd.DataFrame({
                        "origin": f"{dates[s]:%Y-%m}", "method": m, "reconciliation": rc, "series": h.names,
                        "level": levels, "y": yt, "median": np.median(tot, axis=0), "crps": F.crps_samples(tot, yt),
                        "lo80": tl80, "hi80": th80, "lo95": tl95, "hi95": th95,
                        "cov80": (yt >= tl80) & (yt <= th80), "cov95": (yt >= tl95) & (yt <= th95)}))
    R = pd.concat(rows, ignore_index=True)
    T = pd.concat(tots, ignore_index=True)
    ctx.check("FE-01", "every reconciled draw is coherent (aggregates equal the sum of their cells)", worst_coh < 1e-6,
              f"max deviation {worst_coh:.2e}")
    n_rows = R.groupby(["method", "reconciliation"]).size()
    ctx.check("FE-03", "every method and reconciliation scored on the same rows", n_rows.nunique() == 1,
              f"{int(n_rows.iloc[0])} rows each")
    # ------------------------------------------------------------------ summaries
    R["crps_scaled"] = R["crps"] / R["scale"]
    keys = ["method", "reconciliation", "level"]
    agg = R.groupby(keys).agg(n=("crps", "size"), mae=("ae", "mean"), crps=("crps", "mean"), wis=("wis", "mean"),
                              crps_scaled=("crps_scaled", "mean"), cov80=("cov80", "mean"), cov95=("cov95", "mean"),
                              width80=("width80", "mean")).reset_index()
    refrow = agg[(agg["method"] == ref) & (agg["reconciliation"] == "base")].set_index("level")
    agg["crps_skill_vs_ref"] = 1 - agg["crps"] / agg["level"].map(refrow["crps"])
    agg["mae_skill_vs_ref"] = 1 - agg["mae"] / agg["level"].map(refrow["mae"])
    agg["wis_skill_vs_ref"] = 1 - agg["wis"] / agg["level"].map(refrow["wis"])
    allv = R.groupby(["method", "reconciliation"]).agg(crps_scaled=("crps_scaled", "mean"), mae=("ae", "mean"),
                                                         cov80=("cov80", "mean"), cov95=("cov95", "mean")).reset_index()
    allv["level"] = "all (scaled)"
    rsc = allv[(allv["method"] == ref) & (allv["reconciliation"] == "base")]["crps_scaled"].iloc[0]
    allv["crps_skill_vs_ref"] = 1 - allv["crps_scaled"] / rsc
    byh = R.groupby(keys + ["h"]).agg(crps=("crps", "mean"), cov80=("cov80", "mean"), cov95=("cov95", "mean")).reset_index()
    rh = (byh[(byh["method"] == ref) & (byh["reconciliation"] == "base")][["level", "h", "crps"]]
          .rename(columns={"crps": "crps_ref"}))
    byh = byh.merge(rh, on=["level", "h"], how="left")
    byh["crps_skill_vs_ref"] = 1 - byh["crps"] / byh["crps_ref"]
    T["ape"] = (T["median"] - T["y"]).abs() / T["y"].where(T["y"] > 0)
    tot_agg = T.groupby(keys).agg(n=("crps", "size"), crps=("crps", "mean"), cov80=("cov80", "mean"),
                                  cov95=("cov95", "mean"), ape=("ape", "mean")).reset_index()
    trf = tot_agg[(tot_agg["method"] == ref) & (tot_agg["reconciliation"] == "base")].set_index("level")["crps"]
    tot_agg["crps_skill_vs_ref"] = 1 - tot_agg["crps"] / tot_agg["level"].map(trf)
    # ------------------------------------------------------------------ native marginal intervals (secondary)
    nat = []
    for s in plan["eval"]:
        y = counts[s + 1:s + H + 1]
        k = pos[s]
        if "count_glm" in pred:
            mu, a = extra["glm_mu"][k], extra["glm_alpha"][k]
            nb = 1.0 / a[:, None]
            p = nb / (nb + np.maximum(mu, 1e-12))
            q = {lv: stats.nbinom.ppf(lv, nb, p) for lv in (0.025, 0.1, 0.9, 0.975)}
            nat.append(pd.DataFrame({"method": "count_glm (negative binomial)", "level": np.tile(levels, H),
                                     "cov80": ((y >= q[0.1]) & (y <= q[0.9])).ravel(),
                                     "cov95": ((y >= q[0.025]) & (y <= q[0.975])).ravel()}))
        for m in found:
            q10, q90 = extra[f"q10_{m}"][k], extra[f"q90_{m}"][k]
            nat.append(pd.DataFrame({"method": f"{m} (native quantiles)", "level": np.tile(levels, H),
                                     "cov80": ((y >= q10) & (y <= q90)).ravel(), "cov95": np.nan}))
    NAT = (pd.concat(nat, ignore_index=True).groupby(["method", "level"]).agg(cov80=("cov80", "mean"),
           cov95=("cov95", "mean"), n=("cov80", "size")).reset_index()) if nat else pd.DataFrame()
    # ------------------------------------------------------------------ Diebold-Mariano
    dm = []
    for fam, sub, col in (("national", R[R["level"] == "national"], "crps"), ("all series scaled", R, "crps_scaled")):
        fam_rows = []
        for hh in ev["dm_horizons"]:
            per = sub[sub["h"] == hh].groupby(["method", "reconciliation", "origin"])[col].mean()
            r0 = per.loc[(ref, "base")]
            for (m, rc), v in per.groupby(level=[0, 1]):
                if (m, rc) == (ref, "base"):
                    continue
                d = v.droplevel([0, 1]).reindex(r0.index) - r0
                t = F.dm_test(d.to_numpy(), int(hh) - 1)
                fam_rows.append({"family": fam, "h": int(hh), "method": m, "reconciliation": rc,
                                 "reference": f"{ref} (base)", "origins": t["T"], "mean_loss_difference": t["mean_diff"],
                                 "relative_change": t["mean_diff"] / float(r0.mean()), "dm_stat": t["stat"], "p": t["p"]})
        adj = F.holm([r["p"] for r in fam_rows])
        for r, a_ in zip(fam_rows, adj, strict=True):
            r["p_holm"] = a_
            r["verdict"] = ("better than reference" if a_ < ev["holm_alpha"] and r["mean_loss_difference"] < 0 else
                            "worse than reference" if a_ < ev["holm_alpha"] and r["mean_loss_difference"] > 0 else
                            "not detected")
        dm += fam_rows
    DM = pd.DataFrame(dm)
    # F3: every method against EACH simple rule at horizons 1-3
    v3 = fs["v7"]["horizon_tests"]
    f3 = []
    for fam, sub, col in (("national", R[(R["level"] == "national") & (R["reconciliation"] == "base")], "crps"),
                          ("all series scaled", R[R["reconciliation"] == "base"], "crps_scaled")):
        fam_rows = []
        for hh in v3["horizons"]:
            per = sub[sub["h"] == hh].groupby(["method", "origin"])[col].mean()
            for rule in v3["references"]:
                r0 = per.loc[rule]
                for m in methods:
                    if m in v3["references"]:
                        continue
                    d = per.loc[m].reindex(r0.index) - r0
                    t = F.dm_test(d.to_numpy(), int(hh) - 1)
                    fam_rows.append({"family": fam, "h": int(hh), "method": m, "reference": rule, "origins": t["T"],
                                     "relative_change": t["mean_diff"] / float(r0.mean()), "dm_stat": t["stat"],
                                     "p": t["p"]})
        adj = F.holm([r["p"] for r in fam_rows])
        for r, a_ in zip(fam_rows, adj, strict=True):
            r["p_holm"] = a_
            r["better"] = bool(a_ < ev["holm_alpha"] and r["relative_change"] < 0)
            r["worse"] = bool(a_ < ev["holm_alpha"] and r["relative_change"] > 0)
        f3 += fam_rows
    F3 = pd.DataFrame(f3)
    beats = (F3.groupby(["family", "h", "method"]).agg(better_than_every_rule=("better", "all"),
                                                       worse_than_some_rule=("worse", "any"),
                                                       best_relative_change_vs_rules=("relative_change", "max"))
             .reset_index())
    base_med = R[(R["reconciliation"] == "base")]
    nat_med = base_med[base_med["level"] == "national"].set_index(["origin", "method", "h"])["median"]
    dep_sum = base_med[base_med["level"] == "department"].groupby(["origin", "method", "h"])["median"].sum()
    incoh = ((dep_sum - nat_med).abs() / nat_med).groupby(level="method").mean()
    # ------------------------------------------------------------------ save
    ctx.save_table(R.drop(columns=["scale"]).astype({"y": "float32", "median": "float32", "ae": "float32",
                                                     "crps": "float32", "wis": "float32", "width80": "float32",
                                                     "crps_scaled": "float32"}),
                   "scores_rows.parquet", "scores per origin, method, reconciliation, series and horizon")
    ctx.save_table(agg, "scores_by_level.csv", "MAE of the median, CRPS, WIS, coverage and skill vs the seasonal "
                   "naive rule (base) by level")
    ctx.save_table(allv, "scores_all_scaled.csv", "CRPS of all series scaled by their 2021-2022 seasonal variation")
    ctx.save_table(byh, "scores_by_horizon.csv", "CRPS, coverage and skill by level and horizon")
    ctx.save_table(T, "totals_12m.csv", "12-month totals per origin, method, reconciliation and series")
    ctx.save_table(pd.concat(fans, ignore_index=True), "fan_upper_levels.csv",
                   "median and 80/95 % ranges by horizon, national and type series, base and MinT-shrink")
    ctx.save_table(tot_agg, "totals_12m_by_level.csv", "CRPS, absolute percentage error and coverage of 12-month totals")
    ctx.save_table(DM, "dm_tests.csv", "Diebold-Mariano tests of the CRPS per origin at horizons 1 and 3, Holm within family")
    ctx.save_table(F3, "dm_vs_rules.csv", "F3: every method vs each simple rule, horizons 1-3, base forecasts, Holm within family")
    ctx.save_table(beats, "beats_every_rule.csv", "F3: methods that beat all three rules after Holm, per family and horizon "
                   "(best_relative_change_vs_rules = change vs the hardest rule)")
    TC = pd.concat(tconf, ignore_index=True)
    ctx.save_table(TC, "totals_conformal.csv", "F7: split-conformal 80 % intervals of 12-month totals, base forecasts")
    ctx.save_table(TC.groupby(["method", "level"]).agg(coverage=("covered", "mean"), bounded=("bounded", "mean"),
                                                       n=("covered", "size")).reset_index(),
                   "totals_conformal_by_level.csv", "F7: coverage of the 80 % conformal totals by method and level")
    ctx.save_table(choices.assign(origin=[f"{dates[s]:%Y-%m}" for s in choices["origin"]]), "ensemble_choices.csv",
                   "F4: method selected by ens_select per origin, horizon and level (only data before the origin)")
    CEN = pd.concat(cen_rows, ignore_index=True).groupby(keys).agg(crps=("crps", "mean"), cov80=("cov80", "mean"),
                                                                   cov95=("cov95", "mean")).reset_index()
    CEN = CEN.merge(pd.concat(cen_tots, ignore_index=True).groupby(keys).agg(
        total_cov80=("cov80", "mean"), total_cov95=("cov95", "mean")).reset_index(), on=keys)
    CEN["variant"] = "centred residual paths (amendment F1, sensitivity)"
    ctx.save_table(CEN, "scores_centred_paths.csv", "CRPS and coverage with centred residual paths (amendment F1)")
    if len(NAT):
        ctx.save_table(NAT, "native_intervals.csv", "coverage of the models' own marginal intervals (not coherent)")
    ctx.save_table(pd.DataFrame(neg_rec), "reconciliation_negatives.csv", "share of negative bottom draws set to 0")
    if lam_rec:
        ctx.save_table(pd.DataFrame(lam_rec), "mint_shrinkage.csv", "MinT shrinkage intensity per origin and method")
    ctx.save_json({"methods": methods, "foundation_methods": found, "reconciliations": recons, "draws": D,
                   "origins": [f"{dates[s]:%Y-%m}" for s in plan["eval"]], "pool_paths": plan["P"],
                   "block_months": block, "mint_covariance": "one-step residuals of every earlier origin",
                   "path_variants": fs["path_variants"],
                   "base_incoherence_dept_vs_national": incoh.round(5).to_dict()},
                  "evaluation_design.json", "design of this evaluation")
    # ------------------------------------------------------------------ headline results
    src = "steps/27_fs_evaluate/scores_by_level.csv"
    for lv in LEVELS:
        a = agg[agg["level"] == lv].sort_values("crps")
        b = a.iloc[0]
        ctx.result(f"best_crps_{lv}", f"{b['method']} + {b['reconciliation']}", "",
                   f"lowest mean CRPS at the {lv} level", src)
        ctx.result(f"best_crps_skill_{lv}", round(float(b["crps_skill_vs_ref"]), 4), "fraction",
                   f"CRPS skill of the best combination vs seasonal naive (base), {lv}", src)
    ctx.result("dm_better_than_reference", int((DM["verdict"] == "better than reference").sum()), "comparisons",
               "comparisons better than the seasonal naive rule after Holm", "steps/27_fs_evaluate/dm_tests.csv")
    for fam in beats["family"].unique():
        for hh in sorted(beats["h"].unique()):
            b = beats[(beats["family"] == fam) & (beats["h"] == hh) & beats["better_than_every_rule"]]
            ctx.result(f"beats_every_rule_{fam.replace(' ', '_')}_h{hh}", ", ".join(b["method"]) or "none", "",
                       f"methods better than all three rules after Holm ({fam}, h = {hh})",
                       "steps/27_fs_evaluate/beats_every_rule.csv")


if __name__ == "__main__":
    raise SystemExit(run_stage("27_fs_evaluate", main, RESULTS_VERSION))

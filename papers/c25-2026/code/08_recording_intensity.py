# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 08 · Counts vs rates priorities, ablation, control without NUM_REGISTROS, quantile vs K-Means lists.

Answers RQ1, RQ3 and part of RQ4. All comparisons are made on the test year
(2025) with models fitted on 2018-2023.

* Population (RQ1): K-Means with the same k is fitted on counts and on rates;
  for every year the two top-N priority lists are compared (entries, exits,
  Jaccard). Without the primary denominator this step writes one row saying
  that RQ1 is INCOMPLETE and why; nothing is substituted.
* Ablation (RQ3/RQ4): K-Means refitted without each feature in turn and
  without the temporal block (MES_SIN, MES_COS, YEAR): 2025 silhouette in the
  reduced space and ARI against the primary 2025 labels.
* Control without NUM_REGISTROS (RQ3): how much of the classification follows
  the number of district records (how the institution organises its entries).
* Transparent reference (observation 6): the yearly priority lists of K-Means
  against those of the quantile classification of stage 05.
* Priority-list bootstrap: 2025 cells resampled within department; frequency
  of each department in each list and distribution of the Jaccard overlap.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import _cluster as K
import _common as C
import _data as D
import _absence as A
from _progress import prog
from _stage import run_stage

RESULTS_VERSION = 4


def refit(tr: pd.DataFrame, ev: pd.DataFrame, cols: list[str], k: int, load: str = "LOAD"):
    Xtr, Xev = D.matrix(tr, cols), D.matrix(ev, cols)
    ltr, lev = K.fit_predict_kmeans(Xtr, Xev, k, tr[load].to_numpy())
    return ltr, lev, Xev


def yearly_lists(df: pd.DataFrame, high: np.ndarray, top_n: int, load: str = "LOAD") -> dict[int, list[str]]:
    out = {}
    for y in sorted(df["YEAR"].unique()):
        m = (df["YEAR"] == y).to_numpy()
        out[int(y)] = K.priority_list(df[m], high[m], top_n, load)
    return out


def main(ctx) -> None:
    fc = C.CONFIG["features"]
    top_n = int(C.CONFIG["validation"]["priority_top_n"])
    tr, v24, te = D.features_with_labels()
    allc = pd.concat([tr, v24, te], ignore_index=True)
    k = int(D.selection()["chosen"]["kmeans"]["k"])
    basis = D.basis()
    cols = D.feature_names()
    base_te, base_tr = te["kmeans"].to_numpy(), tr["kmeans"].to_numpy()
    src = "steps/08_recording_intensity/"

    with ctx.step("population: counts vs rates"):
        if not basis["rates_complete"]:
            msg = "RQ1 INCOMPLETE: the primary denominator is missing, so priorities cannot be compared between counts and rates"
            ctx.skip("POP-01", "counts vs rates priorities compared", msg)
            pc = pd.DataFrame([{"year": None, "REGION": None, "in_counts_list": None, "in_rates_list": None,
                                "status": "incomplete", "reason": msg}])
            ctx.result("population_jaccard_mean", None, "", "mean yearly Jaccard of counts vs rates lists", src + "population_comparison.csv",
                       status="incomplete")
        else:
            lists = {}
            for b in ("counts", "rates"):
                feats_b = D.feature_names(b)
                Xall = D.matrix(allc, feats_b)
                load_b = allc[fc["load"][b]].to_numpy()
                fit = (allc["SPLIT"] == "train").to_numpy()
                ltr, lall = K.fit_predict_kmeans(Xall[fit], Xall, k, load_b[fit])
                lists[b] = yearly_lists(allc, K.high_flag(lall), top_n, fc["load"][b])
            rows = []
            for y in lists["counts"]:
                a, b = set(lists["counts"][y]), set(lists["rates"][y])
                for reg in sorted(a | b):
                    rows.append({"year": y, "REGION": reg, "in_counts_list": reg in a, "in_rates_list": reg in b,
                                 "status": "both" if reg in a and reg in b else ("counts_only" if reg in a else "rates_only"),
                                 "jaccard_year": K.jaccard(a, b)})
            pc = pd.DataFrame(rows)
            jac = pc.groupby("year")["jaccard_year"].first()
            ctx.check("POP-01", "counts vs rates priorities compared", True, f"mean Jaccard {jac.mean():.3f}")
            ctx.result("population_jaccard_mean", float(jac.mean()), "", "mean yearly Jaccard of counts vs rates top-N lists",
                       src + "population_comparison.csv", by_year=jac.round(3).to_dict())
            moved = pc[(pc["year"] == C.CONFIG["split"]["test_year"]) & (pc["status"] != "both")]
            ctx.result("population_changes_test_year", {r.REGION: r.status for r in moved.itertuples()}, "",
                       "departments that enter or leave the 2025 list when population is considered", src + "population_comparison.csv")
        ctx.save_table(pc, "population_comparison.csv", "top-N priority lists per year on counts and on rates (RQ1)")

    with ctx.step("assumed-zero sensitivity"):
        sensitivity = A.clustering_sensitivity(D.load_states(), allc, k, basis["primary"], top_n)
        ctx.save_table(sensitivity, "absence_priority_sensitivity.csv",
                       "priority lists on observed cells versus inclusion of assumed zeros")
        ctx.result("absence_priority_jaccard_mean", float(sensitivity.groupby("year").jaccard_year.first().mean()),
                   "", "priority-list stability to inclusion of assumed zeros", src+"absence_priority_sensitivity.csv")

    with ctx.step("ablation"):
        configs = [("baseline", cols)] + [(f"without {c}", [x for x in cols if x != c]) for c in cols]
        configs.append(("without temporal block", [x for x in cols if x not in fc["temporal_block"]]))
        rows = []
        for i, (name, cs) in enumerate(configs, 1):
            ltr, lte, Xte = refit(tr, te, cs, k)
            rows.append({"configuration": name, "features": ",".join(cs), "silhouette_test": K.metrics(Xte, lte)["silhouette"],
                         "ari_test_vs_primary": K.ari(lte, base_te), "ari_fit_vs_primary": K.ari(ltr, base_tr),
                         "high_share_test_pct": 100 * float(K.high_flag(lte).mean())})
            prog("ablation", i, len(configs), name)
        abl = pd.DataFrame(rows)
        abl["basis"] = basis["primary"]
        ctx.save_table(abl, "ablation.csv", "K-Means without each feature and without the temporal block (2025)")
        a = abl.set_index("configuration")
        load_feature = cols[0]
        ctx.result("ablation_sil_without_load", float(a.loc[f"without {load_feature}", "silhouette_test"]), "",
                   f"2025 silhouette without {load_feature}", src + "ablation.csv")
        ctx.result("ablation_ari_without_records", float(a.loc[f"without {fc['records']}", "ari_test_vs_primary"]), "",
                   "2025 ARI vs primary without NUM_REGISTROS", src + "ablation.csv")
        ctx.result("ablation_most_disruptive", a.drop(index="baseline")["ari_test_vs_primary"].idxmin(), "",
                   "removal that changes the 2025 partition most", src + "ablation.csv")

    with ctx.step("control replicate"):
        cs = [x for x in cols if x != fc["records"]]
        ctr, cte, Xc = refit(tr, te, cs, k)
        hi_main, hi_ctrl = K.high_flag(base_te), K.high_flag(cte)
        list_main = K.priority_list(te, hi_main, top_n)
        list_ctrl = K.priority_list(te, hi_ctrl, top_n)
        sm, sc_ = np.bincount(base_te), np.bincount(cte)
        control = {"basis": basis["primary"], "features": cs, "ari_test": K.ari(cte, base_te), "ari_fit": K.ari(ctr, base_tr),
                   "reassigned_test_pct": 100 * float((hi_main != hi_ctrl).mean()),
                   "silhouette_test_main": K.metrics(D.matrix(te), base_te)["silhouette"],
                   "silhouette_test_control": K.metrics(Xc, cte)["silhouette"],
                   "imbalance_main": float(sm.max() / sm.min()), "imbalance_control": float(sc_.max() / sc_.min()),
                   "priority_main": list_main, "priority_control": list_ctrl,
                   "priority_jaccard": K.jaccard(list_main, list_ctrl)}
        ctx.save_json(control, "control_no_records.json", "control replicate without NUM_REGISTROS vs the primary model (2025)")
        ctx.result("control_ari", control["ari_test"], "", "2025 ARI, control without NUM_REGISTROS vs primary",
                   src + "control_no_records.json")
        ctx.result("control_priority_jaccard", control["priority_jaccard"], "", "Jaccard of the 2025 top-N lists, control vs primary",
                   src + "control_no_records.json", main=list_main, control=list_ctrl)
        ctx.result("priority_2025", list_main, "", f"2025 top-{top_n} departments (primary, basis {basis['primary']})",
                   src + "control_no_records.json")

    with ctx.step("quantile vs k-means"):
        if "quantile" in allc.columns:
            lk = yearly_lists(allc, allc["HIGH"].to_numpy(), top_n)
            lq = yearly_lists(allc, K.high_flag(allc["quantile"].to_numpy()), top_n)
            qrows = [{"year": y, "kmeans_list": "; ".join(lk[y]), "quantile_list": "; ".join(lq[y]),
                      "jaccard": K.jaccard(lk[y], lq[y]),
                      "ari_cells": K.ari(allc.loc[allc["YEAR"] == y, "kmeans"], allc.loc[allc["YEAR"] == y, "quantile"])}
                     for y in lk]
            qv = pd.DataFrame(qrows)
            ctx.result("quantile_vs_kmeans_jaccard_mean", float(qv["jaccard"].mean()), "",
                       "mean yearly Jaccard of K-Means vs quantile priority lists", src + "quantile_vs_kmeans.csv")
            ctx.result("quantile_vs_kmeans_ari_mean", float(qv["ari_cells"].mean()), "",
                       "mean yearly ARI between K-Means and quantile groups", src + "quantile_vs_kmeans.csv")
        else:
            qv = pd.DataFrame([{"year": None, "note": "quantile baseline disabled in config"}])
        ctx.save_table(qv, "quantile_vs_kmeans.csv", "yearly priority lists of K-Means and of the quantile classification")

    with ctx.step("priority bootstrap"):
        B = C.budget(C.CONFIG["validation"]["bootstrap"])
        rng = np.random.default_rng(C.SEED)
        groups = [np.flatnonzero((te["REGION"] == r).to_numpy()) for r in sorted(te["REGION"].unique())]
        freq_m, freq_c, jac = {}, {}, []
        for b in range(B):
            idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
            sub = te.iloc[idx]
            lm = K.priority_list(sub, hi_main[idx], top_n)
            lc = K.priority_list(sub, hi_ctrl[idx], top_n)
            for r in lm:
                freq_m[r] = freq_m.get(r, 0) + 1
            for r in lc:
                freq_c[r] = freq_c.get(r, 0) + 1
            jac.append(K.jaccard(lm, lc))
            prog("priority bootstrap", b + 1, B)
        regs = sorted(set(freq_m) | set(freq_c))
        ov = pd.DataFrame({"REGION": regs, "freq_primary": [freq_m.get(r, 0) / B for r in regs],
                           "freq_control": [freq_c.get(r, 0) / B for r in regs]})
        ov["in_primary_list"] = ov["REGION"].isin(list_main)
        ov["in_control_list"] = ov["REGION"].isin(list_ctrl)
        ov = ov.sort_values("freq_primary", ascending=False)
        ctx.save_table(ov, "priority_overlap.csv", f"bootstrap frequency of each department in the 2025 top-{top_n} lists")
        jac = np.asarray(jac)
        ctx.result("priority_jaccard_boot", float(jac.mean()), "", "bootstrap mean Jaccard, control vs primary list",
                   src + "priority_overlap.csv", ci=[float(np.percentile(jac, 2.5)), float(np.percentile(jac, 97.5))])
        ctx.result("priority_stable_90", ov[ov["freq_primary"] >= 0.9]["REGION"].tolist(), "",
                   "departments in the 2025 primary list in >= 90 % of replicates", src + "priority_overlap.csv")


if __name__ == "__main__":
    raise SystemExit(run_stage("08_recording_intensity", main, RESULTS_VERSION))

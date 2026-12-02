# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 07 · Annual refits, rolling window, composition drift, priority persistence, stress tests.

Answers RQ3 (does the stratification persist?).

* Annual models: K-Means refitted on each training year alone (same k, same
  training scaler) and compared by ARI with the primary labels of that year.
* Rolling window: for each test year 2021-2025 the scaler and K-Means are fitted
  on the three previous years and applied to the test year; reported are the
  test-year silhouette and the ARI against a refit on the test year itself.
* Composition: cells, active types and mean load inside and outside the high
  cluster per year, which separates real change from changes in the mix of
  recorded types (manuscript 3.7).
* Priority persistence: each year's top-N departments by share of cells in the
  high cluster, how many years each department appears, and two readings of
  "in the high group" (any cell vs. a majority of cells) because the
  manuscript uses the phrase for both.
* Stress tests T1-T4 (manuscript 2.6) on the primary K-Means: bootstrap
  resampling, 30 % uniform contamination, Gaussian noise of 0.3 SD, 5 %
  deletion + median imputation. Agreement is measured by ARI on the *real*
  training rows, so contamination cannot inflate the score.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import _cluster as K
import _common as C
import _data as D
from _progress import prog
from _stage import run_stage

RESULTS_VERSION = 4


def main(ctx) -> None:
    vc = C.CONFIG["validation"]
    cap = C.CONFIG["clustering"]["sample_cap"]
    rng = np.random.default_rng(C.SEED)
    tr, va, te = D.features_with_labels()
    allc = pd.concat([tr, va, te], ignore_index=True)
    Xall = D.matrix(allc)
    k = int(D.selection()["chosen"]["kmeans"]["k"])
    cols = D.feature_names()
    src = "steps/07_temporal_stability/"

    with ctx.step("annual models"):
        rows = []
        years = sorted(tr["YEAR"].unique())
        for i, y in enumerate(years, 1):
            m = (allc["YEAR"] == y).to_numpy()
            if m.sum() <= k:
                continue
            lab_y = K.order_by_rate(K.kmeans(Xall[m], k).labels_, allc.loc[m, "LOAD"].to_numpy())
            rows.append({"year": int(y), "cells": int(m.sum()), "ari_vs_primary": K.ari(lab_y, allc.loc[m, "kmeans"]),
                         "silhouette": K.metrics(Xall[m], lab_y)["silhouette"],
                         "high_share_pct_refit": 100 * float(K.high_flag(lab_y).mean())})
            prog("annual", i, len(years))
        annual = pd.DataFrame(rows)
        ctx.save_table(annual, "annual_models.csv", "K-Means refitted per training year vs the primary labels")
        ctx.result("annual_ari_mean", float(annual["ari_vs_primary"].mean()), "", "mean ARI of annual refits",
                   src + "annual_models.csv", min=float(annual["ari_vs_primary"].min()),
                   max=float(annual["ari_vs_primary"].max()))

    with ctx.step("rolling window"):
        rows = []
        for y in range(2021, C.CONFIG["split"]["test_year"] + 1):
            win = allc[(allc["YEAR"] >= y - 3) & (allc["YEAR"] <= y - 1)]
            test = allc[allc["YEAR"] == y]
            if len(win) <= k or len(test) <= k:
                continue
            mu, sd = win[cols].mean(), win[cols].std(ddof=0).replace(0, 1)
            Zw, Zt = ((win[cols] - mu) / sd).to_numpy(), ((test[cols] - mu) / sd).to_numpy()
            lw, lt = K.fit_predict_kmeans(Zw, Zt, k, win["LOAD"].to_numpy())
            self_fit = K.kmeans(Zt, k).labels_
            rows.append({"test_year": y, "window": f"{y - 3}-{y - 1}", "silhouette_test": K.metrics(Zt, lt)["silhouette"],
                         "ari_vs_refit_on_test_year": K.ari(lt, self_fit), "high_share_pct": 100 * float(K.high_flag(lt).mean())})
        roll = pd.DataFrame(rows)
        ctx.save_table(roll, "rolling_window.csv", "3-year rolling window: silhouette and consistency in the next year")

    with ctx.step("composition"):
        rows = []
        for y, g in allc.groupby("YEAR"):
            h = g["HIGH"] == 1
            rows.append({"year": int(y), "cells": len(g), "active_types": g["MODALIDAD"].nunique(),
                         "high_share_pct": 100 * float(h.mean()), "load_mean_high": float(g.loc[h, "LOAD"].mean()),
                         "load_mean_rest": float(g.loc[~h, "LOAD"].mean()),
                         "high_share_pct_fixed_types": np.nan})
        comp = pd.DataFrame(rows)
        types_all_years = set.intersection(*[set(g["MODALIDAD"]) for _, g in allc.groupby("YEAR")])
        for i, r in comp.iterrows():
            g_all = allc[allc["YEAR"] == r["year"]]
            g = g_all[g_all["MODALIDAD"].isin(types_all_years)]
            comp.loc[i, "high_share_pct_fixed_types"] = 100 * float(g["HIGH"].mean())
            comp.loc[i, "cases_all_types"] = float(g_all["TOTAL_CASOS"].sum())
            comp.loc[i, "cases_fixed_types"] = float(g["TOTAL_CASOS"].sum())
        # Observation example: when a type disappears the high share can rise with no rise in cases.
        comp["composition_effect_pp"] = comp["high_share_pct"] - comp["high_share_pct_fixed_types"]
        comp["fixed_types"] = ", ".join(sorted(types_all_years))
        ctx.save_table(comp, "composition_drift.csv", "per-year cells, active types, load inside/outside the high cluster, "
                       "high share and registered cases with all types and with only the types recorded every year")
        first, last = comp.iloc[0], comp[comp["year"] <= C.CONFIG["split"]["train_years"][1]].iloc[-1]
        ctx.result("high_share_first_year_pct", float(first["high_share_pct"]), "%", f"high-cluster share in {int(first['year'])}",
                   src + "composition_drift.csv")
        ctx.result("high_share_last_train_year_pct", float(last["high_share_pct"]), "%",
                   f"high-cluster share in {int(last['year'])}", src + "composition_drift.csv")
        ctx.result("high_share_drift_fixed_types_pp", float(last["high_share_pct_fixed_types"] - first["high_share_pct_fixed_types"]),
                   "pp", "change of the high-cluster share when only types present every year are kept", src + "composition_drift.csv")
        ctx.result("high_share_drift_all_types_pp", float(last["high_share_pct"] - first["high_share_pct"]), "pp",
                   "change of the high-cluster share with all types", src + "composition_drift.csv")
        ctx.result("cases_change_fixed_types_pct", float(100 * (last["cases_fixed_types"] / first["cases_fixed_types"] - 1)), "%",
                   f"change in registered cases of the types recorded every year, {int(first['year'])} to {int(last['year'])}",
                   src + "composition_drift.csv")

    with ctx.step("priority persistence"):
        top_n = int(vc["priority_top_n"])
        rows = []
        for y, g in allc.groupby("YEAR"):
            lst = K.priority_list(g, g["HIGH"].to_numpy(), top_n)
            share = g.groupby("REGION")["HIGH"].mean()
            for reg in sorted(allc["REGION"].unique()):
                s = float(share.get(reg, np.nan))
                rows.append({"year": int(y), "REGION": reg, "in_top_n": reg in lst, "high_share": s,
                             "any_cell_high": bool(s > 0) if s == s else False, "majority_high": bool(s > 0.5) if s == s else False})
        pr = pd.DataFrame(rows)
        ctx.save_table(pr, "priority_by_year.csv", f"per year: department share of cells in the high cluster and top-{top_n} membership")
        train_years = pr[pr["year"] <= C.CONFIG["split"]["train_years"][1]]
        ny = train_years["year"].nunique()
        per = train_years.groupby("REGION").agg(top=("in_top_n", "sum"), anyc=("any_cell_high", "sum"),
                                                 maj=("majority_high", "sum"))
        ctx.result("departments_top_n_every_year", int((per["top"] == ny).sum()), "departments",
                   f"departments in the top-{top_n} in all {ny} training years", src + "priority_by_year.csv")
        ctx.result("departments_any_cell_high_6plus", int((per["anyc"] >= ny - 1).sum()), "departments",
                   f"departments with >= 1 high cell in at least {ny - 1} of {ny} years", src + "priority_by_year.csv")
        ctx.result("departments_majority_high_6plus", int((per["maj"] >= ny - 1).sum()), "departments",
                   f"departments with a majority of high cells in at least {ny - 1} of {ny} years", src + "priority_by_year.csv")
        lists = [set(g.loc[g["in_top_n"], "REGION"]) for _, g in train_years.groupby("year")]
        jac = [K.jaccard(a, b) for a, b in zip(lists[:-1], lists[1:])]
        ctx.result("priority_jaccard_consecutive_mean", float(np.mean(jac)), "", "mean Jaccard of consecutive yearly top-N lists",
                   src + "priority_by_year.csv")

    with ctx.step("stress tests"):
        R = C.budget(vc["seeds"])
        Xtr = D.matrix(tr)
        ltr = tr["kmeans"].to_numpy()
        rate = tr["LOAD"].to_numpy()
        med = np.median(Xtr, axis=0)
        rows = []
        tests = ["T1_bootstrap", "T2_uniform_30pct", "T3_noise_0.3sd", "T4_drop5_median"]
        for t_i, test in enumerate(tests):
            for r in range(R):
                rr = np.random.default_rng(C.SEED + 100 * t_i + r)
                if test == "T1_bootstrap":
                    Xf = Xtr[rr.integers(0, len(Xtr), len(Xtr))]
                elif test == "T2_uniform_30pct":
                    n_add = int(vc["stress_contamination"] * len(Xtr))
                    Xf = np.vstack([Xtr, rr.uniform(Xtr.min(0), Xtr.max(0), size=(n_add, Xtr.shape[1]))])
                elif test == "T3_noise_0.3sd":
                    Xf = Xtr + rr.normal(0, vc["stress_noise_sd"], Xtr.shape)
                else:
                    Xf = Xtr.copy()
                    mask = rr.random(Xf.shape) < vc["stress_drop"]
                    Xf[mask] = np.take(med, np.nonzero(mask)[1])
                model = KMeans(n_clusters=k, n_init=4, random_state=C.SEED + r).fit(Xf)
                lab_real = model.predict(Xtr if test != "T3_noise_0.3sd" else Xf)
                lab_real = K.order_by_rate(lab_real, rate)
                sil_kw = {"sample_size": cap, "random_state": C.SEED} if len(Xf) > cap else {}
                rows.append({"test": test, "replicate": r, "ari_real_rows": K.ari(lab_real, ltr),
                             "silhouette_fit_set": float(silhouette_score(Xf, model.labels_, **sil_kw)),
                             "high_share_pct": 100 * float(K.high_flag(lab_real).mean())})
            prog("stress", t_i + 1, len(tests), test)
        st = pd.DataFrame(rows)
        ctx.save_table(st, "stress_tests.csv", "T1-T4 perturbations: ARI on the real training rows and silhouette of the fitted set")
        smin = st.groupby("test")["ari_real_rows"].mean()
        ctx.result("stress_min_mean_ari", float(smin.min()), "", "lowest mean ARI across T1-T4", src + "stress_tests.csv",
                   worst=str(smin.idxmin()))


if __name__ == "__main__":
    raise SystemExit(run_stage("07_temporal_stability", main, RESULTS_VERSION))

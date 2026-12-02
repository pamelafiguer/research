# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 05 · Five clustering families and a quantile classification, explicit rules, metrics on fit, validation and test years.

Answers RQ2. Each family is tuned on the fit years (2018-2023) by a rule
written in config.yaml, never by inspecting a table:

* K-Means      k in [kmin, kmax], maximum fit silhouette;
* GMM          k in [kmin, kmax] and covariance diag/full, minimum BIC; a
               minimum on the border of the grid is flagged;
* Ward         connectivity-constrained, k by maximum silhouette, later rows
               assigned by their nearest fit row;
* DBSCAN       eps x min_samples grid, maximum silhouette among settings with
               at least two clusters and noise below the configured cap;
* K-Prototypes numeric Z_ features + department and type, k at the knee of
               the cost curve (requires `kmodes`; skipped with a reason if absent);
* quantile     the transparent reference (observation 6): the same number of
               groups as K-Means, cut at the fit-year quantiles of LOAD.

Validation (2024) and test (2025) rows are labelled with the fitted models,
never refitted. Labels are ordered by mean LOAD (0 = lowest). Group sizes and
noise (excluded) shares are reported for every family and period. K-Means is
the primary model (pre-specified by the manuscript); the table also states
which family is best on each 2024 metric.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier, kneighbors_graph

import _cluster as K
import _common as C
import _data as D
from _progress import prog
from _stage import run_stage

RESULTS_VERSION = 4


def _range(key: str) -> list[int]:
    lo, hi = C.CONFIG["clustering"][key]
    if C.MODE == "smoke":
        hi = min(hi, lo + 4)
    return list(range(lo, hi + 1))


def main(ctx) -> None:
    cc = C.CONFIG["clustering"]
    cap = cc["sample_cap"]
    feats = D.load_features()
    tr, va, te = D.split(feats)
    ho = pd.concat([va, te], ignore_index=True)          # later rows: validation then test
    Xtr, Xho = D.matrix(tr), D.matrix(ho)
    load_tr = tr["LOAD"].to_numpy()
    basis = D.basis()
    search, labels, chosen = [], {}, {}
    ctx.note(f"basis: {basis['primary']} - {basis['note']}")

    with ctx.step("kmeans"):
        ks = _range("kmeans_k")
        for i, k in enumerate(ks, 1):
            m = K.kmeans(Xtr, k)
            met = K.metrics(Xtr, m.labels_)
            sizes = np.bincount(m.labels_)
            search.append({"algorithm": "kmeans", "k": k, "param": "", "inertia": float(m.inertia_),
                           **{f"train_{a}": met[a] for a in ("silhouette", "dbi", "ch")},
                           "imbalance": float(sizes.max() / sizes.min())})
            prog("kmeans", i, len(ks), f"k={k}")
        tab = pd.DataFrame([s for s in search if s["algorithm"] == "kmeans"])
        k_sil = int(tab.loc[tab["train_silhouette"].idxmax(), "k"])
        k_dbi = int(tab.loc[tab["train_dbi"].idxmin(), "k"])
        k_ch = int(tab.loc[tab["train_ch"].idxmax(), "k"])
        ctx.note(f"K-Means: silhouette -> k={k_sil}, DBI -> k={k_dbi}, CH -> k={k_ch}")
        ltr, lho = K.fit_predict_kmeans(Xtr, Xho, k_sil, load_tr)
        labels["kmeans"] = (ltr, lho)
        chosen["kmeans"] = {"k": k_sil, "criteria_agree": k_sil == k_dbi == k_ch,
                            "k_by_dbi": k_dbi, "k_by_ch": k_ch, "k_on_border": k_sil in (ks[0], ks[-1])}

    with ctx.step("quantile baseline"):
        if cc.get("quantile_baseline", True):
            cuts = np.quantile(load_tr, np.linspace(0, 1, k_sil + 1)[1:-1])
            labels["quantile"] = (np.digitize(load_tr, cuts), np.digitize(ho["LOAD"].to_numpy(), cuts))
            chosen["quantile"] = {"k": k_sil, "cuts_on": basis["load_column"], "cut_values": cuts.tolist(),
                                  "rule": "fit-year quantiles of LOAD, same number of groups as K-Means"}

    with ctx.step("gmm"):
        ks = _range("gmm_k")
        best, i = None, 0
        n_total = len(ks) * len(cc["gmm_covariance"])
        for cov in cc["gmm_covariance"]:
            for k in ks:
                i += 1
                try:
                    g = GaussianMixture(n_components=k, covariance_type=cov, init_params="kmeans",
                                        random_state=C.SEED, reg_covar=1e-5).fit(Xtr)
                    bic = float(g.bic(Xtr))
                except Exception as exc:  # noqa: BLE001 - a degenerate fit is recorded, not fatal
                    ctx.note(f"GMM {cov} k={k} failed: {exc}")
                    continue
                search.append({"algorithm": "gmm", "k": k, "param": cov, "bic": bic})
                if best is None or bic < best[0]:
                    best = (bic, k, cov, g)
                prog("gmm", i, n_total, f"{cov} k={k}")
        _, k_g, cov_g, g = best
        raw_tr = g.predict(Xtr)
        ltr = K.order_by_rate(raw_tr, load_tr)
        remap = {int(a): int(b) for a, b in zip(raw_tr, ltr)}
        lho = np.array([remap.get(int(v), -1) for v in g.predict(Xho)])
        labels["gmm"] = (ltr, lho)
        chosen["gmm"] = {"k": k_g, "covariance": cov_g, "k_on_border": k_g in (ks[0], ks[-1])}
        if chosen["gmm"]["k_on_border"]:
            ctx.note(f"GMM BIC minimum on the border of the grid (k={k_g}): the optimum may lie outside it")

    with ctx.step("ward"):
        conn = kneighbors_graph(Xtr, n_neighbors=cc["ward_neighbors"], include_self=False)
        ks = _range("ward_k")
        best = None
        for i, k in enumerate(ks, 1):
            lab = AgglomerativeClustering(n_clusters=k, linkage="ward", connectivity=conn).fit_predict(Xtr)
            met = K.metrics(Xtr, lab)
            search.append({"algorithm": "ward", "k": k, "param": f"knn={cc['ward_neighbors']}",
                           **{f"train_{a}": met[a] for a in ("silhouette", "dbi", "ch")}})
            if best is None or met["silhouette"] > best[0]:
                best = (met["silhouette"], k, lab)
            prog("ward", i, len(ks), f"k={k}")
        _, k_w, lab = best
        ltr = K.order_by_rate(lab, load_tr)
        labels["ward"] = (ltr, KNeighborsClassifier(n_neighbors=1).fit(Xtr, ltr).predict(Xho))
        chosen["ward"] = {"k": k_w, "later_rows": "nearest fit row"}

    with ctx.step("dbscan"):
        eps_grid = cc["dbscan_eps"][:3] if C.MODE == "smoke" else cc["dbscan_eps"]
        ms_grid = cc["dbscan_min_samples"][:3] if C.MODE == "smoke" else cc["dbscan_min_samples"]
        grid = []
        for eps in eps_grid:
            for ms in ms_grid:
                lab = DBSCAN(eps=eps, min_samples=ms).fit_predict(Xtr)
                met = K.metrics(Xtr, lab, cap=cap)
                grid.append({"eps": eps, "min_samples": ms, "clusters": met["k"], "noise_pct": met["noise_pct"],
                             "silhouette": met["silhouette"]})
                prog("dbscan", len(grid), len(eps_grid) * len(ms_grid), f"eps={eps} ms={ms}")
        grid = pd.DataFrame(grid)
        ctx.save_table(grid, "dbscan_grid.csv", "DBSCAN eps x min_samples grid on fit rows")
        ok = grid[(grid["clusters"] >= 2) & (grid["noise_pct"] <= cc["dbscan_noise_cap_pct"]) & grid["silhouette"].notna()]
        rule = f"max silhouette with >= 2 clusters and noise <= {cc['dbscan_noise_cap_pct']} %"
        if ok.empty:
            ok = grid[(grid["clusters"] >= 2) & grid["silhouette"].notna()]
            rule += " (no setting met the noise cap; cap relaxed)"
        if ok.empty:
            ctx.skip("CL-DB", "DBSCAN selection", "no setting produced two or more clusters")
        else:
            row = ok.loc[ok["silhouette"].idxmax()]
            eps, ms = float(row["eps"]), int(row["min_samples"])
            ltr = K.order_by_rate(DBSCAN(eps=eps, min_samples=ms).fit_predict(Xtr), load_tr)
            labels["dbscan"] = (ltr, K.dbscan_predict(Xtr, ltr, Xho, eps))
            chosen["dbscan"] = {"eps": eps, "min_samples": ms, "rule": rule, "k": int(row["clusters"])}

    with ctx.step("kprototypes"):
        try:
            from kmodes.kprototypes import KPrototypes
        except ImportError:
            ctx.skip("CL-KP", "K-Prototypes", "package kmodes not installed (pip install kmodes)")
            KPrototypes = None
        if KPrototypes is not None:
            Mtr = np.concatenate([Xtr.astype(object), tr[["REGION", "MODALIDAD"]].to_numpy()], axis=1)
            Mho = np.concatenate([Xho.astype(object), ho[["REGION", "MODALIDAD"]].to_numpy()], axis=1)
            cat_idx = [Xtr.shape[1], Xtr.shape[1] + 1]
            ks, costs = _range("kprototypes_k"), []
            for i, k in enumerate(ks, 1):
                kp = KPrototypes(n_clusters=k, init="Cao", n_init=1, random_state=C.SEED).fit(Mtr, categorical=cat_idx)
                costs.append(float(kp.cost_))
                search.append({"algorithm": "kprototypes", "k": k, "param": "Cao", "cost": float(kp.cost_)})
                prog("kprototypes", i, len(ks), f"k={k}")
            k_kp = K.knee(ks, costs)
            kp = KPrototypes(n_clusters=k_kp, init="Cao", n_init=1, random_state=C.SEED).fit(Mtr, categorical=cat_idx)
            ltr = K.order_by_rate(kp.labels_, load_tr)
            remap = {int(a): int(b) for a, b in zip(kp.labels_, ltr)}
            labels["kprototypes"] = (ltr, np.array([remap[int(v)] for v in kp.predict(Mho, categorical=cat_idx)]))
            chosen["kprototypes"] = {"k": k_kp, "rule": "knee of the cost curve"}

    with ctx.step("comparison"):
        n_va = len(va)
        rows, sizes = [], []
        for alg, (ltr, lho) in labels.items():
            for split_name, X, lab in (("train", Xtr, ltr), ("validation", Xho[:n_va], lho[:n_va]),
                                       ("test", Xho[n_va:], lho[n_va:])):
                rows.append({"algorithm": alg, "split": split_name, **K.metrics(X, lab)})
                for g, n in zip(*np.unique(lab, return_counts=True)):
                    sizes.append({"algorithm": alg, "split": split_name, "group": int(g), "n": int(n),
                                  "share_pct": 100 * n / len(lab), "excluded_noise": bool(g == -1)})
        comp = pd.DataFrame(rows)
        ctx.save_table(comp, "comparison.csv", "silhouette, Davies-Bouldin, Calinski-Harabasz and noise per family and period")
        ctx.save_table(pd.DataFrame(sizes), "group_sizes.csv", "size of every group (noise = excluded) per family and period")
        ctx.save_table(pd.DataFrame(search), "search.csv", "every configuration tried by each family")
        val = comp[(comp["split"] == "validation") & (comp["algorithm"] != "quantile")].set_index("algorithm")
        winners = {"silhouette": val["silhouette"].idxmax(), "dbi": val["dbi"].idxmin(), "ch": val["ch"].idxmax()}
        ctx.note(f"2024 (validation) winners: {winners}")

    with ctx.step("labels"):
        lab_df = pd.DataFrame({"ROW": feats["ROW"], "SPLIT": feats["SPLIT"]})
        for alg, (ltr, lho) in labels.items():
            lab_df[alg] = np.concatenate([ltr, lho])
        lab_df["HIGH"] = K.high_flag(lab_df["kmeans"].to_numpy())
        ctx.check("CL-01", "labels align with the feature rows",
                  len(lab_df) == len(tr) + len(ho) and (lab_df["SPLIT"].iloc[:len(tr)] == "train").all()
                  and (lab_df["SPLIT"].to_numpy() == np.r_[tr["SPLIT"], ho["SPLIT"]]).all())
        ctx.save_table(lab_df, "labels.parquet", "group label of every cell for each family (0 = lowest load)")
        k_km = chosen["kmeans"]["k"]
        share = {s: 100 * float(lab_df.loc[lab_df["SPLIT"] == s, "HIGH"].mean()) for s in D.SPLITS}
        selection = {"basis": basis["primary"], "basis_note": basis["note"], "primary": "kmeans",
                     "primary_reason": "pre-specified by the manuscript; compared, not chosen post hoc",
                     "chosen": chosen, "validation_winners": winners, "high_cluster": int(k_km - 1),
                     "high_share_pct": share}
        ctx.save_json(selection, "selection.json", "chosen configuration of each family and the primary model")
        src = "steps/05_cluster_competition/comparison.csv"
        km = comp[comp["algorithm"] == "kmeans"].set_index("split")
        ctx.result("kmeans_k", k_km, "clusters", "K-Means clusters (max fit silhouette)", src, basis=basis["primary"])
        for s, key in (("train", "kmeans_sil_train"), ("validation", "kmeans_sil_val"), ("test", "kmeans_sil_test")):
            ctx.result(key, float(km.loc[s, "silhouette"]), "", f"K-Means silhouette, {s} period", src, basis=basis["primary"])
        ctx.result("kmeans_high_share_pct", share["train"], "%", "fit cells in the highest-load K-Means cluster",
                   "steps/05_cluster_competition/selection.json")
        ctx.result("kmeans_high_share_test_pct", share["test"], "%", "2025 cells in the highest-load K-Means cluster",
                   "steps/05_cluster_competition/selection.json")
        ctx.result("gmm_k", chosen["gmm"]["k"], "components", "GMM components (min BIC)",
                   "steps/05_cluster_competition/search.csv", covariance=chosen["gmm"]["covariance"])
        ctx.result("validation_winner_silhouette", winners["silhouette"], "", "family with the best 2024 silhouette", src)


if __name__ == "__main__":
    raise SystemExit(run_stage("05_cluster_competition", main, RESULTS_VERSION))

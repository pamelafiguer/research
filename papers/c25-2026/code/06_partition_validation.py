# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 06 · Bootstrap silhouette, null models, effect sizes and adjusted Rand agreement.

Answers RQ1 (is there a stratification at all?) and RQ2 (how stable is it?).

Null models, from weakest to strongest:

* label permutation (manuscript 2.5): silhouette of the observed partition
  against the same points with shuffled labels. Any non-trivial partition
  beats it, so it is reported as a sanity control, never as evidence;
* column permutation: every feature column is shuffled independently (each
  marginal distribution kept, the joint structure destroyed), K-Means is
  refitted with the same k and the silhouette recomputed. A partition that
  only reflects one skewed variable is reproduced under this null;
* one vs two components: Gaussian mixtures with 1 and 2 components on the
  log rate; a "bimodal" claim needs BIC to prefer two.

Kruskal-Wallis on the rate by cluster is reported with eta^2 and epsilon^2 and
flagged as circular (the rate is a clustering feature). Dunn pairwise tests
(Holm) are computed when k > 2.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

import _cluster as K
import _common as C
import _data as D
from _progress import prog
from _stage import run_stage

RESULTS_VERSION = 4


def p_upper(null: np.ndarray, obs: float) -> float:
    """One-sided permutation p-value (k+1)/(B+1): never exactly zero."""
    null = np.asarray(null)
    return float((np.sum(null >= obs) + 1) / (len(null) + 1))


def dunn_holm(values: np.ndarray, groups: np.ndarray) -> pd.DataFrame:
    """Dunn's rank test with tie correction and Holm adjustment."""
    ranks = stats.rankdata(values)
    n = len(values)
    _, counts = np.unique(values, return_counts=True)
    tie = 1 - np.sum(counts ** 3 - counts) / (n ** 3 - n)
    rows = []
    uniq = np.unique(groups)
    for i, a in enumerate(uniq):
        for b in uniq[i + 1:]:
            ra, rb = ranks[groups == a], ranks[groups == b]
            se = np.sqrt(tie * n * (n + 1) / 12 * (1 / len(ra) + 1 / len(rb)))
            z = (ra.mean() - rb.mean()) / se
            rows.append({"a": int(a), "b": int(b), "z": float(z), "p": float(2 * stats.norm.sf(abs(z)))})
    df = pd.DataFrame(rows)
    if not df.empty:
        order = np.argsort(df["p"].to_numpy())
        m = len(df)
        adj = np.maximum.accumulate([min(1, (m - r) * df["p"].iloc[i]) for r, i in enumerate(order)])
        df.loc[df.index[order], "p_holm"] = adj
    return df


def main(ctx) -> None:
    cap = C.CONFIG["clustering"]["sample_cap"]
    rng = np.random.default_rng(C.SEED)
    tr, v24, va = D.features_with_labels()          # va = test year 2025 (final)
    Xtr, Xva = D.matrix(tr), D.matrix(va)
    sel = D.selection()
    k = int(sel["chosen"]["kmeans"]["k"])
    ltr = tr["kmeans"].to_numpy()
    algs = [a for a in ("kmeans", "quantile", "gmm", "ward", "dbscan", "kprototypes") if a in tr.columns]
    src = "steps/06_partition_validation/"

    with ctx.step("bootstrap silhouette"):
        B = C.budget(C.CONFIG["validation"]["bootstrap"])
        rows = []
        for a in algs:
            lab = tr[a].to_numpy()
            keep = lab != -1
            obs = K.metrics(Xtr, lab, cap=cap)["silhouette"]
            boots = []
            idx_all = np.flatnonzero(keep)
            for b in range(B):
                idx = rng.choice(idx_all, size=min(cap, len(idx_all)), replace=True)
                if len(np.unique(lab[idx])) >= 2:
                    boots.append(silhouette_score(Xtr[idx], lab[idx]))
                prog(f"boot {a}", b + 1, B)
            boots = np.asarray(boots)
            rows.append({"algorithm": a, "observed": obs, "boot_mean": float(boots.mean()),
                         "ci_low": float(np.percentile(boots, 2.5)), "ci_high": float(np.percentile(boots, 97.5)),
                         "replicates": int(len(boots))})
        boot = pd.DataFrame(rows)
        ctx.save_table(boot, "bootstrap_silhouette.csv", f"silhouette with 95 % bootstrap interval ({B} replicates, {cap} rows each)")
        kb = boot.set_index("algorithm").loc["kmeans"]
        ctx.result("boot_kmeans_mean", float(kb["boot_mean"]), "", "bootstrap mean silhouette, K-Means",
                   src + "bootstrap_silhouette.csv", ci=[float(kb["ci_low"]), float(kb["ci_high"])])

    with ctx.step("null models"):
        P = C.budget(C.CONFIG["validation"]["permutations"])
        R = C.budget(C.CONFIG["validation"]["column_null_refits"])
        sub = rng.choice(len(Xtr), size=min(cap, len(Xtr)), replace=False)
        obs = float(silhouette_score(Xtr[sub], ltr[sub]))
        label_null = np.array([silhouette_score(Xtr[sub], rng.permutation(ltr[sub])) for _ in range(P)])
        col_null = []
        for r in range(R):
            Xp = np.column_stack([rng.permutation(Xtr[:, j]) for j in range(Xtr.shape[1])])
            lab = KMeans(n_clusters=k, n_init=4, random_state=C.SEED + r).fit_predict(Xp)
            col_null.append(silhouette_score(Xp[sub], lab[sub]))
            prog("column null", r + 1, R)
        col_null = np.asarray(col_null)
        logr = np.log1p(tr["LOAD"].to_numpy()).reshape(-1, 1)
        bic = {c: float(GaussianMixture(n_components=c, random_state=C.SEED).fit(logr).bic(logr)) for c in (1, 2, 3)}
        nulls = pd.DataFrame([
            {"test": "label_permutation", "statistic": "silhouette", "observed": obs, "null_mean": float(label_null.mean()),
             "null_p95": float(np.percentile(label_null, 95)), "null_max": float(label_null.max()),
             "replicates": P, "p_value": p_upper(label_null, obs),
             "strength": "weak: any non-trivial partition passes"},
            {"test": "column_permutation_refit", "statistic": "silhouette", "observed": obs,
             "null_mean": float(col_null.mean()), "null_p95": float(np.percentile(col_null, 95)),
             "null_max": float(col_null.max()), "replicates": R, "p_value": p_upper(col_null, obs),
             "strength": "strong: keeps every marginal, destroys joint structure"},
            {"test": "gmm_1_vs_2_log_rate", "statistic": "delta_BIC (1 - 2)", "observed": bic[1] - bic[2],
             "null_mean": np.nan, "null_p95": np.nan, "null_max": np.nan, "replicates": 0, "p_value": np.nan,
             "strength": "two components preferred when delta_BIC > 10", "bic_1": bic[1], "bic_2": bic[2], "bic_3": bic[3]},
        ])
        ctx.save_table(nulls, "null_tests.csv", "observed silhouette against label-permutation and column-permutation nulls; 1 vs 2 components")
        np.save(ctx.out / "column_null.npy", col_null)
        np.save(ctx.out / "label_null.npy", label_null)
        ctx.register(ctx.out / "column_null.npy", "column-permutation null silhouettes")
        ctx.register(ctx.out / "label_null.npy", "label-permutation null silhouettes")
        ctx.result("label_perm_p", float(nulls.loc[0, "p_value"]), "", "label-permutation p-value (weak null)", src + "null_tests.csv")
        ctx.result("column_null_p", float(nulls.loc[1, "p_value"]), "", "column-permutation p-value (strong null)",
                   src + "null_tests.csv", observed=obs, null_p95=float(nulls.loc[1, "null_p95"]))
        ctx.result("column_null_excess", float(obs - col_null.mean()), "", "observed minus mean null silhouette",
                   src + "null_tests.csv")
        ctx.result("delta_bic_1_vs_2", float(bic[1] - bic[2]), "", "BIC(1 component) - BIC(2) on log rate", src + "null_tests.csv")

    with ctx.step("kruskal-wallis"):
        rate = tr["LOAD"].to_numpy()
        groups = [rate[ltr == g] for g in np.unique(ltr)]
        H, p = stats.kruskal(*groups)
        n, kk = len(rate), len(groups)
        eta2 = (H - kk + 1) / (n - kk)
        eps2 = H * (n + 1) / (n ** 2 - 1)
        dunn = dunn_holm(rate, ltr) if kk > 2 else pd.DataFrame()
        kw = {"variable": "LOAD (" + D.basis()["load_column"] + ")", "H": float(H), "df": kk - 1, "n": n, "p_value": float(p), "eta2": float(eta2),
              "epsilon2": float(eps2), "circular": True,
              "note": "LOAD builds the clusters: an internal coherence check, never an external validation (observation 7)",
              "dunn_holm": dunn.to_dict("records")}
        ctx.save_json(kw, "kruskal_dunn.json", "Kruskal-Wallis on the rate by K-Means cluster, effect sizes, Dunn-Holm")
        ctx.result("kw_H", float(H), "", "Kruskal-Wallis H (circular)", src + "kruskal_dunn.json")
        ctx.result("kw_eta2", float(eta2), "", "eta squared from H", src + "kruskal_dunn.json")

    with ctx.step("adjusted rand"):
        S = C.budget(C.CONFIG["validation"]["seeds"])
        seed_rows = []
        for s in range(1, S + 1):
            lk = KMeans(n_clusters=k, n_init=1, random_state=C.SEED + s).fit_predict(Xtr)
            seed_rows.append({"algorithm": "kmeans", "seed": C.SEED + s, "ari_vs_primary": K.ari(lk, ltr)})
            g = GaussianMixture(n_components=int(sel["chosen"]["gmm"]["k"]), covariance_type=sel["chosen"]["gmm"]["covariance"],
                                random_state=C.SEED + s, reg_covar=1e-5).fit(Xtr)
            seed_rows.append({"algorithm": "gmm", "seed": C.SEED + s, "ari_vs_primary": K.ari(g.predict(Xtr), tr["gmm"])})
            prog("seeds", s, S)
        seeds = pd.DataFrame(seed_rows)
        ctx.save_table(seeds, "ari_seed.csv", "ARI of single-initialisation refits with new seeds against the primary fit")
        mat = pd.DataFrame(index=algs, columns=algs, dtype=float)
        for a in algs:
            for b in algs:
                mat.loc[a, b] = K.ari(tr[a], tr[b])
        ctx.save_table(mat.reset_index().rename(columns={"index": "algorithm"}), "ari_matrix.csv",
                       "pairwise ARI between families on training rows")
        refit_val = KMeans(n_clusters=k, n_init=10, random_state=C.SEED).fit_predict(Xva)
        persistence = K.ari(va["kmeans"], refit_val)
        sm = seeds.groupby("algorithm")["ari_vs_primary"].agg(["mean", "std"])
        ctx.result("ari_seed_kmeans", float(sm.loc["kmeans", "mean"]), "", "mean ARI across seeds, K-Means",
                   src + "ari_seed.csv", sd=float(sm.loc["kmeans", "std"]))
        ctx.result("ari_seed_gmm", float(sm.loc["gmm", "mean"]), "", "mean ARI across seeds, GMM", src + "ari_seed.csv",
                   sd=float(sm.loc["gmm", "std"]))
        for other in ("ward", "gmm", "dbscan", "kprototypes"):
            if other in algs:
                ctx.result(f"ari_kmeans_{other}", float(mat.loc["kmeans", other]), "", f"ARI K-Means vs {other}",
                           src + "ari_matrix.csv")
        ctx.result("ari_persistence_2025", persistence, "", "ARI between 2025 labels from the 2018-2023 model and a 2025 refit",
                   src + "ari_matrix.csv")

    with ctx.step("profiles"):
        rows = []
        for split_name, df in (("train", tr), ("validation", v24), ("test", va)):
            for g, sub_df in df.groupby("kmeans"):
                rows.append({"split": split_name, "cluster": int(g), "n": len(sub_df), "share_pct": 100 * len(sub_df) / len(df),
                             "load_mean": sub_df["LOAD"].mean(), "load_median": sub_df["LOAD"].median(),
                             "records_mean": sub_df["NUM_REGISTROS"].mean(), "cases_mean": sub_df["TOTAL_CASOS"].mean(),
                             "departments": sub_df["REGION"].nunique(), "types": sub_df["MODALIDAD"].nunique()})
        ctx.save_table(pd.DataFrame(rows), "cluster_profiles.csv", "size, load and records of each K-Means cluster per period")

    with ctx.step("centroids"):
        sc = D.scaler()
        cols = D.feature_names()
        cen = []
        for g, sub_df in tr.groupby("kmeans"):
            z = D.matrix(sub_df).mean(axis=0)
            for c, zc in zip(cols, z):
                cen.append({"cluster": int(g), "feature": c, "centroid_z": float(zc),
                            "centroid_original_units": float(zc * sc["sd"][c] + sc["mean"][c])})
        cen = pd.DataFrame(cen)
        ctx.save_table(cen, "centroids.csv", "K-Means centroids (fit rows) in standard and original units (observation 7)")
        wide = cen.pivot(index="feature", columns="cluster", values="centroid_z")
        sep = (wide.max(axis=1) - wide.min(axis=1)).sort_values(ascending=False)
        ctx.result("centroid_largest_separation", sep.index[0], "", "feature whose centroids differ most (in SD units)",
                   src + "centroids.csv", separation_sd=float(sep.iloc[0]))


if __name__ == "__main__":
    raise SystemExit(run_stage("06_partition_validation", main, RESULTS_VERSION))

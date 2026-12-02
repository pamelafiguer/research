# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 09 · Surrogate random forest with held-out fidelity, SHAP, permutation and impurity.

Answers RQ4 (what drives the assignment). A random forest learns the primary
K-Means labels from the six clustering features plus the department and
type codes (to show whether identity adds anything). Fidelity is reported on
the training rows (in-sample, the manuscript's 99.97 %) and on 2025 rows
(held-out), which is the honest number.

Three attributions are computed on 2025 rows and normalised to max = 1:
mean |SHAP| of the high-cluster output, permutation importance (drop in
accuracy) and impurity decrease; their Spearman correlations measure agreement.
The surrogate explains the partition, not the phenomenon: no causal reading.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

import _common as C
import _data as D
from _stage import run_stage

RESULTS_VERSION = 4


def main(ctx) -> None:
    ec = C.CONFIG["explain"]
    tr, v24, va = D.features_with_labels()      # va = test year 2025
    cols = D.feature_names()
    codes_r = {r: i for i, r in enumerate(sorted(tr["REGION"].unique()))}
    codes_m = {m: i for i, m in enumerate(sorted(tr["MODALIDAD"].unique()))}
    names = cols + ["REGION_CODE", "MODALIDAD_CODE"]

    def design(df):
        X = df[cols].to_numpy(float)
        r = df["REGION"].map(codes_r).fillna(-1).to_numpy()[:, None]
        m = df["MODALIDAD"].map(codes_m).fillna(-1).to_numpy()[:, None]
        return np.hstack([X, r, m])

    Xtr, X24, Xva = design(tr), design(v24), design(va)
    ytr, y24, yva = tr["HIGH"].to_numpy(), v24["HIGH"].to_numpy(), va["HIGH"].to_numpy()
    src = "steps/09_explainability/"

    with ctx.step("surrogate"):
        rf = RandomForestClassifier(n_estimators=C.budget(ec["rf_trees"]), min_samples_leaf=2, n_jobs=-1,
                                    random_state=C.SEED).fit(Xtr, ytr)
        fid_tr = 100 * float((rf.predict(Xtr) == ytr).mean())
        fid_24 = 100 * float((rf.predict(X24) == y24).mean())
        fid_va = 100 * float((rf.predict(Xva) == yva).mean())
        ctx.save_json({"target": "HIGH: the real label of the primary K-Means model (observation 7)", "features": names,
                       "basis": D.basis()["primary"], "fidelity_train_pct": fid_tr, "fidelity_2024_pct": fid_24,
                       "fidelity_val_pct": fid_va,
                       "note": "fit fidelity is in-sample; 2024 and 2025 are later years the surrogate never saw"},
                      "surrogate_fidelity.json", "surrogate random forest fidelity, in-sample, 2024 and 2025")
        ctx.result("fidelity_train_pct", fid_tr, "%", "surrogate fidelity on training rows (in-sample)",
                   src + "surrogate_fidelity.json")
        ctx.result("fidelity_2024_pct", fid_24, "%", "surrogate fidelity on 2024 rows (later year)", src + "surrogate_fidelity.json")
        ctx.result("fidelity_val_pct", fid_va, "%", "surrogate fidelity on 2025 rows (later year)", src + "surrogate_fidelity.json")
        if fid_va < 90:
            ctx.note(f"held-out fidelity {fid_va:.2f} % < 90 %: attributions describe the surrogate more than the clusters")

    with ctx.step("attributions"):
        imp = pd.Series(rf.feature_importances_, index=names)
        pi = permutation_importance(rf, Xva, yva, n_repeats=C.budget(ec["permutation_repeats"]),
                                    random_state=C.SEED, n_jobs=-1)
        perm = pd.Series(np.clip(pi.importances_mean, 0, None), index=names)
        try:
            import shap
            rng = np.random.default_rng(C.SEED)
            idx = rng.choice(len(Xva), size=min(C.budget(ec["shap_sample"]), len(Xva)), replace=False)
            sv = shap.TreeExplainer(rf).shap_values(Xva[idx])
            sv = np.asarray(sv)
            if sv.ndim == 3:   # (n, features, classes) in shap >= 0.45
                sv = sv[:, :, 1] if sv.shape[-1] == 2 else sv[1]
            elif isinstance(sv, list):
                sv = sv[1]
            shap_imp = pd.Series(np.abs(sv).mean(axis=0), index=names)
            sample = pd.DataFrame(sv, columns=[f"SHAP_{n}" for n in names])
            for i, n in enumerate(names):
                sample[n] = Xva[idx, i]
            ctx.save_table(sample, "shap_sample.parquet", "SHAP values (high-cluster output) for a 2025 sample")
        except ImportError:
            ctx.skip("XAI-02", "SHAP", "package shap not installed")
            shap_imp = pd.Series(np.nan, index=names)
            ctx.save_table(pd.DataFrame(columns=names), "shap_sample.parquet", "SHAP not available")
        norm = lambda s: s / s.max() if s.max() > 0 else s  # noqa: E731
        cons = pd.DataFrame({"feature": names, "shap": norm(shap_imp).values, "permutation": norm(perm).values,
                             "impurity": norm(imp).values})
        cons["consensus"] = cons[["shap", "permutation", "impurity"]].mean(axis=1)
        cons = cons.sort_values("consensus", ascending=False)
        ctx.save_table(cons, "importance_consensus.csv", "normalised SHAP, permutation and impurity importance and their mean")
        rho_sp = stats.spearmanr(cons["shap"], cons["permutation"]).statistic
        rho_si = stats.spearmanr(cons["shap"], cons["impurity"]).statistic
        ctx.result("spearman_shap_permutation", float(rho_sp), "", "Spearman between SHAP and permutation rankings",
                   src + "importance_consensus.csv")
        ctx.result("spearman_shap_impurity", float(rho_si), "", "Spearman between SHAP and impurity rankings",
                   src + "importance_consensus.csv")
        ctx.result("top_feature", cons["feature"].iloc[0], "", "highest consensus importance", src + "importance_consensus.csv")
        ident = float(cons.loc[cons["feature"].isin(["REGION_CODE", "MODALIDAD_CODE"]), "consensus"].max())
        ctx.result("identity_max_consensus", ident, "", "largest consensus importance of department/type codes",
                   src + "importance_consensus.csv")


if __name__ == "__main__":
    raise SystemExit(run_stage("09_explainability", main, RESULTS_VERSION))

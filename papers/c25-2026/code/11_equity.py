# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 11 · Equity of the high-severity assignment by department and type.

Answers RQ6. On the 2025 cells (blind validation):

* chi-square and Cramér's V of HIGH against department and against type;
* conditional V: the same association inside quintiles of the rate, pooled
  (sum of chi-square over strata / n x min(r-1, c-1));
* McFadden pseudo-R2 of a logistic model HIGH ~ log rate, and its increase
  when department or type dummies are added, with a likelihood-ratio test.
  An L2 penalty (C = 100) keeps the fit finite under (quasi-)separation; the
  penalty is stated in the output.

The disparate-impact ratio (four-fifths rule) is not computed: it presumes
groups that should be equal, whereas here differences in incidence between
departments are the object of study (manuscript 2.6).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression

import _common as C
import _data as D
from _stage import run_stage

RESULTS_VERSION = 4


def cramers_v(tab: pd.DataFrame) -> tuple[float, float, int, float]:
    chi2, p, dof, _ = stats.chi2_contingency(tab, correction=False)
    n = tab.to_numpy().sum()
    r, c = tab.shape
    return float(chi2), float(p), int(dof), float(np.sqrt(chi2 / (n * max(1, min(r - 1, c - 1)))))


def loglik(X: np.ndarray, y: np.ndarray) -> float:
    m = LogisticRegression(C=100.0, max_iter=5000).fit(X, y)
    p = np.clip(m.predict_proba(X)[:, 1], 1e-12, 1 - 1e-12)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def main(ctx) -> None:
    _, _, va = D.features_with_labels()      # test year 2025
    y = va["HIGH"].to_numpy()
    src = "steps/11_equity/"
    ctx.result("high_share_test_pct", 100 * float(y.mean()), "%", "2025 cells in the high cluster", src + "alignment.csv")

    with ctx.step("association"):
        rows = []
        strata = pd.qcut(va["LOAD"].rank(method="first"), 5, labels=False)
        for var in ("REGION", "MODALIDAD"):
            tab = pd.crosstab(va[var], y)
            chi2, p, dof, v = cramers_v(tab) if tab.shape[1] > 1 else (np.nan, np.nan, 0, np.nan)
            chi_s, n_s, dmin = 0.0, 0, []
            for s in range(5):
                m = (strata == s).to_numpy()
                t = pd.crosstab(va.loc[m, var], y[m])
                if t.shape[0] > 1 and t.shape[1] > 1:
                    cs, _, _, _ = stats.chi2_contingency(t, correction=False)
                    chi_s += cs
                    n_s += int(t.to_numpy().sum())
                    dmin.append(min(t.shape) - 1)
            v_cond = float(np.sqrt(chi_s / (n_s * max(1, min(dmin))))) if n_s else np.nan
            rows.append({"variable": var, "chi2": chi2, "df": dof, "p_value": np.nan, "inference_status": "descriptive_only_repeated_panel", "cramers_v": v,
                         "cramers_v_conditional_on_rate_quintile": v_cond})
        eq = pd.DataFrame(rows)
        ctx.save_table(eq, "equity_tests.csv", "chi-square and Cramér's V (marginal and conditional on rate quintile), 2025")
        for r in eq.itertuples():
            ctx.result(f"cramers_v_{r.variable.lower()}", float(r.cramers_v), "", f"Cramér's V, HIGH vs {r.variable}",
                       src + "equity_tests.csv", conditional=float(r.cramers_v_conditional_on_rate_quintile))

    with ctx.step("mcfadden"):
        base = np.log1p(va[["LOAD"]].to_numpy())
        ll0 = float(np.sum(y * np.log(y.mean()) + (1 - y) * np.log(1 - y.mean()))) if 0 < y.mean() < 1 else np.nan
        llb = loglik(base, y)
        rows = [{"model": "log load", "loglik": llb, "mcfadden_r2": 1 - llb / ll0, "added_params": 0, "lr_stat": np.nan,
                 "lr_p": np.nan}]
        for var in ("REGION", "MODALIDAD"):
            dummies = pd.get_dummies(va[var], drop_first=True).to_numpy(float)
            ll = loglik(np.hstack([base, dummies]), y)
            lr = 2 * (ll - llb)
            rows.append({"model": f"log load + {var}", "loglik": ll, "mcfadden_r2": 1 - ll / ll0,
                         "added_params": dummies.shape[1], "lr_stat": lr, "lr_p": np.nan})
        mc = pd.DataFrame(rows)
        mc["delta_r2"] = mc["mcfadden_r2"] - mc["mcfadden_r2"].iloc[0]
        mc["penalty"] = "L2, C=100"
        mc["inference_status"] = "descriptive_only: repeated panel and penalised likelihood; no chi-square reference"
        ctx.check("ASSOC-01", "unjustified association p-values are not exported", bool(mc.lr_p.isna().all() and eq.p_value.isna().all()))
        ctx.save_table(mc, "mcfadden.csv", "McFadden pseudo-R2 of HIGH ~ log rate (+ department / + type), LR tests")
        ctx.result("mcfadden_base", float(mc["mcfadden_r2"].iloc[0]), "", "McFadden R2, HIGH ~ log rate", src + "mcfadden.csv")
        for r in mc.iloc[1:].itertuples():
            ctx.result(f"mcfadden_delta_{r.model.split('+ ')[1].lower()}", float(r.delta_r2), "",
                       f"increase of McFadden R2 when adding {r.model.split('+ ')[1]}", src + "mcfadden.csv", lr_p=float(r.lr_p))

    with ctx.step("alignment"):
        rows = []
        for var in ("REGION", "MODALIDAD"):
            g = va.assign(_h=y).groupby(var).agg(cells=("_h", "size"), high_share=("_h", "mean"),
                                                load_mean=("LOAD", "mean")).reset_index()
            g = g.rename(columns={var: "group"})
            g.insert(0, "variable", var)
            rows.append(g)
        ctx.save_table(pd.concat(rows, ignore_index=True), "alignment.csv", "share of 2025 cells in the high cluster by department and by type")


if __name__ == "__main__":
    raise SystemExit(run_stage("11_equity", main, RESULTS_VERSION))

# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 19 · Similarity before each origin and distance after it, for all 300 pairs (DQ1).

For each origin T (divergence.yaml `design.origins`), W = the 24 months ending at T and
P = the 12 months after T. For every pair of departments (a < b):

* D_W, D_P: root mean square of the monthly gap y(a) - y(b) (y = log1p rate);
* L (mean gap, level) and S (sd of the gap, shape), with D^2 = L^2 + S^2 (check DV-04);
* dD = D_P - D_W (divergence, log-ratio units), and its level and shape parts;
* the selection: the 30 pairs (lowest 10 %) of D_W, from W only.

These are observed differences only; whether they exceed what selection and noise
produce is stage 20, whether they can be anticipated is stage 21.

Checks: 300 unique pairs per origin (DV-01); window dates (W <= T < P, 24 and 12
months, DV-02); the selection does not change when every month after T is replaced by
noise (DV-03); D^2 = L^2 + S^2 (DV-04).
"""

from __future__ import annotations

import _common as C
import _trajectory as TJ
import numpy as np
import pandas as pd
from _stage import run_stage
from scipy.stats import spearmanr

RESULTS_VERSION = 1


def main(ctx) -> None:
    dv = C.DIVERGENCE
    ds = dv["design"]
    w, p = int(ds["window_months"]), int(ds["post_months"])
    series = pd.read_parquet(C.STEPS / "18_trajectory_panel/series.parquet")
    Y = TJ.wide(series)
    rng = np.random.default_rng(C.SEED)
    tabs, infos = [], []
    for origin in ds["origins"]:
        with ctx.step(f"origin {origin}"):
            tab, info = TJ.origin_table(Y, origin, w, p, ds["selection"], float(ds["selection_fraction"]))
            n_unique = len(set(zip(tab["a"], tab["b"])))
            ctx.check(f"DV-01-{origin}", "300 unique pairs (a < b)",
                      len(tab) == 300 and n_unique == 300 and bool((tab["a"] < tab["b"]).all()), f"{len(tab)} rows")
            T = pd.Timestamp(origin + "-01")
            ok = (pd.Timestamp(info["window"][1]) == T and pd.Timestamp(info["post"][0]) == T + pd.DateOffset(months=1)
                  and pd.Timestamp(info["window"][0]) == T - pd.DateOffset(months=w - 1))
            ctx.check(f"DV-02-{origin}", f"W = {w} months ending at the origin, P = the next {p}", ok,
                      f"W {info['window'][0]}..{info['window'][1]}, P {info['post'][0]}..{info['post'][1]}")
            Yn = Y.copy()
            after = Yn.index > T
            Yn.loc[after] = rng.normal(size=(int(after.sum()), Yn.shape[1])) * 5
            tab2, _ = TJ.origin_table(Yn, origin, w, p, ds["selection"], float(ds["selection_fraction"]))
            ctx.check(f"DV-03-{origin}", "selection unchanged when every month after the origin is replaced",
                      bool((tab2["selected"].to_numpy() == tab["selected"].to_numpy()).all()))
            err = float(np.abs(tab["D_W"] ** 2 - tab["L_W"] ** 2 - tab["S_W"] ** 2).max())
            ctx.check(f"DV-04-{origin}", "D^2 = L^2 + S^2", err < 1e-10, f"max error {err:.1e}")
            sel = tab[tab["selected"]]
            info.update({"n_pairs": len(tab), "n_selected": int(tab["selected"].sum()),
                         "mean_DW_selected": sel["D_W"].mean(), "mean_DP_selected": sel["D_P"].mean(),
                         "mean_dD_selected": sel["dD"].mean(), "median_dD_selected": sel["dD"].median(),
                         "share_selected_dD_positive": float((sel["dD"] > 0).mean()),
                         "mean_DW_all": tab["D_W"].mean(), "mean_DP_all": tab["D_P"].mean(),
                         "mean_dD_all": tab["dD"].mean(),
                         "spearman_DW_DP": float(spearmanr(tab["D_W"], tab["D_P"])[0]),
                         "mean_dabsL_selected": sel["dabsL"].mean(), "mean_dS_selected": sel["dS"].mean()})
            tabs.append(tab)
            infos.append(info)
    allp = pd.concat(tabs, ignore_index=True)
    orig = pd.DataFrame(infos)
    orig["window"] = orig["window"].map(lambda v: f"{v[0]}..{v[1]}")
    orig["post"] = orig["post"].map(lambda v: f"{v[0]}..{v[1]}")
    ctx.save_table(allp, "pairs_all.csv", "all 300 pairs per origin: D, L, S in W and P, dD and the selection (from W only)")
    ctx.save_table(orig, "origins.csv", "per origin: windows, threshold, means for selected and all pairs, Spearman D_W-D_P")
    src = "steps/19_similarity_divergence/origins.csv"
    for r in orig.itertuples():
        ctx.result(f"mean_dD_selected_{r.origin}", round(r.mean_dD_selected, 4), "log1p-rate units",
                   f"mean D_P - D_W of the 30 most similar pairs, origin {r.origin} (observed, before any reference)", src)
        ctx.result(f"spearman_DW_DP_{r.origin}", round(r.spearman_DW_DP, 3), "",
                   f"rank stability of pair distances, origin {r.origin}", src)


if __name__ == "__main__":
    raise SystemExit(run_stage("19_similarity_divergence", main, RESULTS_VERSION))

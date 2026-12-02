# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 20 · How much separation do selection and noise alone produce? (DQ2)

Choosing the 30 most similar pairs picks pairs whose window distance is small partly by
chance, so their distance grows afterwards even when nothing changes (regression to the
mean). Comparing two observed years cannot separate this from real divergence, so this
stage simulates "no structural change" and repeats the whole procedure in every
replicate:

* model (estimated on the 24-month window W only): y = mu_d + s_m + e (R1, every
  department keeps its window level) or y = mu_d + beta_d t + s_m + e (R2, every
  department's window trend continues); s_m is a seasonal profile common to all
  departments;
* e: the window residuals, resampled in moving blocks of 3 months with the same months
  for all 25 departments, which keeps short temporal dependence and common movements;
* per replicate: simulate W* and P* (36 months), select the 30 pairs with the smallest
  D_W*, and record their mean dD* = D_P* - D_W*.

Reported per origin and variant: observed mean dD of the selected pairs, the reference
mean and 95 % range, and the share of replicates with mean dD* >= observed (a
model-based reference percentile under the stated assumptions, not a design-based
p-value; origins overlap, so they are not combined). Per pair: the R1 expectation of
D_P (used by stage 21 as a separation baseline) and a descriptive flag for selected
pairs whose dD exceeds the 95th percentile of dD* among simulated selected pairs.
Secondary rows vary the residual block length (1 and 6 months).

Checks: parameters come from W only (RF-01: the draws are identical when the months
after T are replaced), the selection is repeated inside the replicates (RF-02), the
window residuals are centred (RF-03).
"""

from __future__ import annotations

import _common as C
import _trajectory as TJ
import numpy as np
import pandas as pd
from _stage import run_stage

RESULTS_VERSION = 1


def seed_for(*parts) -> int:
    return TJ.seed_for(C.SEED, *parts)


summarise = TJ.summarise
verdict = TJ.verdict


def run_reference(Y: pd.DataFrame, origin: str, w: int, p: int, variant: str, B: int, block: int, rule: str,
                  fraction: float, similarity: str = "D") -> dict:
    mw, mp = TJ.windows(Y.index, origin, w, p)
    rng = np.random.default_rng(seed_for(origin, variant, block, w, rule, similarity))
    return TJ.reference(Y.to_numpy()[mw], Y.index[mw].month.to_numpy(), Y.index[mp].month.to_numpy(), variant, B,
                        block, rule, fraction, rng, similarity)


def main(ctx) -> None:
    dv = C.DIVERGENCE
    ds, rf = dv["design"], dv["reference"]
    w, p = int(ds["window_months"]), int(ds["post_months"])
    B = int(C.budget(rf["replicates"]))
    block = int(rf["block_months"])
    Y = TJ.wide(pd.read_parquet(C.STEPS / "18_trajectory_panel/series.parquet"))
    pairs = pd.read_csv(C.STEPS / "19_similarity_divergence/pairs_all.csv")
    summ, prs, drw = [], [], []
    for origin in ds["origins"]:
        tab = pairs[pairs["origin"] == origin].reset_index(drop=True)
        obs = float(tab.loc[tab["selected"], "dD"].mean())
        for variant in rf["variants"]:
            with ctx.step(f"{origin} {variant}"):
                r = run_reference(Y, origin, w, p, variant, B, block, ds["selection"], float(ds["selection_fraction"]))
                row = {"origin": origin, "variant": variant, "block_months": block, "replicates": B, "role": "primary",
                       **summarise(obs, r["mean_dD_selected"]), "distinct_selections": r["distinct_selections"]}
                row["verdict"] = verdict(row)
                summ.append(row)
                q95 = float(np.quantile(r["pooled_dD_selected"], float(rf["per_pair_quantile"])))
                pt = tab[["origin", "a", "b", "selected", "D_W", "D_P", "dD"]].copy()
                pt["variant"] = variant
                pt["ref_mean_DP"] = r["pair_mean_DP"]
                pt["ref_mean_dD"] = r["pair_mean_dD"]
                pt["ref_q95_selected"] = q95
                pt["exceeds_q95"] = pt["selected"] & (pt["dD"] > q95)
                prs.append(pt)
                drw.append(pd.DataFrame({"origin": origin, "variant": variant, "replicate": np.arange(B),
                                         "mean_dD_selected": r["mean_dD_selected"]}))
                ctx.check(f"RF-02-{origin}-{variant[:2]}", "selection repeated inside every replicate",
                          r["distinct_selections"] > 1, f"{r['distinct_selections']} distinct selections in {B} replicates")
                res = r["model"]["resid"]
                ctx.check(f"RF-03-{origin}-{variant[:2]}", "window residuals centred per department",
                          float(np.abs(res.mean(axis=0)).max()) < 1e-8, f"max |mean| {np.abs(res.mean(axis=0)).max():.1e}")
        with ctx.step(f"{origin} RF-01"):
            T = pd.Timestamp(origin + "-01")
            Yn = Y.copy()
            after = Yn.index > T
            Yn.loc[after] = 0.0
            a = run_reference(Y, origin, w, p, rf["variants"][0], 30, block, ds["selection"], float(ds["selection_fraction"]))
            b = run_reference(Yn, origin, w, p, rf["variants"][0], 30, block, ds["selection"], float(ds["selection_fraction"]))
            ctx.check(f"RF-01-{origin}", "reference parameters and draws use the window only",
                      bool(np.allclose(a["mean_dD_selected"], b["mean_dD_selected"])))
        for bl in (1, 6):
            with ctx.step(f"{origin} block {bl}"):
                v = rf["variants"][0]
                r = run_reference(Y, origin, w, p, v, max(B // 2, 20), bl, ds["selection"], float(ds["selection_fraction"]))
                row = {"origin": origin, "variant": v, "block_months": bl, "replicates": max(B // 2, 20),
                       "role": "secondary (block length)", **summarise(obs, r["mean_dD_selected"]),
                       "distinct_selections": r["distinct_selections"]}
                row["verdict"] = verdict(row)
                summ.append(row)
    S = pd.DataFrame(summ)
    ctx.save_table(S, "reference_summary.csv", "observed mean dD of the selected pairs against the no-structural-change "
                   "reference (R1, R2), per origin; model-based percentiles, not p-values")
    ctx.save_table(pd.concat(prs, ignore_index=True), "reference_pairs.csv",
                   "per pair: R1/R2 expectation of D_P and dD, and the descriptive 95th-percentile flag for selected pairs")
    ctx.save_table(pd.concat(drw, ignore_index=True), "reference_draws.csv", "mean dD* of the selected pairs per replicate")
    src = "steps/20_divergence_reference/reference_summary.csv"
    for r in S[S["role"] == "primary"].itertuples():
        ctx.result(f"excess_{r.origin}_{r.variant[:2]}", round(r.excess, 4), "log1p-rate units",
                   f"observed minus reference mean dD of the selected pairs ({r.variant}, origin {r.origin}); "
                   f"share of replicates >= observed {r.share_ge_observed:.3f}: {r.verdict}", src)


if __name__ == "__main__":
    raise SystemExit(run_stage("20_divergence_reference", main, RESULTS_VERSION))

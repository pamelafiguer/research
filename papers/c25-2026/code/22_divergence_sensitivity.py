# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 22 · How much do the divergence results depend on the analysis choices? (DQ4)

For every scenario of divergence.yaml (`sensitivity.scenarios`) the descriptive result
(mean dD of the selected pairs) and the R1 / R2 reference comparison of stage 20 are
recomputed with one choice changed: origin December 2021 (window with 2020), window of
12 or 36 months, shape similarity, lowest 20 %, nearest neighbour, counts instead of
rates, inferred zeros imputed from the past, residual reports of retired types included,
psychological and physical violence only. S00 repeats the primary design with the same
number of replicates, so every row is comparable.

Leave-one-department-out: the primary design without each department in turn (276 pairs,
28 selected), to see whether a few departments drive the result.

Types: monthly analysis when the median department-month count (2021-2025) is at least
10, quarterly (8-quarter window, 4-quarter post period, reference with 1-quarter blocks)
when the median department-quarter count is at least 10, otherwise an annual description
only (no reference, no forecast). Types are never combined to change a result.
"""

from __future__ import annotations

import _common as C
import _trajectory as TJ
import numpy as np
import pandas as pd
from _stage import run_stage

RESULTS_VERSION = 2


def scenario_matrix(series: pd.DataFrame, sc: dict, per: float) -> pd.DataFrame:
    col = "cases"
    if sc.get("missing") == "impute_past":
        col = "cases_impute_past"
    if sc.get("include_residual"):
        col = "cases_with_residual"
    if sc.get("types") == "psych_phys":
        col = "cases_psych_phys"
    val = series[col] / series["pop"] * per if sc.get("value", "rate") == "rate" else series[col]
    return series.assign(y=np.log1p(val)).pivot(index="DATE", columns="REGION", values="y").sort_index()


def evaluate(Y: pd.DataFrame, origin: str, w: int, p: int, rule: str, frac: float, similarity: str, B: int,
             block: int, variants, tag: str) -> list[dict]:
    tab, _ = TJ.origin_table(Y, origin, w, p, rule, frac, "D" if similarity == "D" else "S")
    obs = float(tab.loc[tab["selected"], "dD"].mean())
    rows = []
    mw, mp = TJ.windows(Y.index, origin, w, p)
    for v in variants:
        rng = np.random.default_rng(TJ.seed_for(C.SEED, tag, origin, v, w, rule, similarity))
        r = TJ.reference(Y.to_numpy()[mw], Y.index[mw].month.to_numpy(), Y.index[mp].month.to_numpy(), v, B, block,
                         rule, frac, rng, "D" if similarity == "D" else "S")
        row = {"origin": origin, "variant": v, "n_pairs": len(tab), "n_selected": int(tab["selected"].sum()),
               "mean_DW_selected": float(tab.loc[tab["selected"], "D_W"].mean()), "replicates": B,
               **TJ.summarise(obs, r["mean_dD_selected"])}
        row["verdict"] = TJ.verdict(row)
        rows.append(row)
    return rows


def main(ctx) -> None:
    dv = C.DIVERGENCE
    ds, rf, ss = dv["design"], dv["reference"], dv["sensitivity"]
    per = float(dv["series"]["per"])
    B = int(C.budget(ss["replicates"]))
    Bl = int(C.budget(ss["loo_replicates"]))
    block = int(rf["block_months"])
    series = pd.read_parquet(C.STEPS / "18_trajectory_panel/series.parquet")
    variants = rf["variants"]

    rows = []
    scenarios = [{"id": "S00_primary"}] + list(ss["scenarios"])
    for sc in scenarios:
        with ctx.step(sc["id"]):
            Y = scenario_matrix(series, sc, per)
            for origin in sc.get("origins", ds["origins"]):
                for r in evaluate(Y, origin, int(sc.get("window_months", ds["window_months"])), int(ds["post_months"]),
                                  sc.get("selection", ds["selection"]),
                                  float(sc.get("selection_fraction", ds["selection_fraction"])),
                                  "S" if sc.get("similarity") == "shape" else "D", B, block, variants, sc["id"]):
                    rows.append({"scenario": sc["id"], **{k: v for k, v in sc.items() if k != "id" and k != "origins"},
                                 **r})
    S = pd.DataFrame(rows)
    ctx.check("SENS-01", "every configured scenario has results",
              set(S.scenario) == {sc["id"] for sc in scenarios})
    ctx.check("SENS-02", "reference ranges are finite and ordered",
              bool(np.isfinite(S[["observed_mean_dD", "reference_q025", "reference_q975"]]).all().all()
                   and (S.reference_q025 <= S.reference_q975).all()))
    ctx.save_table(S, "sensitivity.csv", "each scenario: observed mean dD of the selected pairs against R1 / R2 "
                   "(model-based reference percentiles)")
    prim = S[S["scenario"] == "S00_primary"].set_index(["origin", "variant"])["verdict"]
    same = S[S["scenario"] != "S00_primary"].apply(
        lambda r: prim.get((r["origin"], r["variant"])) == r["verdict"] if (r["origin"], r["variant"]) in prim.index else None,
        axis=1)
    ctx.result("scenarios_same_verdict_share", round(float(same.dropna().mean()), 3), "share",
               "share of scenario rows (with a primary counterpart) whose verdict equals the primary verdict",
               "steps/22_divergence_sensitivity/sensitivity.csv")

    with ctx.step("leave one department out"):
        Y0 = scenario_matrix(series, {}, per)
        deps = list(Y0.columns)
        nd = C.budget(ss["loo_departments"])
        if nd != "all":
            deps = deps[: int(nd)]
        loo = []
        for d in deps:
            Yd = Y0.drop(columns=[d])
            for origin in ds["origins"]:
                for r in evaluate(Yd, origin, int(ds["window_months"]), int(ds["post_months"]), ds["selection"],
                                  float(ds["selection_fraction"]), "D", Bl, block, variants, f"LOO-{d}"):
                    loo.append({"dropped": d, **r})
        L = pd.DataFrame(loo)
        ctx.check("SENS-03", "every requested omitted department, origin and reference is present",
                  len(L)==len(deps)*len(ds["origins"])*len(variants) and
                  not L.duplicated(["dropped","origin","variant"]).any())
        ctx.save_table(L, "leave_one_out.csv", "primary design without each department in turn")

    with ctx.step("types"):
        ts = pd.read_parquet(C.STEPS / "18_trajectory_panel/type_series.parquet")
        ts["DATE"] = pd.to_datetime(ts["DATE"])
        thr = float(ss["types"]["min_median_count"])
        trows, annual = [], []
        for t, g in ts.groupby("MODALIDAD"):
            g21 = g[g["DATE"] >= "2021-01-01"]
            if g21.empty:
                trows.append({"type": t, "aggregation": "none", "decision": "not recorded in 2021-2025"})
                continue
            med_m = float(g21["cases"].median())
            q = TJ.aggregate(g21.rename(columns={"cases": "cases"}), "Q")
            med_q = float(q["cases"].median())
            agg = "monthly" if med_m >= thr else ("quarterly" if med_q >= thr else "annual description")
            base = {"type": t, "median_department_month": med_m, "median_department_quarter": med_q,
                    "share_department_months_zero": float((g21["cases"] == 0).mean()), "aggregation": agg}
            if agg == "annual description":
                a = TJ.aggregate(g21, "Y")
                a["rate"] = a["cases"] / a["pop"] * per
                for y, gy in a.groupby(a["DATE"].dt.year):
                    annual.append({"type": t, "year": int(y), "departments_with_zero": int((gy["cases"] == 0).sum()),
                                   "median_rate": float(gy["rate"].median()), "max_rate": float(gy["rate"].max()),
                                   "total_cases": int(gy["cases"].sum())})
                trows.append({**base, "decision": "too few cases for monthly or quarterly trajectories: annual "
                                                  "description only (types_annual.csv)"})
                continue
            if agg == "monthly":
                Yt = g.assign(y=np.log1p(g["rate"])).pivot(index="DATE", columns="REGION", values="y").sort_index()
                w_, p_, blk = int(ds["window_months"]), int(ds["post_months"]), block
            else:
                qa = TJ.aggregate(g, "Q")
                qa["y"] = np.log1p(qa["cases"] / qa["pop"] * per)
                Yt = qa.pivot(index="DATE", columns="REGION", values="y").sort_index()
                w_, p_, blk = int(ds["window_months"]) // 3, int(ds["post_months"]) // 3, 1
            for origin in ds["origins"]:
                for r in evaluate(Yt, origin, w_, p_, ds["selection"], float(ds["selection_fraction"]), "D", B, blk,
                                  variants, f"type-{t}"):
                    trows.append({**base, "decision": f"{agg} trajectories with the reference comparison", **r})
        ctx.save_table(pd.DataFrame(trows), "types.csv", "per type: aggregation chosen by the count rule and, when "
                       "possible, the divergence of the selected pairs against R1 / R2")
        ctx.save_table(pd.DataFrame(annual), "types_annual.csv", "annual description of the types too sparse for trajectories")


if __name__ == "__main__":
    raise SystemExit(run_stage("22_divergence_sensitivity", main, RESULTS_VERSION))

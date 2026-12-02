# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 18 · Departmental monthly series for the divergence extension (DQ0).

Builds y = log(1 + registered cases per 100,000 inhabitants) per department and
month from the stage-02 panel (department x type x month cells with states
observed / zero / not_recorded / residual), and audits what the extension relies on:

* 25 territorial units, Lima as one unit and Callao separate (TJ-01);
* one row per department and month, no duplicates (TJ-02);
* rate = cases / population x 100,000 and population constant within a year and equal
  to population_total.csv (TJ-03, TJ-07);
* every month January 2018 - December 2025 present for every department (TJ-04);
  2026 is partial (January-March) and excluded (TJ-05);
* the department totals conserve the cases of the recorded cells (TJ-06);
* the states of the cells in the study windows (2021-2025) and the retired types.

It also writes the leakage audit of the variables of stages 04 and 12 (computed on
2018-2023, so none of them is reused) and the population-vintage limitation, and
reproduces the exploratory diagnostic of 2026-11-26 (log monthly rate, RMS gap,
2021-2022 vs 2023-2025 and 2021 vs 2022), recording whether its numbers match.
That diagnostic stays exploratory: it is not used by stages 19-23.
"""

from __future__ import annotations

import itertools

import _common as C
import _trajectory as TJ
import numpy as np
import pandas as pd
from _stage import run_stage

RESULTS_VERSION = 2
DIAGNOSTIC = {"closest10_pre": 0.109, "closest10_post": 0.167, "all_pre": 0.410, "all_post": 0.419,
              "placebo_pre": 0.095, "placebo_post": 0.139, "spearman_pre_post": 0.827, "spearman_pre_2025": 0.691}


def reproduce_diagnostic(states: pd.DataFrame) -> dict:
    """The 2026-11-26 computation, as it was run: all cells of the panel, log (not log1p) monthly rate."""
    from scipy.stats import spearmanr
    p = states.copy()
    p["DATE"] = pd.to_datetime(p["DATE"])
    m = p.groupby(["REGION", "DATE"]).agg(c=("TOTAL_CASOS", "sum"), pop=("POP", "first")).reset_index()
    m["rate"] = m["c"] / m["pop"] * 1e5
    w = m[m["DATE"] < "2026-01-01"].pivot(index="DATE", columns="REGION", values="rate")
    L = np.log(w)
    pre = L.loc["2021":"2022"]
    regs = list(w.columns)
    pairs = list(itertools.combinations(regs, 2))

    def d(a, b, X):
        return float(np.sqrt(((X[a] - X[b]) ** 2).mean()))

    D = pd.DataFrame([{"pre": d(a, b, pre), **{y: d(a, b, L.loc[str(y)]) for y in (2023, 2024, 2025)}} for a, b in pairs])
    D["post"] = D[[2023, 2024, 2025]].mean(axis=1)
    c = D[D["pre"] <= D["pre"].quantile(0.1)]
    E = pd.DataFrame([{"pre": d(a, b, L.loc["2021"]), "post": d(a, b, L.loc["2022"])} for a, b in pairs])
    cq = E[E["pre"] <= E["pre"].quantile(0.1)]
    return {"closest10_pre": c["pre"].mean(), "closest10_post": c["post"].mean(), "all_pre": D["pre"].mean(),
            "all_post": D["post"].mean(), "placebo_pre": cq["pre"].mean(), "placebo_post": cq["post"].mean(),
            "spearman_pre_post": float(spearmanr(D["pre"], D["post"])[0]),
            "spearman_pre_2025": float(spearmanr(D["pre"], D[2025])[0]), "n_pairs": len(D), "n_closest": len(c)}


def main(ctx) -> None:
    dv = C.DIVERGENCE
    sc = dv["series"]
    end = pd.Timestamp(sc["study_end"] + "-01")
    st = pd.read_parquet(C.STEPS / "02_population_rates/panel_states.parquet")
    st["DATE"] = pd.to_datetime(st["DATE"])

    with ctx.step("series"):
        full = TJ.build_series(st, value=sc["value"], missing=sc["missing"], include_residual=sc["include_residual"],
                               types=sc["types"], per=float(sc["per"]))
        variants = {
            "impute_past": TJ.build_series(st, missing="impute_past", per=float(sc["per"])),
            "with_residual": TJ.build_series(st, include_residual=True, per=float(sc["per"])),
            "psych_phys": TJ.build_series(st, types="psych_phys", per=float(sc["per"])),
        }
        series = full[full["DATE"] <= end].copy()
        for k, v in variants.items():
            series = series.merge(v[v["DATE"] <= end][["REGION", "DATE", "cases"]].rename(columns={"cases": f"cases_{k}"}),
                                  on=["REGION", "DATE"], how="left")
        ctx.save_table(series, "series.parquet",
                       "department x month: cases, population, rate per 100,000, y = log1p(rate); variant cases "
                       "(inferred zeros imputed from the past, residual types included, psychological + physical only)")
        tseries = st[st["STATE"].isin(["observed", "zero"]) & (st["DATE"] <= end)].copy()
        tseries = tseries.groupby(["REGION", "MODALIDAD", "DATE"]).agg(cases=("TOTAL_CASOS", "sum"),
                                                                     pop=("POP", "first")).reset_index()
        tseries["rate"] = tseries["cases"] / tseries["pop"] * float(sc["per"])
        ctx.save_table(tseries, "type_series.parquet", "department x type x month (recorded cells only)")

    with ctx.step("checks"):
        regs = sorted(series["REGION"].unique())
        ctx.check("TJ-01", "25 territorial units, Lima unified and Callao separate",
                  len(regs) == 25 and "LIMA" in regs and "CALLAO" in regs and not any("METROPOLITANA" in r for r in regs),
                  f"{len(regs)} units")
        dup = int(series.duplicated(["REGION", "DATE"]).sum())
        ctx.check("TJ-02", "one row per department and month", dup == 0, f"{dup} duplicates")
        err = float((series["rate"] - series["cases"] / series["pop"] * float(sc["per"])).abs().max())
        ctx.check("TJ-03", "rate = cases / population x 100,000", err < 1e-9, f"max abs error {err:.2e}")
        months = series.groupby("REGION")["DATE"].nunique()
        expected = len(pd.date_range("2018-01-01", end, freq="MS"))
        ctx.check("TJ-04", f"{expected} months (2018-01 to {end:%Y-%m}) for every department",
                  bool((months == expected).all()), f"min {months.min()}, max {months.max()}")
        part = st[st["DATE"] > end]["DATE"].nunique()
        ctx.check("TJ-05", "2026 is partial and excluded from every series", part < 12 and series["DATE"].max() <= end,
                  f"{part} months of {end.year + 1} in the panel, none used")
        rec = st[st["STATE"].isin(["observed", "zero"]) & (st["DATE"] <= end)]["TOTAL_CASOS"].sum()
        ctx.check("TJ-06", "department totals conserve the cases of the recorded cells",
                  abs(rec - series["cases"].sum()) < 1e-6, f"{rec:,.0f} cases")
        popf = pd.read_csv(C.population_files()["files"]["total"])
        popf["REGION"] = popf["DEPARTMENT"].map(C.fold)
        pm = series.assign(YEAR=series["DATE"].dt.year).groupby(["REGION", "YEAR"])["pop"].agg(["nunique", "first"])
        chk = pm.reset_index().merge(popf[["REGION", "YEAR", "POPULATION"]], on=["REGION", "YEAR"], how="left")
        ok = bool((chk["nunique"] == 1).all() and np.allclose(chk["first"], chk["POPULATION"]))
        ctx.check("TJ-07", "population constant within a year and equal to population_total.csv", ok,
                  f"{int(chk['POPULATION'].isna().sum())} department-years without a match")

    with ctx.step("audit"):
        win = st[(st["DATE"] >= "2021-01-01") & (st["DATE"] <= end)]
        states_tab = win.groupby(["MODALIDAD", "STATE"]).size().unstack(fill_value=0)
        ms = pd.read_csv(C.STEPS / "02_population_rates/modality_states.csv")
        mon = series.groupby("DATE")["rate"].agg(["min", "median", "max"])
        audit = {
            "unit": "department (24 departments with Lima as one unit, plus Callao) x calendar month",
            "departments": [str(r) for r in regs],
            "period_used": f"2018-01 to {end:%Y-%m} (2026 partial: {part} months, never used)",
            "series": ("y = log(1 + r), r = registered cases per 100,000 inhabitants in the month; department total of the "
                       "types recorded in that month (not_recorded and residual cells excluded; inferred zeros = 0)"),
            "monthly_rate_range": {"min": float(mon["min"].min()), "median": float(series["rate"].median()),
                                   "max": float(mon["max"].max())},
            "units_of_distance": ("differences of log(1 + rate); with monthly rates of this size a gap of 0.10 means one "
                                  "rate is about 10.5 % higher than the other; a relative increase of a distance is not an "
                                  "increase of violence or of cases"),
            "cell_states_2021_2025": {str(k): {str(c): int(v) for c, v in row.items()} for k, row in states_tab.iterrows()},
            "retired_types": {str(r.MODALIDAD): str(r.discontinued_from) for r in ms.itertuples()
                              if isinstance(r.discontinued_from, str) and r.discontinued_from},
            "population": {"source": " ".join(str(C.CONFIG["population"].get("source", "")).split()),
                           "denominator": "total population projected at 30 June, one value per department-year",
                           "vintage_limitation": ("only the current vintage of the INEI projections is available, not the "
                                                  "projections published before each origin: every exercise is "
                                                  "retrospective, not a reproduction of real-time operation")},
            "leakage_audit_of_earlier_stages": {
                "04_features_split": "scaling, PCA and TASA_MAX fitted on 2018-2023: not reused",
                "05_cluster_competition": "partitions of department x month x type cells fitted on 2018-2023: not reused; "
                                          "they are not trajectory clusters",
                "12_forecast_models": "cell-level models and their hyperparameters fitted with 2018-2023 targets: not reused; "
                                      "stage 21 refits every family at every origin",
                "02_population_rates": (f"type states inferred only through {C.CONFIG['panel']['state_fit_end']}, "
                                        "before the evaluated origins; raw-future perturbation tested in stage 02. "
                                        "Inferred dates, not official retirement dates. Earlier training history is "
                                        "reconstructed with this frozen taxonomy, available at model fitting."),
            },
            "type_coverage_2021_2025": {str(k): float(v) for k, v in
                                        (win[win["STATE"] == "zero"].groupby("MODALIDAD").size()
                                         / win.groupby("MODALIDAD").size()).fillna(0).round(4).items()},
        }
        ctx.save_yaml(audit, "audit.yaml", "units, period, states, denominators and leakage audit of the extension")

    with ctx.step("exploratory diagnostic"):
        got = reproduce_diagnostic(st)
        rows = {k: {"claimed": v, "reproduced": round(float(got[k]), 4), "match_3dp": abs(round(float(got[k]), 3) - v) < 0.0015}
                for k, v in DIAGNOSTIC.items()}
        rep = {"status": "exploratory, computed on 2026-11-26 before the protocol; not used by stages 19-23",
               "definition": ("log (not log1p) of the monthly rate of all panel cells (residual reports included); "
                              "RMS gap 2021-2022 vs mean of the yearly RMS gaps 2023, 2024, 2025; closest 10 % by the "
                              "pandas quantile rule; 2021 vs 2022 with the same rule"),
               "values": rows, "n_pairs": got["n_pairs"], "n_closest": got["n_closest"],
               "all_match": all(r["match_3dp"] for r in rows.values()),
               "why_not_evidence": ("the 2021 -> 2022 comparison of two observed years cannot separate regression to the "
                                    "mean from real divergence and the two percentages refer to different windows; the "
                                    "extension uses the reference simulation of stage 20 instead")}
        ctx.save_json(rep, "diagnostic_reproduction.json", "reproduction of the exploratory diagnostic (not evidence)")
        if not rep["all_match"]:
            ctx.note("the exploratory diagnostic was not reproduced exactly: see diagnostic_reproduction.json")
    ctx.result("departments", len(regs), "units", "territorial units", "steps/18_trajectory_panel/series.parquet")
    ctx.result("months", int(expected), "months", "complete months used (2018-2025)", "steps/18_trajectory_panel/series.parquet")
    ctx.result("diagnostic_reproduced", bool(rep["all_match"]), "", "exploratory diagnostic reproduced to 3 decimals",
               "steps/18_trajectory_panel/diagnostic_reproduction.json")


if __name__ == "__main__":
    raise SystemExit(run_stage("18_trajectory_panel", main, RESULTS_VERSION))

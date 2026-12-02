# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 03 · Annual totals, composition by type, cell states, seasonality and load distribution.

Answers RQ0 and RQ3 (what the data look like before any model, and where the
recording changed). CANTIDAD counts registered cases, never persons or victims. The
composition table (registered cases per type and year) and the national monthly
series per type make the 2019 reclassification and the retired types visible;
the state table says how many cells are observed, zero, not recorded or
residual each year.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import _common as C
import _data as D
from _stage import run_stage

RESULTS_VERSION = 4


def main(ctx) -> None:
    panel = D.load_panel()
    states = D.load_states()
    end_year = int(C.CONFIG["data"]["period"]["end"][:4])
    hist = panel[panel["YEAR"] < end_year]
    src = "steps/03_descriptives/"

    with ctx.step("annual totals"):
        annual = (states.groupby("YEAR").agg(cases=("TOTAL_CASOS", "sum"), records=("NUM_REGISTROS", "sum"),
                                             months=("MONTH", "nunique")).reset_index())
        annual["complete_year"] = annual["months"] == 12
        annual["change_pct"] = annual["cases"].pct_change() * 100
        ctx.save_table(annual, "annual_totals.csv", "registered cases and district rows per year (all states)")
        for y, c in zip(annual["YEAR"], annual["cases"]):
            ctx.result(f"cases_{int(y)}", int(c), "cases", f"registered cases in {int(y)}", src + "annual_totals.csv")
        full = annual[annual["complete_year"]]
        ctx.result("peak_year", int(full.loc[full["cases"].idxmax(), "YEAR"]), "year", "year with most registered cases",
                   src + "annual_totals.csv")

    with ctx.step("composition and states"):
        comp = states.pivot_table(index="YEAR", columns="MODALIDAD", values="TOTAL_CASOS", aggfunc="sum").fillna(0)
        comp_long = comp.reset_index().melt(id_vars="YEAR", var_name="MODALIDAD", value_name="cases")
        comp_long["share_pct"] = 100 * comp_long["cases"] / comp_long.groupby("YEAR")["cases"].transform("sum")
        ctx.save_table(comp_long, "type_distribution.csv", "registered cases and share of each type per year (composition)")
        monthly = states.groupby(["DATE", "MODALIDAD"], as_index=False)["TOTAL_CASOS"].sum()
        ctx.save_table(monthly, "type_monthly_national.csv", "national monthly registered cases per type (shows the 2019 reclassification)")
        st = states.groupby(["YEAR", "STATE"]).size().unstack(fill_value=0).reset_index()
        ctx.save_table(st, "cell_states_by_year.csv", "cells per state and year (observed, zero, not_recorded, residual)")
        types = hist.groupby("MODALIDAD")["TOTAL_CASOS"].sum().sort_values(ascending=False)
        ctx.result("top2_types_share_pct", float(100 * types.head(2).sum() / types.sum()), "%",
                   "share of the two largest types 2018-2025", src + "type_distribution.csv")

    with ctx.step("seasonality"):
        seas = states[states["YEAR"] < end_year].groupby(["YEAR", "MONTH"], as_index=False)["TOTAL_CASOS"].sum()
        seas["share_of_year"] = seas["TOTAL_CASOS"] / seas.groupby("YEAR")["TOTAL_CASOS"].transform("sum")
        ctx.save_table(seas, "seasonality.csv", "registered cases per year and month")
        ctx.result("peak_month", int(seas.groupby("MONTH")["share_of_year"].mean().idxmax()), "month",
                   "month with the largest mean share of annual registered cases", src + "seasonality.csv")

    with ctx.step("load distribution"):
        dist = {"basis_note": "counts always; rates only when the primary denominator exists"}
        for name, col in (("counts", "TOTAL_CASOS"), ("rates", "TASA_100K")):
            v = hist[col].dropna().to_numpy()
            if len(v) == 0:
                dist[name] = {"available": False}
                continue
            dist[name] = {"available": True, "n": int(len(v)), "mean": float(v.mean()), "median": float(np.median(v)),
                          "p95": float(np.percentile(v, 95)), "max": float(v.max()),
                          "skewness": float(pd.Series(v).skew()), "log_skewness": float(pd.Series(np.log1p(v)).skew())}
        ctx.save_json(dist, "rate_distribution.json", "distribution of the monthly cell load (counts, and rates if available)")
        ctx.result("cases_median_cell", dist["counts"]["median"], "cases", "median registered cases per observed cell",
                   src + "rate_distribution.json")
        if dist["rates"]["available"]:
            ctx.result("rate_median", dist["rates"]["median"], "registered cases per 100,000 inhabitants", "median monthly cell rate", src + "rate_distribution.json")


if __name__ == "__main__":
    raise SystemExit(run_stage("03_descriptives", main, RESULTS_VERSION))

# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 02 · Denominator compatible with the scope, panel with zero / absent / discontinued states, rates.

Answers RQ0, and prepares RQ1 and RQ3.

Observation 3, denominator. The cases cover women AND family-group members
(Law 30364) and carry no sex or age of the victim, so the primary denominator
is the total population of the department-year (config.yaml
`population.primary`; INEI projection at 30 June). The file is checked by
hash, row count and complete department x year coverage. TASA_100K means
registered cases per 100,000 inhabitants, never a share of victims or of
unique persons. If its file is absent the
rate analysis is INCOMPLETE: TASA_100K stays empty, `denominator_status.json`
says why, every later stage runs on counts and labels its outputs with
basis = counts. No rate is imputed and no other population is substituted.

Observation 4, cell states. For every department x type x month of the period:

* observed       a row exists (CANTIDAD >= 1);
* zero           no row, and the type is in the recording system that month;
* not_recorded   no row, and the type is outside the system (before its first
                 national month or after it was discontinued);
* residual       a row exists for a type already discontinued (late
                 registrations of a retired category): kept, flagged, and
                 excluded from clustering and forecasting.

A type is discontinued from the first month after which its national monthly
count stays below `panel.discontinue_share` of its median over the previous
`panel.discontinue_window` months for every remaining month (the Nov-Dec 2019
reclassification of "violencia fisica y psicologica" is detected this way).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import _common as C
import _data as D
from _stage import run_stage

RESULTS_VERSION = 5


def read_population(path) -> pd.DataFrame:
    pop = pd.read_csv(path)
    pop.columns = [C.fold(c).replace(" ", "_") for c in pop.columns]
    for col in ("DEPARTMENT", "YEAR", "POPULATION"):
        if col not in pop.columns:
            raise RuntimeError(f"{path.name} lacks column {col}; columns are {list(pop.columns)}")
    pop["REGION"] = D.normalise_department(pop["DEPARTMENT"])
    pop["YEAR"] = pd.to_numeric(pop["YEAR"]).astype(int)
    pop["POPULATION"] = pd.to_numeric(pop["POPULATION"], errors="raise")
    if pop.duplicated(["REGION", "YEAR"]).any():
        raise ValueError("Duplicate department-year population rows: reconcile units before loading")
    if not np.isfinite(pop["POPULATION"]).all() or (pop["POPULATION"] <= 0).any():
        raise ValueError("Population must be finite and positive")
    return pop[["REGION", "YEAR", "POPULATION"]]


def modality_states(rec: pd.DataFrame, months: pd.PeriodIndex) -> pd.DataFrame:
    pc = C.CONFIG["panel"]
    cutoff = pd.Period(pc["state_fit_end"], "M")
    periods = pd.PeriodIndex.from_fields(year=rec["YEAR"], month=rec["MONTH"], freq="M")
    rec = rec.loc[periods <= cutoff]
    months = months[months <= cutoff]
    nat = (rec.assign(P=pd.PeriodIndex.from_fields(year=rec["YEAR"], month=rec["MONTH"], freq="M"))
              .groupby(["MODALIDAD", "P"])["CANTIDAD"].sum().unstack(0).reindex(months).fillna(0))
    rows = []
    for m in nat.columns:
        s = nat[m].to_numpy()
        first = int(np.flatnonzero(s > 0)[0])
        disc = None
        w = pc["discontinue_window"]
        for t in range(first + 1, len(s)):
            ref = np.median(s[max(first, t - w):t])
            if ref > 0 and np.all(s[t:] < pc["discontinue_share"] * ref):
                disc = t
                break
        rows.append({"MODALIDAD": m, "first_month": str(months[first]),
                     "discontinued_from": str(months[disc]) if disc is not None else None,
                     "last_active_month": str(months[disc - 1]) if disc is not None else str(months[-1]),
                     "reports_before": int(s[:disc].sum()) if disc is not None else int(s.sum()),
                     "residual_reports_after": int(s[disc:].sum()) if disc is not None else 0,
                     "median_last_12_active": float(np.median(s[max(first, (disc or len(s)) - 12):(disc or len(s))]))})
    return pd.DataFrame(rows)


def main(ctx) -> None:
    pc = C.CONFIG["population"]
    period = C.CONFIG["data"]["period"]
    months = pd.period_range(period["start"], period["end"], freq="M")
    rec = D.load_records()
    src = "steps/02_population_rates/"

    with ctx.step("denominator"):
        pf = C.population_files()
        status = {"primary": pf["primary"], "rates_available": pf["rates_available"],
                  "files": {k: {"path": str(p.name), "present": pf["present"][k]} for k, p in pf["files"].items()},
                  "justification": " ".join(pc["justification"].split()), "scope": C.CONFIG["scope"]["victims"]}
        pops = {}
        if pf["rates_available"]:
            ppath = pf["files"][pf["primary"]]
            psha = C.sha256_file(ppath)
            status.update({"source": " ".join(pc.get("source", "").split()), "sha256": psha,
                           "rate_meaning": pc.get("rate_meaning")})
            pinned = (pc.get("sha256") or {}).get(pf["primary"])
            if pinned:
                ctx.check("RATE-00", "population file SHA-256 equals config.yaml population.sha256", psha == pinned, psha)
            raw_pop = pd.read_csv(ppath)
            exp_rows = (pc.get("expected_rows") or {}).get(pf["primary"])
            if exp_rows:
                ctx.check("RATE-03", f"{exp_rows} population rows", len(raw_pop) == exp_rows, f"{len(raw_pop)} rows")
            for kind in ("total", "female"):
                if pf["present"].get(kind):
                    pops[kind] = read_population(pf["files"][kind])
            need = rec[["REGION", "YEAR"]].drop_duplicates()
            prim = pops[pf["primary"]] if pf["primary"] in pops else read_population(pf["files"][pf["primary"]])
            miss = need.merge(prim, on=["REGION", "YEAR"], how="left")
            miss = miss[miss["POPULATION"].isna()]
            ctx.check("RATE-01", "every department-year has a primary denominator", miss.empty,
                      "missing: " + ", ".join(f"{r.REGION} {r.YEAR}" for r in miss.head(10).itertuples()))
            ctx.check("RATE-02", "denominators are positive", bool((prim["POPULATION"] > 0).all()))
            years = range(int(period["start"][:4]), int(period["end"][:4]) + 1)
            grid = pd.MultiIndex.from_product([sorted(rec["REGION"].unique()), years], names=["REGION", "YEAR"])
            gaps = grid.difference(pd.MultiIndex.from_frame(prim[["REGION", "YEAR"]]))
            ctx.check("RATE-04", "population for every department and every year of the period", len(gaps) == 0,
                      f"{len(gaps)} department-years missing")
            extra = sorted(set(prim["REGION"]) - set(rec["REGION"]))
            ctx.check("RATE-05", "population units match the territorial units of the cases", not extra, f"extra: {extra or 'none'}")
            status["department_years_matched"] = int(len(need) - len(miss))
            ctx.save_table(prim.sort_values(["REGION", "YEAR"]), "denominator.csv", f"{pf['primary']} population per department-year")
        else:
            ctx.note(pf["missing_message"])
            ctx.skip("RATE-01", "every department-year has a primary denominator", pf["missing_message"])
            status["incomplete_reason"] = pf["missing_message"]
        ctx.save_json(status, "denominator_status.json", "which denominator is used, why, and whether rates are complete")
        ctx.result("rates_available", bool(pf["rates_available"]), "", "rate analysis complete (primary denominator present)",
                   src + "denominator_status.json", primary=pf["primary"])

    with ctx.step("type states"):
        ms = modality_states(rec, months)
        perturbed = rec.copy()
        rec_periods = pd.PeriodIndex.from_fields(year=rec.YEAR, month=rec.MONTH, freq="M")
        perturbed.loc[rec_periods > pd.Period(C.CONFIG["panel"]["state_fit_end"], "M"), "CANTIDAD"] = 10**9
        ctx.check("PANEL-03", "state inference is unchanged when future raw counts are replaced",
                  ms.equals(modality_states(perturbed, months)))
        unknown = set(rec["MODALIDAD"]) - set(ms["MODALIDAD"])
        if unknown:
            raise ValueError(f"New modalities after state_fit_end require an explicit state policy: {sorted(unknown)}")
        ms["state_fit_end"] = C.CONFIG["panel"]["state_fit_end"]
        ms["status_evidence"] = "inferred from pre-forecast history, not an official discontinuation date"
        ctx.check("PANEL-02", "state classification cutoff precedes forecast training",
                  pd.Period(C.CONFIG["panel"]["state_fit_end"], "M") < pd.Period(C.CONFIG["forecast"]["train_start"], "M"))
        ctx.save_json({"absence_policy": C.CONFIG["panel"]["absence_policy"],
                       "note": C.CONFIG["panel"]["absence_note"],
                       "state_fit_end": C.CONFIG["panel"]["state_fit_end"],
                       "clustering_universe": "observed cells; compare inclusion of assumed zeros in stage 08",
                       "forecast_universe": "eligible cells; strict missing sensitivity in stage 12"},
                      "absence_policy.json", "explicit assumptions, frozen state cutoff and sensitivity outputs")
        ctx.save_table(ms, "modality_states.csv", "first month, discontinuation and residual cases of each type")
        disc = ms[ms["discontinued_from"].notna()]
        ctx.result("types_discontinued", {r.MODALIDAD: r.discontinued_from for r in disc.itertuples()}, "",
                   "types that stopped being recorded, with the first month outside the system", src + "modality_states.csv")
        ctx.result("residual_reports_after_discontinuation", int(disc["residual_reports_after"].sum()), "cases",
                   "cases registered under a type after its discontinuation", src + "modality_states.csv")

    with ctx.step("panel with states"):
        obs = (rec.groupby(D.KEYS, as_index=False)
                  .agg(TOTAL_CASOS=("CANTIDAD", "sum"), NUM_REGISTROS=("CANTIDAD", "size"),
                       PROM_CASOS=("CANTIDAD", "mean"), MAX_CASOS=("CANTIDAD", "max")))
        regions = sorted(rec["REGION"].unique())
        grid = pd.MultiIndex.from_product([regions, ms["MODALIDAD"], months], names=["REGION", "MODALIDAD", "P"]).to_frame(index=False)
        grid["YEAR"], grid["MONTH"] = grid["P"].dt.year, grid["P"].dt.month
        full = grid.merge(obs, on=D.KEYS, how="left")
        info = ms.set_index("MODALIDAD")
        first = full["MODALIDAD"].map(lambda m: pd.Period(info.loc[m, "first_month"], "M"))
        disc_from = full["MODALIDAD"].map(lambda m: pd.Period(info.loc[m, "discontinued_from"], "M")
                                          if info.loc[m, "discontinued_from"] else pd.Period("2999-12", "M"))
        in_system = (full["P"] >= first) & (full["P"] < disc_from)
        has_row = full["TOTAL_CASOS"].notna()
        full["STATE"] = np.select([has_row & in_system, has_row & ~in_system, ~has_row & in_system],
                                  ["observed", "residual", "zero"], default="not_recorded")
        zero = full["STATE"] == "zero"
        full["ZERO_INFERRED"] = zero
        full.loc[zero, ["TOTAL_CASOS", "NUM_REGISTROS"]] = 0
        full["DATE"] = full["P"].dt.to_timestamp()
        full = full.drop(columns="P")
        ctx.check("PANEL-01", "panel conserves every registered case", int(full["TOTAL_CASOS"].sum()) == int(rec["CANTIDAD"].sum()))
        counts = full["STATE"].value_counts().to_dict()
        ctx.note(f"cell states: {counts}")
        if pf["rates_available"]:
            full = full.merge(prim.rename(columns={"POPULATION": "POP"}), on=["REGION", "YEAR"], how="left")
            full["TASA_100K"] = full["TOTAL_CASOS"] / full["POP"] * pc["per"]
            if "female" in pops and pf["primary"] != "female":
                f = pops["female"].rename(columns={"POPULATION": "POP_FEMALE"})
                full = full.merge(f, on=["REGION", "YEAR"], how="left")
                full["TASA_100K_FEMALE"] = full["TOTAL_CASOS"] / full["POP_FEMALE"] * pc["per"]
        else:
            full["POP"] = np.nan
            full["TASA_100K"] = np.nan
        ctx.save_table(full, "panel_states.parquet", "every department x type x month with its state (observed/zero/not_recorded/residual)")
        panel = full[full["STATE"] == "observed"].drop(columns="STATE").reset_index(drop=True)
        ctx.save_table(panel, "panel_rates.parquet", "observed cells (state = observed) with counts and, if available, rates")
        end_year = int(period["end"][:4])
        hist = panel[panel["YEAR"] < end_year]
        ctx.result("panel_rows", int(len(hist)), "cells", f"observed cells 2018-{end_year - 1}", src + "panel_rates.parquet")
        ctx.result("cell_states", {k: int(v) for k, v in counts.items()}, "cells", "cells per state, whole period",
                   src + "panel_states.parquet")
        pairs = hist[["REGION", "MODALIDAD"]].drop_duplicates()
        ctx.result("pairs_total", int(len(pairs)), "pairs", "department-type pairs with observed cells", src + "panel_rates.parquet")
        for y in (2024, 2025):
            ctx.result(f"pairs_active_{y}", int(hist.loc[hist["YEAR"] == y, ["REGION", "MODALIDAD"]].drop_duplicates().shape[0]),
                       "pairs", f"pairs with at least one report in {y}", src + "panel_rates.parquet")


if __name__ == "__main__":
    raise SystemExit(run_stage("02_population_rates", main, RESULTS_VERSION))

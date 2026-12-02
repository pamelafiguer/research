# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 01 · Load the official MININTER file, verify hash, period and totals, record what a row is.

Answers RQ0. Observation 1: the analysed file must be the official January 2018
- March 2026 cut; its SHA-256, first and last month, months present and case
totals are compared with config.yaml (`data.sha256`, `data.period`,
`data.expected`) and any mismatch fails a check. Observation 2: what a record
represents is written to data_dictionary.yaml from config.yaml `scope` together
with what the data show (CANTIDAD is never 0, so a missing row is either a zero
or a type not being recorded; stage 02 separates the two).

Headers are mapped by name (accents and BOM folded); there is no positional
fallback. Lima Metropolitana + Lima Region -> LIMA and
"PROV. CONST. DEL CALLAO" -> CALLAO, as in the INEI denominator.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import _common as C
import _data as D
from _stage import run_stage

RESULTS_VERSION = 4


def main(ctx) -> None:
    dc = C.CONFIG["data"]
    with ctx.step("read and fingerprint"):
        path = C.require_csv()
        raw, meta = D.read_raw_records(path)
        sha = C.sha256_file(path)
        exp = dc.get("expected") or {}
        if dc.get("sha256"):
            ctx.check("QC-00", "SHA-256 equals config.yaml data.sha256", sha == dc["sha256"], sha)
        else:
            ctx.skip("QC-00", "SHA-256 equals config.yaml data.sha256", f"no hash pinned; found {sha}")
        ctx.result("rows_raw", int(len(raw)), "rows", "rows in the MININTER CSV", "data/raw", sha256=sha)
        if exp:
            ctx.check("QC-01", f"{exp['rows']} rows", len(raw) == exp["rows"], f"{len(raw)} rows")

    with ctx.step("types and ranges"):
        df = raw.copy()
        for col in ("YEAR", "MONTH", "CANTIDAD"):
            df[col] = pd.to_numeric(df[col].astype(str).str.strip(), errors="coerce")
        n0 = len(df)
        null_key = df[["MODALIDAD", "YEAR", "MONTH", "DPTO_HECHO", "CANTIDAD"]].isna().any(axis=1)
        bad_month = ~df["MONTH"].between(1, 12)
        bad_count = df["CANTIDAD"] <= 0
        dup = df.duplicated()
        excluded = {"null_key": int(null_key.sum()), "month_out_of_range": int((bad_month & ~null_key).sum()),
                    "non_positive_count": int((bad_count & ~null_key).sum()), "exact_duplicates": int(dup.sum())}
        df = df[~(null_key | bad_month | bad_count | dup)].copy()
        df["YEAR"] = df["YEAR"].astype(int)
        df["MONTH"] = df["MONTH"].astype(int)
        df["CANTIDAD"] = df["CANTIDAD"].astype(int)
        if "UBIGEO_HECHO" in df:
            df["UBIGEO_HECHO"] = df["UBIGEO_HECHO"].astype(str).str.strip().str.zfill(6)
        ctx.check("QC-02", "no record excluded by integrity rules", len(df) == n0, f"{n0 - len(df)} excluded: {excluded}")

    with ctx.step("period and totals"):
        ym = df["YEAR"] * 100 + df["MONTH"]
        first, last = f"{ym.min() // 100}-{ym.min() % 100:02d}", f"{ym.max() // 100}-{ym.max() % 100:02d}"
        months = pd.period_range(dc["period"]["start"], dc["period"]["end"], freq="M")
        present = set(zip(df["YEAR"], df["MONTH"]))
        missing = [str(p) for p in months if (p.year, p.month) not in present]
        ctx.check("QC-03", f"period {dc['period']['start']} .. {dc['period']['end']}",
                  first == dc["period"]["start"] and last == dc["period"]["end"], f"file covers {first} .. {last}")
        ctx.check("QC-04", "every month of the period present", not missing, f"missing: {missing or 'none'}")
        end_year = int(dc["period"]["end"][:4])
        tot = int(df["CANTIDAD"].sum())
        hist = int(df.loc[df["YEAR"] < end_year, "CANTIDAD"].sum())
        last_y = int(df.loc[df["YEAR"] == end_year, "CANTIDAD"].sum())
        detail = f"total {tot:,}, 2018-{end_year - 1} {hist:,}, {end_year} {last_y:,}"
        if exp:
            ctx.check("QC-05", "report totals equal config.yaml data.expected",
                      (tot, hist, last_y) == (exp["cases_total"], exp["cases_2018_2025"], exp["cases_2026"]), detail)
        else:
            ctx.skip("QC-05", "report totals equal config.yaml data.expected", f"no expected totals; found {detail}")
        cov = (df.groupby("YEAR").agg(rows=("CANTIDAD", "size"), cases=("CANTIDAD", "sum"),
                                      months=("MONTH", "nunique"), types=("MODALIDAD", "nunique"),
                                      districts=("UBIGEO_HECHO", "nunique")).reset_index())
        ctx.save_table(cov, "coverage_by_year.csv", "rows, registered cases, months, types and districts per year")
        src = "steps/01_data_qc/coverage_by_year.csv"
        months_last = sorted(m for y, m in present if y == end_year)
        ctx.result("period", f"{first}..{last}", "", "months covered by the file", src)
        ctx.result("cases_2018_2025", hist, "cases", f"registered cases 2018-{end_year - 1}", src)
        ctx.result("cases_2026", last_y, "cases", f"registered cases in {end_year}, months {months_last}", src)
        ctx.result("rows_2018_2025", int((df["YEAR"] < end_year).sum()), "rows", f"rows 2018-{end_year - 1}", src)

    with ctx.step("departments and types"):
        df["DPTO_RAW"] = df["DPTO_HECHO"].map(C.fold)
        df["REGION"] = D.normalise_department(df["DPTO_HECHO"])
        df["MODALIDAD"] = df["MODALIDAD"].map(C.fold)
        n_raw_units = df["DPTO_RAW"].nunique()
        n_reg = df["REGION"].nunique()
        n_types = df["MODALIDAD"].nunique()
        ctx.check("QC-06", f"{dc['expected_departments']} departments after unifying Lima and Callao",
                  n_reg == dc["expected_departments"], f"{n_raw_units} raw units -> {n_reg}")
        ctx.check("QC-07", f"{dc['expected_types']} types", n_types == dc["expected_types"], f"{n_types} types")
        unknown = sorted(set(df["REGION"]) - set(C.CONFIG["spatial"]["coords"]))
        ctx.check("QC-08", "every department is a known territorial unit", not unknown, f"unknown: {unknown}")
        ctx.result("n_departments", int(n_reg), "departments", "analysis units", "steps/01_data_qc/data_dictionary.yaml")
        ctx.result("n_types", int(n_types), "types", "types (MODALIDAD)", "steps/01_data_qc/data_dictionary.yaml")

    with ctx.step("dictionary"):
        sc = C.CONFIG["scope"]
        mapping = df.groupby(["DPTO_RAW", "REGION"]).size().rename("rows").reset_index()
        first_last = df.groupby("MODALIDAD")["YEAR"].agg(["min", "max"]).astype(int)
        dictionary = {
            "source": {k: sc[k] for k in ("dataset", "portal", "system", "official_dictionary")},
            "unit_of_record": sc["record"],
            "CANTIDAD": " ".join(sc["cantidad"].split()),
            "dates": sc.get("dates"),
            "victims": " ".join(sc["victims"].split()),
            "title_scope_note": " ".join(sc["title_scope_note"].split()),
            "observed": {
                "rows": int(len(df)), "sha256": sha, "encoding": meta["encoding"], "header_map": meta["header_map"],
                "cantidad_min": int(df["CANTIDAD"].min()), "cantidad_max": int(df["CANTIDAD"].max()),
                "cantidad_median": float(df["CANTIDAD"].median()),
                "implication": "a department-month-type without rows is either zero cases or a type not being "
                               "recorded or an unreported observation; stage 02 uses a declared assumption, not official confirmation",
                "sum_of_cantidad_is": "a number of registered cases; it is not a number of distinct women, victims or persons",
                "department_mapping": mapping.to_dict("records"),
                "types_first_last_year": {m: {"first": int(r["min"]), "last": int(r["max"])} for m, r in first_last.iterrows()},
            },
            "excluded": excluded,
        }
        ctx.save_yaml(dictionary, "data_dictionary.yaml", "what a record and CANTIDAD represent, source and scope (observation 2)")
        if "not obtained" in sc["official_dictionary"]:
            ctx.skip("QC-09", "official data dictionary checked", sc["official_dictionary"])
        else:
            ctx.check("QC-09", "official dictionary reference supplied (contents require source verification)", bool(sc["official_dictionary"]), sc["official_dictionary"])

    with ctx.step("save"):
        keep = ["MODALIDAD", "PROV_HECHO", "DIST_HECHO", "UBIGEO_HECHO", "YEAR", "MONTH", "DPTO_RAW", "REGION", "CANTIDAD"]
        out = df[[c for c in keep if c in df.columns]].reset_index(drop=True)
        ctx.save_table(out, "records_clean.parquet", "clean MININTER records, one row per district x month x type")
        ctx.save_json({"input": str(path.name), "sha256": sha, "rows_raw": int(n0), "rows_clean": int(len(out)),
                       "excluded": excluded, "period": [first, last], "months_missing": missing,
                       "departments": sorted(df["REGION"].unique().tolist()),
                       "types": sorted(df["MODALIDAD"].unique().tolist())},
                      "data_quality.json", "integrity record: hash, period, exclusions, units and types")
        ctx.result("mean_cases_per_row", float(np.round(df["CANTIDAD"].mean(), 3)), "cases/row",
                   "mean registered cases per district-month-type row", "steps/01_data_qc/data_quality.json")


if __name__ == "__main__":
    raise SystemExit(run_stage("01_data_qc", main, RESULTS_VERSION))

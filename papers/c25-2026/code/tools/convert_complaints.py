# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Amendment F9: convert a complaints file (no modality column) to modality-record units.

    python tools/convert_complaints.py --complaints DATASET_Viol_Cont_Muj_Ene_2018_a_Jul_2026.csv \
        --hierarchy <run>/steps/24_fs_hierarchy/hierarchy_counts.parquet --out <folder> \
        --months 2026-04 2026-05 2026-06 2026-07

The frozen forecasts count modality records (one record per modality of a complaint). Files published
after March 2026 count complaints and have no modality, so only the national and departmental levels
can be scored, after conversion. Per department d, r_d = complaints / modality records summed over
January 2022 - December 2025 (complete in both files); the national ratio likewise. Writes
counts_{central,minus2sd,plus2sd}.parquet (targets / (r_d + k sd_d), k = 0, -2, +2; sd_d = standard
deviation of the monthly ratio) in the format read by tools/evaluate_prospective.py, plus
conversion_ratios.csv and vintage_check.csv (training-file months 2026 vs the same months converted).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

MAP = {"LIMA METROPOLITANA": "LIMA", "REGION LIMA": "LIMA", "PROV. CONST. DEL CALLAO": "CALLAO",
       "EL CALLAO": "CALLAO", "PROVINCIA CONSTITUCIONAL DEL CALLAO": "CALLAO"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--complaints", required=True, type=Path)
    ap.add_argument("--hierarchy", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--months", nargs="+", required=True)
    ap.add_argument("--window", nargs=2, default=["2022-01", "2025-12"])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    j = pd.read_csv(a.complaints, encoding="utf-8-sig")
    j.columns = ["PROV", "DIST", "UBIGEO", "YEAR", "MES", "DPTO", "CANT"]
    j["DEPT"] = j["DPTO"].map(lambda x: MAP.get(x, x))
    j["DATE"] = pd.to_datetime(dict(year=j["YEAR"], month=j["MES"], day=1))
    jd = j.groupby(["DATE", "DEPT"])["CANT"].sum().unstack()
    hc = pd.read_parquet(a.hierarchy)
    hd = hc[hc["level"] == "department"].pivot(index="DATE", columns="series", values="count")
    hd.columns = [c.split("|")[1] for c in hd.columns]
    hn = hc[hc["series"] == "NATIONAL"].set_index("DATE")["count"]
    if set(jd.columns) != set(hd.columns):
        raise SystemExit(f"departments differ: {set(jd.columns) ^ set(hd.columns)}")
    win = (hd.index >= pd.Timestamp(a.window[0] + "-01")) & (hd.index <= pd.Timestamp(a.window[1] + "-01"))
    jw = jd.loc[hd.index[win]]
    r = jw.sum() / hd[win].sum()
    sd = (jw / hd[win]).std()
    rn = jw.sum().sum() / hn[win].sum()
    sdn = (jw.sum(axis=1) / hn[win]).std()
    pd.DataFrame({"ratio": r, "sd_monthly": sd}).assign(national_ratio=rn, national_sd=sdn).to_csv(
        a.out / "conversion_ratios.csv")
    months = [pd.Timestamp(m + "-01") for m in a.months]
    for tag, k in (("central", 0), ("minus2sd", -2), ("plus2sd", 2)):
        rows = []
        for d in months:
            for dep in r.index:
                rows.append({"DATE": d, "series": f"DEPT|{dep}", "level": "department",
                             "count": jd.loc[d, dep] / (r[dep] + k * sd[dep])})
            rows.append({"DATE": d, "series": "NATIONAL", "level": "national", "count": jd.loc[d].sum() / (rn + k * sdn)})
        pd.DataFrame(rows).to_parquet(a.out / f"counts_{tag}.parquet")
    later = [d for d in hn.index if d.year >= 2026]
    vc = pd.DataFrame({"training_file_modality_records": hn.loc[later],
                       "later_extraction_converted": [jd.loc[d].sum() / rn for d in later]})
    vc["training_file_shortfall"] = 1 - vc["training_file_modality_records"] / vc["later_extraction_converted"]
    vc.to_csv(a.out / "vintage_check.csv")
    print(f"national ratio {rn:.4f} (sd {sdn:.4f})")
    print(vc.round(3).to_string())


if __name__ == "__main__":
    main()

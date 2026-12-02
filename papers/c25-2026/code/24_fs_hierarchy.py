# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 24 · Grouped hierarchy of monthly registered cases for the forecasting system (FQ0).

Counts, not rates: only counts add up across levels, which reconciliation needs; a rate
per 100,000 of any department forecast follows exactly by dividing by its population.
Bottom series = department x type group (psychological, physical, other = economic,
sexual, serious threat, serious coercion), January 2020 (the first month after the 2019
retirement of the two combined types) to March 2026. January-March 2026 serve only as
history of the prospective origin of March 2026 (amendment F8): no evaluation target is
after December 2025 (FS-05 here, FE-04 in stage 27). Inferred zeros count as 0
(the primary absence policy of stage 02) and residual cells of retired types are left out.

Checks: every bottom cell is present for every month (FS-01); national, type and
department series equal the sums of their cells (FS-02); the national total equals the
recorded cases of the stage-02 panel in the same states and months (FS-03); no type is
left without a group (FS-04); the evaluation period ends in December 2025 and the
hierarchy does not go past the file (FS-05).
"""

from __future__ import annotations

import _common as C
import _fsys as F
import numpy as np
import pandas as pd
from _stage import run_stage

RESULTS_VERSION = 2


def load_hierarchy() -> F.Hierarchy:
    """Rebuild the hierarchy saved by this stage (used by stages 25-29)."""
    hc = pd.read_parquet(C.STEPS / "24_fs_hierarchy/hierarchy_counts.parquet")
    Sdf = pd.read_csv(C.STEPS / "24_fs_hierarchy/summing_matrix.csv", index_col=0)
    names = list(Sdf.index)
    wide = hc.pivot(index="DATE", columns="series", values="count").reindex(columns=names)
    level = hc.drop_duplicates("series").set_index("series").loc[names, "level"].tolist()
    m = Sdf.shape[1]
    regions = sorted({n.split("|")[1] for n in names if n.startswith("DEPT|")})
    groups = [n.split("|")[1] for n in names if n.startswith("TYPE|")]
    return F.Hierarchy(dates=pd.DatetimeIndex(wide.index), names=names, level=level, S=Sdf.to_numpy(float),
                       bottom=wide.to_numpy(float)[:, -m:], regions=regions, groups=groups)


def main(ctx) -> None:
    fs = C.FSYS
    hz = fs["hierarchy"]
    states = pd.read_parquet(C.STEPS / "02_population_rates/panel_states.parquet")
    with ctx.step("hierarchy"):
        known = {t for ts in hz["type_groups"].values() for t in ts}
        sub = states[(pd.to_datetime(states["DATE"]) >= pd.Timestamp(hz["start"] + "-01"))
                     & (pd.to_datetime(states["DATE"]) <= pd.Timestamp(hz["end"] + "-01"))
                     & states["STATE"].isin(hz["states"])]
        missing_group = sorted(set(sub["MODALIDAD"]) - known)
        ctx.check("FS-04", "every recorded type belongs to a type group", not missing_group, str(missing_group))
        h = F.build_hierarchy(states, hz["type_groups"], hz["start"], hz["end"], tuple(hz["states"]))
    Cn = h.counts
    with ctx.step("audit"):
        ctx.check("FS-01", "every bottom cell present for every month",
                  h.bottom.shape == (len(h.dates), len(h.regions) * len(h.groups)) and np.isfinite(h.bottom).all(),
                  f"{len(h.dates)} months x {h.m} cells")
        dept = [i for i, lv in enumerate(h.level) if lv == "department"]
        typ = [i for i, lv in enumerate(h.level) if lv == "type"]
        coherent = (np.allclose(Cn[:, dept].sum(axis=1), Cn[:, 0]) and np.allclose(Cn[:, typ].sum(axis=1), Cn[:, 0])
                    and np.allclose(Cn[:, -h.m:], h.bottom))
        ctx.check("FS-02", "every aggregate equals the sum of its cells", coherent)
        panel_total = float(sub["TOTAL_CASOS"].sum())
        ctx.check("FS-03", "national total equals the recorded cases of the panel (same states and months)",
                  abs(panel_total - Cn[:, 0].sum()) < 0.5, f"{Cn[:, 0].sum():,.0f} vs {panel_total:,.0f}")
        last_file = pd.to_datetime(states["DATE"]).max()
        ev_end = pd.Timestamp(hz["evaluation_end"] + "-01")
        ctx.check("FS-05", "evaluation ends in Dec 2025; months after it only as history of the prospective origin",
                  ev_end <= pd.Timestamp("2025-12-01") and h.dates.max() <= last_file,
                  f"{h.dates.min():%Y-%m} to {h.dates.max():%Y-%m}; evaluation to {ev_end:%Y-%m}")
    long = pd.DataFrame({"DATE": np.repeat(h.dates, h.n), "series": np.tile(h.names, len(h.dates)),
                         "level": np.tile(h.level, len(h.dates)), "count": Cn.ravel()})
    ctx.save_table(long, "hierarchy_counts.parquet", "monthly registered cases of every series of the hierarchy")
    Sdf = pd.DataFrame(h.S, index=h.names, columns=[n for n in h.names if n.startswith("CELL|")])
    ctx.save_table(Sdf.rename_axis("series").reset_index(), "summing_matrix.csv", "summing matrix S (series x bottom cells)")
    in_eval = h.dates <= pd.Timestamp(hz["evaluation_end"] + "-01")
    annual = long.assign(YEAR=long["DATE"].dt.year).groupby(["YEAR", "level", "series"])["count"].sum().reset_index()
    small = annual[(annual["level"] == "bottom")].groupby("YEAR")["count"].apply(lambda s: int((s < 120).sum()))
    audit = {"months": len(h.dates), "start": f"{h.dates.min():%Y-%m}", "end": f"{h.dates.max():%Y-%m}",
             "series": h.n, "bottom_cells": h.m, "departments": len(h.regions), "type_groups": h.groups,
             "levels": {lv: int(sum(1 for x in h.level if x == lv)) for lv in ("national", "type", "department", "bottom")},
             "national_total_2020_2025": float(Cn[in_eval, 0].sum()),
             "context_only_months": [f"{d:%Y-%m}" for d in h.dates[~in_eval]],
             "national_total_context_only": float(Cn[~in_eval, 0].sum()),
             "bottom_cells_with_fewer_than_10_cases_per_month_on_average": small.to_dict(),
             "states_counted": list(hz["states"]),
             "note": "counts, not rates; inferred zeros count as 0; residual cells of retired types excluded"}
    ctx.save_yaml(audit, "audit.yaml", "audit of the hierarchy")
    for lv, k in audit["levels"].items():
        ctx.result(f"series_{lv}", k, "series", f"series at the {lv} level", "steps/24_fs_hierarchy/audit.yaml")
    ctx.result("national_total_2020_2025", float(Cn[in_eval, 0].sum()), "registered cases",
               "registered cases in the hierarchy, 2020-2025", "steps/24_fs_hierarchy/audit.yaml")


if __name__ == "__main__":
    raise SystemExit(run_stage("24_fs_hierarchy", main, RESULTS_VERSION))

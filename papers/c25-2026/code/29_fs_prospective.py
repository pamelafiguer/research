# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 29 · Frozen prospective forecasts for April 2026 - March 2027 (amendment F8).

From the origin of March 2026 (history January 2020 - March 2026), every method of stages
25-27 (rules, ETS, count GLM, LightGBM, the foundation models that ran, and the
combinations ens_equal and ens_select) issues a 12-month forecast of every one of the 104
series, with the same predictive paths as stage 27 (12 most recent complete residual
paths, blocks of 3 horizons, all series together) and three reconciliations (base, OLS,
MinT-shrink). For each forecast the median, the 80 % and 95 % ranges and 99 quantiles are
stored, so CRPS and WIS can be computed later without re-running anything.

The forecasts are frozen with SHA-256 hashes of every code and configuration file and of
the data file (protocol_freeze.json). When the months April 2026 onwards are published,
`tools/evaluate_prospective.py` scores these stored forecasts; the primary comparison is
fixed now (FORECAST_SYSTEM_PROTOCOL.md section 11, F8): ens_select against every simple
rule, CRPS at horizons 1-3 and 4-9 (April-December 2026), cells and departments.

A smoke run also writes the files, marked as not valid for prospective use (PR-03).
"""

from __future__ import annotations

import hashlib
import importlib
from datetime import datetime, timezone

import _common as C
import _fsys as F
import _trajectory as TJ
import numpy as np
import pandas as pd
from _stage import run_stage

RESULTS_VERSION = 1
QGRID = np.round(np.arange(1, 100) / 100, 2)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hashes() -> dict:
    here = C.HERE
    files = sorted(p for p in here.rglob("*") if p.is_file() and p.suffix in (".py", ".yaml", ".md", ".txt", ".json")
                   and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts)
    return {str(p.relative_to(here)).replace("\\", "/"): sha256(p) for p in files}


def main(ctx) -> None:
    fs = C.FSYS
    ro = fs["rolling"]
    v8 = fs["v7"]["prospective"]
    h = importlib.import_module("24_fs_hierarchy").load_hierarchy()
    counts = h.counts
    Ylog = np.log1p(counts)
    dates = h.dates
    plan = F.plan_origins(dates, ro, fs["aci"], C.MODE == "smoke")
    H = plan["H"]
    s = F.month_index(dates, v8["origin"])
    ctx.check("PR-01", "the prospective origin is the last month of the hierarchy (nothing after it is used)",
              s == len(dates) - 1 and plan["prospective"] == [s], f"origin {dates[s]:%Y-%m}")
    pred, origins, found, _, _ = importlib.import_module("27_fs_evaluate").all_methods(h)
    pos = {o: k for k, o in enumerate(origins)}
    pools = plan["pools"][s]
    ctx.check("PR-02", "residual pools of the prospective origin have all their targets observed before it",
              max(pools) + H <= s and all(p in pos for p in pools), f"pool origins {dates[pools[0]]:%Y-%m}.."
              f"{dates[pools[-1]]:%Y-%m}")
    D = int(C.budget(ro["draws"]))
    block = int(ro["block_months"])
    levels = np.array(h.level)
    targets = pd.date_range(dates[s] + pd.DateOffset(months=1), periods=H, freq="MS")
    one_step = [p for p in origins if p + 1 <= s]
    rows = []
    seed = TJ.seed_for(C.SEED, "fsys-prospective", s)
    for m in pred:
        with ctx.step(m):
            point = pred[m][pos[s]]
            pool = np.stack([Ylog[p + 1:p + H + 1] - pred[m][pos[p]] for p in pools])
            resid1 = np.stack([counts[p + 1] - np.expm1(pred[m][pos[p]][0]) for p in one_step])
            samples = np.maximum(np.expm1(F.draw_paths(point, pool, D, block, np.random.default_rng(seed))), 0.0)
            for rc in v8["reconciliations"]:
                G = None if rc == "base" else F.reconciler(h.S, rc, resid1 if rc == "mint_shrink" else None)[0]
                rs, _ = F.reconcile_samples(samples, h.S, G)
                q = np.quantile(rs, QGRID, axis=0)                              # 99 x H x n
                qs = {lv: np.quantile(rs, lv, axis=0) for lv in (0.025, 0.1, 0.5, 0.9, 0.975)}
                df = pd.DataFrame({"method": m, "reconciliation": rc, "series": np.tile(h.names, H),
                                   "level": np.tile(levels, H), "h": np.repeat(np.arange(1, H + 1), h.n),
                                   "target_month": np.repeat([f"{d:%Y-%m}" for d in targets], h.n),
                                   "median": qs[0.5].ravel(), "lo80": qs[0.1].ravel(), "hi80": qs[0.9].ravel(),
                                   "lo95": qs[0.025].ravel(), "hi95": qs[0.975].ravel()})
                qcols = pd.DataFrame(q.reshape(len(QGRID), -1).T.astype("float32"),
                                     columns=[f"q{int(round(100 * a)):02d}" for a in QGRID])
                rows.append(pd.concat([df, qcols], axis=1))
    FR = pd.concat(rows, ignore_index=True)
    ok_order = bool((FR["lo95"] <= FR["lo80"]).all() and (FR["lo80"] <= FR["median"]).all()
                    and (FR["median"] <= FR["hi80"]).all() and (FR["hi80"] <= FR["hi95"]).all())
    ctx.check("PR-04", "every stored forecast has ordered quantiles", ok_order)
    ctx.save_table(FR, "frozen_forecasts.parquet", "prospective forecasts, Apr 2026 - Mar 2027: median, 80/95 % ranges "
                   "and 99 quantiles per method, reconciliation, series and horizon")
    ctx.save_table(FR[FR["level"].isin(["national", "department"])].drop(columns=[c for c in FR if c.startswith("q")]),
                   "frozen_forecasts_summary.csv", "national and departmental prospective forecasts (readable copy)")
    valid = C.MODE == "full"
    ctx.check("PR-03", "frozen in a full run (a smoke run is not valid for prospective use)", True,
              "full run: valid" if valid else "smoke run: files written for verification only, NOT valid")
    freeze = {"frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "mode": C.MODE,
              "valid_for_prospective_use": valid, "origin": f"{dates[s]:%Y-%m}",
              "targets": [f"{d:%Y-%m}" for d in targets], "methods": list(pred), "foundation_methods": found,
              "reconciliations": list(v8["reconciliations"]), "draws": D, "pool_origins": [f"{dates[p]:%Y-%m}" for p in pools],
              "primary_comparison": v8["primary_comparison"],
              "data_sha256": {C.CSV.name: sha256(C.CSV)}, "code_sha256": code_hashes(),
              "frozen_forecasts_sha256": sha256(ctx.out / "frozen_forecasts.parquet")}
    ctx.save_json(freeze, "protocol_freeze.json", "SHA-256 of code, configuration, data and the frozen forecasts")
    plan_md = f"""# Prospective evaluation plan (amendment F8)

Frozen on {freeze['frozen_at_utc']} ({C.MODE} run{'' if valid else ' - NOT valid for prospective use'}).
Origin {freeze['origin']}; targets {freeze['targets'][0]} to {freeze['targets'][-1]}.

1. When the official file covers at least April-December 2026, run stages 01-02 and 24 with the
   new file and `hierarchy.end` set to its last complete month (evaluation code unchanged).
2. Run `python tools/evaluate_prospective.py --frozen <this folder>/frozen_forecasts.parquet
   --counts <new run>/steps/24_fs_hierarchy/hierarchy_counts.parquet --out <folder>`.
   It checks the SHA-256 of the frozen file against protocol_freeze.json before scoring.
3. Primary comparison (fixed before any of these months was published): {v8['primary_comparison']}.
   Reported as the relative CRPS and the share of series where ens_select beats each rule, with an
   exact binomial test (one origin: no Diebold-Mariano). Everything else is secondary.
4. Report every method and reconciliation, whatever the outcome.
"""
    p = ctx.out / "PROSPECTIVE_PLAN.md"
    p.write_text(plan_md, encoding="utf-8")
    ctx.register(p, "plan for scoring the frozen forecasts once published")
    nat = FR[(FR["level"] == "national") & (FR["reconciliation"] == "base")]
    for m in ("ens_select", "mean_3m"):
        x = nat[(nat["method"] == m)]
        if len(x):
            ctx.result(f"prospective_national_12m_total_{m}", float(x["median"].sum()), "registered cases",
                       f"median national total Apr 2026 - Mar 2027 by {m} (sum of monthly medians, base)",
                       "steps/29_fs_prospective/frozen_forecasts_summary.csv")


if __name__ == "__main__":
    raise SystemExit(run_stage("29_fs_prospective", main, RESULTS_VERSION))

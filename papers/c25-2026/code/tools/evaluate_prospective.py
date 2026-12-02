# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Score the frozen prospective forecasts of stage 29 once the months are published (amendment F8).

    python tools/evaluate_prospective.py --frozen <stage30>/frozen_forecasts.parquet \
        --counts <new run>/steps/24_fs_hierarchy/hierarchy_counts.parquet --out <folder>

The SHA-256 of the frozen file must equal the one in protocol_freeze.json (same folder); the
forecasts are never recomputed. CRPS is approximated from the 99 stored quantiles (twice the
mean pinball loss); coverage uses the stored 80 % and 95 % ranges. Primary comparison, fixed in
FORECAST_SYSTEM_PROTOCOL.md section 11 before publication: ens_select against every simple rule,
CRPS at horizons 1-3 and 4-9, cells and departments; reported as the relative CRPS and the share
of series where ens_select is better, with an exact binomial test (one origin, no Diebold-Mariano).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RULES = ["seasonal_naive", "mean_12m", "mean_3m"]
PRIMARY = "ens_select"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def crps_from_quantiles(Q: np.ndarray, levels: np.ndarray, y: np.ndarray) -> np.ndarray:
    """2 x mean pinball loss over the quantile levels (rows of Q are forecasts)."""
    diff = y[:, None] - Q
    pin = np.maximum(levels[None] * diff, (levels[None] - 1) * diff)
    return 2 * pin.mean(axis=1)


def evaluate(frozen: Path, counts: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    freeze = json.loads((frozen.parent / "protocol_freeze.json").read_text(encoding="utf-8"))
    if sha256(frozen) != freeze["frozen_forecasts_sha256"]:
        raise SystemExit("frozen_forecasts.parquet differs from the hash in protocol_freeze.json: not scoring")
    if not freeze.get("valid_for_prospective_use"):
        print("WARNING: these forecasts come from a smoke run and are not valid for prospective use")
    FR = pd.read_parquet(frozen)
    hc = pd.read_parquet(counts)
    hc["target_month"] = pd.to_datetime(hc["DATE"]).dt.strftime("%Y-%m")
    obs = hc.set_index(["series", "target_month"])["count"]
    key = pd.MultiIndex.from_arrays([FR["series"], FR["target_month"]])
    FR["y"] = obs.reindex(key).to_numpy()
    FR = FR[FR["y"].notna()].copy()
    if FR.empty:
        raise SystemExit("no target month of the frozen forecasts is in the counts file yet")
    qcols = [c for c in FR.columns if c.startswith("q") and c[1:].isdigit()]
    levels = np.array([int(c[1:]) / 100 for c in qcols])
    FR["crps"] = crps_from_quantiles(FR[qcols].to_numpy(float), levels, FR["y"].to_numpy(float))
    FR["ae"] = (FR["median"] - FR["y"]).abs()
    FR["cov80"] = (FR["y"] >= FR["lo80"]) & (FR["y"] <= FR["hi80"])
    FR["cov95"] = (FR["y"] >= FR["lo95"]) & (FR["y"] <= FR["hi95"])
    FR["hband"] = np.where(FR["h"] <= 3, "1-3", np.where(FR["h"] <= 9, "4-9", "10-12"))
    by = (FR.groupby(["method", "reconciliation", "level", "hband"])
          .agg(n=("crps", "size"), crps=("crps", "mean"), mae=("ae", "mean"), cov80=("cov80", "mean"),
               cov95=("cov95", "mean")).reset_index())
    by.to_csv(out / "prospective_scores.csv", index=False)
    prim = []
    base = FR[FR["reconciliation"] == "base"]
    for lv in ("bottom", "department"):
        for band in ("1-3", "4-9"):
            x = base[(base["level"] == lv) & (base["hband"] == band)]
            per = x.groupby(["method", "series"])["crps"].mean().unstack(0)
            if PRIMARY not in per or per.empty:
                continue
            for rule in RULES:
                if rule not in per:
                    continue
                wins = int((per[PRIMARY] < per[rule]).sum())
                n = int(per[[PRIMARY, rule]].dropna().shape[0])
                prim.append({"level": lv, "horizons": band, "reference": rule, "series": n,
                             "relative_crps": float(per[PRIMARY].mean() / per[rule].mean() - 1),
                             "share_series_better": wins / n if n else float("nan"),
                             "binomial_p_two_sided": float(stats.binomtest(wins, n, 0.5).pvalue) if n else float("nan")})
    P = pd.DataFrame(prim)
    P.to_csv(out / "prospective_primary.csv", index=False)
    summary = {"months_scored": sorted(FR["target_month"].unique().tolist()), "rows": int(len(FR)),
               "frozen_at_utc": freeze["frozen_at_utc"], "valid_for_prospective_use": freeze["valid_for_prospective_use"],
               "primary": P.to_dict(orient="records")}
    (out / "prospective_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frozen", required=True, type=Path)
    ap.add_argument("--counts", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    s = evaluate(a.frozen, a.counts, a.out)
    print(json.dumps({k: v for k, v in s.items() if k != "primary"}, indent=2))
    print(pd.DataFrame(s["primary"]).to_string(index=False))


if __name__ == "__main__":
    main()

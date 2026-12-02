# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 02_boosted_trees — causal features, LightGBM/XGBoost/CatBoost/RF,
2×2×2 ablation and precipitation-policy sensitivity.

Reads  data/raw/huayao_hourly_2018_2025.csv, outputs/steps/01_integrity/
Writes outputs/steps/02_boosted_trees/  (predictions, metrics, ablation,
       precipitation policies, C1 diagnostic, feature importance, models cache)

CPU only (multi-core). Smoke mode uses `--rapido`: training origins every 168 h
instead of 24 h. The methodology lives in src/c17_boosted_trees.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

RESULTS_VERSION = 1

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "src"))

import _paths as P  # noqa: E402
import c17_boosted_trees as mod  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("full", "smoke"), default=P.MODE)
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    P.presupuesto("02_boosted_trees")
    csv = P.precondicion(args.csv)
    out = P.STEPS / mod.VERSION
    argv = ["--csv", str(csv), "--salida", str(P.STEPS)]
    if args.mode == "smoke":
        argv.append("--rapido")
    t0 = time.perf_counter()
    rc = mod.main(argv)
    (out / "results.json").write_text(json.dumps({
        "stage": mod.VERSION, "results_version": RESULTS_VERSION, "mode": args.mode,
        "csv_sha256": P.sha256_archivo(csv),
        "elapsed_s": round(time.perf_counter() - t0, 1), "returncode": rc,
    }, indent=2), encoding="utf-8")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

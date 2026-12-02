# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 04_statistics — DM-HLN, exact Wilcoxon, paired window bootstrap, MBB,
HAC sensitivity, Holm families, LaTeX/CSV/XLSX tables.

Reads  outputs/steps/03_deep_models/ (all predictions, metrics),
       outputs/steps/01_integrity/ (training artifacts: MASE scale),
       data/raw/huayao_hourly_2018_2025.csv (artifact reconstruction check)
Writes outputs/steps/04_statistics/  (+ tables/: T1–T8 in CSV, LaTeX and XLSX)

CPU only, a couple of minutes. Figures 15–21 are produced by stage 05, so this
stage always runs with `--sin_figuras` and keeps a single owner per output.
Smoke mode lowers the bootstrap to B = 200 (never cited). Methodology lives in
src/c17_statistics.py.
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
import c17_statistics as mod  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("full", "smoke"), default=P.MODE)
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    P.presupuesto("04_statistics")
    csv = P.precondicion(args.csv)
    out = P.STEPS / mod.VERSION
    argv = ["--csv", str(csv), "--salida", str(P.STEPS), "--sin_figuras"]
    if args.mode == "smoke":
        argv += ["--B", "200"]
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

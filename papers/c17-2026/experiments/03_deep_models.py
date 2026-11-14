# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 03_deep_models — LSTM and TFT (encoder/decoder split), epoch selection
on the 2024 validation windows, and publication figures 1–14.

Reads  data/raw/huayao_hourly_2018_2025.csv, outputs/steps/01_integrity/,
       outputs/steps/02_boosted_trees/ (for the joint comparison table)
Writes outputs/steps/03_deep_models/  (+ figures/ with Fig01–Fig14: PNG, PDF,
       data CSV, and the booklet figures_C17_steps1_3.pdf)

GPU: recommended (T4). Runs on CPU, roughly 2–3× slower. Smoke mode caps the
epochs (2) and skips the TFT lr-sensitivity network. Methodology lives in
src/c17_deep_models.py and src/c17_figures.py.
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
import c17_deep_models as mod  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("full", "smoke"), default=P.MODE)
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    P.presupuesto("03_deep_models")
    csv = P.precondicion(args.csv)
    out = P.STEPS / mod.VERSION
    argv = ["--csv", str(csv), "--salida", str(P.STEPS)]
    if args.mode == "smoke":
        argv += ["--epocas_max", "2", "--sin_sens"]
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

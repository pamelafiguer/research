# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 01_integrity — ingest, QC, window manifest, anti-leakage test, artifacts.

Reads  data/raw/huayao_hourly_2018_2025.csv
Writes outputs/steps/01_integrity/  (series, QC flags, manifests, anti-leakage
       detail, reference metrics, training artifacts, SHA-256 manifest)

CPU only. The methodology lives in src/c17_integrity.py (verbatim, Spanish
identifiers); this script only wires paths, mode and the results record.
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
import c17_integrity as mod  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("full", "smoke"), default=P.MODE)
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    P.presupuesto("01_integrity")
    csv = P.precondicion(args.csv)
    out = P.STEPS / mod.VERSION
    t0 = time.perf_counter()
    rc = mod.main(["--csv", str(csv), "--salida", str(P.STEPS), "--calendario", "ambos"])
    (out / "results.json").write_text(json.dumps({
        "stage": mod.VERSION, "results_version": RESULTS_VERSION, "mode": args.mode,
        "csv": str(csv), "csv_sha256": P.sha256_archivo(csv),
        "elapsed_s": round(time.perf_counter() - t0, 1), "returncode": rc,
    }, indent=2), encoding="utf-8")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

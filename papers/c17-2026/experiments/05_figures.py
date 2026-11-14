# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 05_figures — statistical figures 15–21 in English, packaged for the paper.

Reads  outputs/steps/04_statistics/ (tables/T1–T8.csv, config_entorno.json),
       outputs/steps/03_deep_models/ (combined predictions, for the paired panels)
Writes outputs/steps/05_figures/figures/  (Fig15–Fig21: PNG 300 dpi, vector PDF,
       data CSV, and the booklet figures_C17_step04_EN.pdf)

CPU only, seconds. Nothing is recomputed: it re-reads the step-04 tables and
rebuilds the paired panels from the step-03 predictions, then draws. Methodology
lives in src/c17_figures_stats.py (shares style with src/c17_figures.py).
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
import pandas as pd  # noqa: E402

import c17_figures_stats as g4  # noqa: E402
import c17_integrity as f1  # noqa: E402
import c17_statistics as st  # noqa: E402

TABLES = {"T3": "T3_main_comparison", "T4": "T4_secondary_comparisons", "T1": "T1_point_metrics_CI",
          "T2": "T2_TFT_probabilistic_CI", "T5": "T5_ablation_effects_CI", "T6": "T6_precipitation_CI",
          "T7": "T7_DM_HAC_bandwidth"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("full", "smoke"), default=P.MODE)
    args = ap.parse_args()

    P.presupuesto("05_figures")
    dir03, dir04 = P.STEPS / "03_deep_models", P.STEPS / "04_statistics"
    out = P.STEPS / "05_figures"
    tabla = {k: (pd.read_csv(dir04 / "tables" / f"{v}.csv")
                  if (dir04 / "tables" / f"{v}.csv").is_file() else None)
             for k, v in TABLES.items()}
    faltan = [k for k, v in tabla.items() if v is None or v.empty]
    if faltan:
        raise SystemExit(f"[{mod_name()}] missing step-04 tables: {', '.join(faltan)}; run 04_statistics first")
    cfg4 = json.loads((dir04 / "config_entorno.json").read_text(encoding="utf-8"))
    pred = st._leer_largo(dir03 / "predicciones_combinadas_fases2_3")
    if pred is None:
        raise SystemExit(f"[{mod_name()}] missing step-03 predictions; run 03_deep_models first")
    paneles, _ = st.construir_paneles(pred, f1.Config().horizonte)
    c4 = st.ConfigF4(B=int(cfg4["config_f4"]["B"]))

    t0 = time.perf_counter()
    figuras = g4.generar(out, tabla["T3"], tabla["T4"], tabla["T1"], tabla["T2"], tabla["T7"],
                         int(cfg4["L_newey_west"]), tabla["T5"], tabla["T6"], paneles, c4)
    (out / "results.json").write_text(json.dumps({
        "stage": mod_name(), "results_version": RESULTS_VERSION, "mode": args.mode,
        "figures": len([f for f in figuras if f.suffix == ".png"]),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }, indent=2), encoding="utf-8")
    print(f"[{mod_name()}] {len([f for f in figuras if f.suffix == '.png'])} figures in {out / 'figures'}")
    return 0


def mod_name() -> str:
    return Path(__file__).stem


if __name__ == "__main__":
    raise SystemExit(main())

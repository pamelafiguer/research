# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Paths and config for the c17-2026 pipeline.

One place that answers "where is the CSV, where do stages write, what does the
config say". DATA_DIR and OUTPUT_DIR come from the environment on Colab (the
notebook points them at Drive); locally they are `<paper>/data` and
`<paper>/outputs`. No Windows path and no absolute path is ever hardcoded.

The stage modules keep their Spanish identifiers and defaults: the step scripts
pass `--csv` and `--salida` here.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import yaml

try:  # the stage logs are read on Colab, where the default is cp1252
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("DATA_DIR", BASE / "data"))
OUTPUTS = Path(os.environ.get("OUTPUT_DIR", BASE / "outputs"))
STEPS = OUTPUTS / "steps"
CONFIG = yaml.safe_load((Path(__file__).with_name("config.yaml")).read_text(encoding="utf-8"))
CSV = DATA_DIR / "raw" / CONFIG["data"]["csv"]

MODE = "smoke" if os.environ.get("EXP_FAST") == "1" else "full"


def sha256_archivo(ruta: Path, bloque: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for chunk in iter(lambda: f.read(bloque), b""):
            h.update(chunk)
    return h.hexdigest()


def presupuesto(stage: str) -> dict:
    """Print a stage's a-priori duration from timings.yaml before it starts.

    The runtime draws the live bar; this is the denominator it starts from and
    the answer to "how long is this supposed to take". Hand-written estimates,
    never overwritten from measurements (COLAB.md, timings).
    """
    datos = yaml.safe_load((Path(__file__).with_name("timings.yaml")).read_text(encoding="utf-8")) or {}
    est = (datos.get("stages") or {}).get(stage) or {}
    typ = est.get("typical_s")
    if typ:
        print(f"[{stage}] a-priori from timings.yaml: ~{typ / 60:.1f} min "
              f"(range {est.get('min_s', 0) / 60:.0f}–{est.get('max_s', 0) / 60:.0f} min); "
              f"the bar below shows the measured rate", flush=True)
    else:
        print(f"[{stage}] no a-priori estimate in timings.yaml", flush=True)
    return est


def precondicion(csv: Path | None = None) -> Path:
    """Fail early and clearly, naming the Drive path, if the input CSV is absent."""
    ruta = Path(csv or CSV)
    if not ruta.is_file():
        raise SystemExit(
            f"\n[MISSING INPUT] {ruta}\n"
            f"  On Colab it must be at MyDrive/{CONFIG['drive_folder']}/data/raw/"
            f"{CONFIG['data']['csv']}\n"
            f"  Locally, drop it at {CSV} (see experiments/README.md).\n")
    esperado = CONFIG["data"].get("sha256")
    if esperado:
        real = sha256_archivo(ruta)
        if real != esperado:
            raise SystemExit(
                f"\n[SHA-256 MISMATCH] {ruta}\n  expected {esperado}\n  found    {real}\n"
                f"  Update config.yaml data.sha256 only if the upstream file really changed.\n")
    return ruta

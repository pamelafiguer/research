# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""c25-2026 pipeline entry point for Colab (COLAB.md pipeline contract).

    python colab_run.py --check-data          # input preflight, no pipeline
    python colab_run.py                       # full run, every stage
    python colab_run.py --mode smoke --force  # reduced budgets, redo everything
    python colab_run.py --only 12_forecast_models
    python colab_run.py --from 05 --to 11     # inclusive range, skips current

`--check-data` verifies the MININTER CSV (SHA-256 pinned in config.yaml) and
reports which population files are present; without the primary (total
population) file the run proceeds on counts and says that the rate analysis
is incomplete. Everything else is delegated
to `scripts/_colab_runtime.stages_main`: one subprocess per stage, its own
log, resume by fingerprint, `outputs/logs/errors.log` and `status.json`,
`#PROG` progress. Each stage additionally checks its declared dependencies
(pipeline.yaml) and writes `outputs/steps/<stage>/summary.json` (_stage.py).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import _common as P  # noqa: E402

try:  # on Colab the runtime sits next to this file (code/_colab_runtime.py)
    import _colab_runtime as rt
except ImportError:  # locally it lives in the repo's scripts/
    sys.path.insert(0, str(HERE.parents[2] / "scripts"))
    import _colab_runtime as rt


def check_data() -> int:
    csv = P.require_csv()
    print(f"[ok] {csv}  ({csv.stat().st_size / 1e6:.2f} MB)")
    print(f"     sha256 {P.sha256_file(csv)}" + ("  (matches config.yaml)" if P.CONFIG["data"].get("sha256") else
                                                  "  (not pinned: copy it to config.yaml data.sha256)"))
    pop = P.population_files()
    for k, p in pop["files"].items():
        mark = "ok" if pop["present"][k] else "--"
        role = "primary" if k == pop["primary"] else "sensitivity"
        print(f"[{mark}] {role} denominator ({k}): {p}")
    if not pop["rates_available"]:
        print(f"[!!] {pop['missing_message']}")
    print(f"[ok] outputs will be written to {P.STEPS}")
    print(f"[ok] {len(P.PIPELINE['stages'])} stages declared in pipeline.yaml")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="c25-2026 pipeline for Colab")
    ap.add_argument("--check-data", action="store_true", help="verify the input files, then stop")
    ap.add_argument("--mode", choices=("full", "smoke"), default=P.MODE)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", nargs="*", metavar="STAGE")
    ap.add_argument("--from", dest="from_", metavar="STAGE")
    ap.add_argument("--to", metavar="STAGE")
    ap.add_argument("--keep-going", action="store_true")
    args = ap.parse_args()

    if args.check_data:
        return check_data()
    P.require_csv()
    P.population_files()

    argv = ["--mode", args.mode]
    for flag, value in (("--force", args.force), ("--keep-going", args.keep_going)):
        if value:
            argv.append(flag)
    for flag, value in (("--only", args.only), ("--from", args.from_), ("--to", args.to)):
        if value:
            argv.append(flag)
            argv += value if isinstance(value, list) else [value]
    return rt.stages_main(HERE, argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())

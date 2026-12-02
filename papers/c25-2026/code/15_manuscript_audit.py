# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 15 · Manuscript numbers against pipeline results, and internal contradictions.

Answers RQ8. Every number listed in config.yaml `manuscript.values` (copied
from legacy/B08_VIOLENCE_AGAINST_WOMEN_PERU_ENG.pdf, section by section) is
compared with the key result of the stage that should reproduce it:

* reproduced    |pipeline - manuscript| <= tolerance x |manuscript|;
* discrepant    a pipeline value exists and differs by more;
* not_computed  the stage did not report the key (the record says why).

`manuscript.internal_inconsistencies` lists statements that contradict each
other inside the text; they are carried as-is, with the sections involved,
because no computation can resolve which of two printed numbers was meant.

Values from the manuscript are used here and nowhere else: no stage reads
them as a target.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import _common as C
from _stage import run_stage

RESULTS_VERSION = 4


def main(ctx) -> None:
    mc = C.CONFIG["manuscript"]
    tol = float(mc["tolerance_rel"])
    with ctx.step("compare"):
        rows = []
        for item in mc["values"]:
            stage, key = item["pipeline"].split(":")
            got = C.key_result(stage, key)
            ms = float(item["value"])
            if got is None or (isinstance(got, float) and not np.isfinite(got)):
                status, diff, rel = "not_computed", np.nan, np.nan
            else:
                got = float(got)
                diff = got - ms
                rel = abs(diff) / abs(ms) if ms else abs(diff)
                status = "reproduced" if rel <= tol else "discrepant"
            rows.append({"id": item["id"], "section": item["section"], "quantity": item["text"], "manuscript": ms,
                         "pipeline": got, "difference": diff, "relative_difference": rel, "status": status,
                         "source": f"steps/{stage}/summary.json#{key}", "mode": C.summary(stage).get("mode")})
        tab = pd.DataFrame(rows)
        basis = C.read_json(C.STEPS / "04_features_split" / "basis.json")
        tab["pipeline_basis"] = basis["primary"]
        tab["comparability_note"] = np.where(
            tab["source"].str.contains("0[5-9]_|1[01]_", regex=True) & (basis["primary"] != "rates"),
            "pipeline clustered on counts (rates incomplete); the manuscript claims rates", "")
        ctx.save_table(tab, "manuscript_vs_pipeline.csv", "each manuscript number next to the pipeline value that should reproduce it")
        counts = tab["status"].value_counts().to_dict()
        for s in ("reproduced", "discrepant", "not_computed"):
            ctx.result(f"manuscript_{s}", int(counts.get(s, 0)), "numbers", f"manuscript numbers {s.replace('_', ' ')}",
                       "steps/15_manuscript_audit/manuscript_vs_pipeline.csv", total=int(len(tab)))
        modes = set(tab["mode"].dropna())
        if modes != {"full"}:
            ctx.note(f"stages ran in mode(s) {sorted(modes)}: comparisons are meaningful only for a full run on the real data")

    with ctx.step("contradictions"):
        inc = [{**i, "status": "text_contradiction"} for i in mc["internal_inconsistencies"]]
        ctx.save_yaml({"items": inc, "count": len(inc),
                       "note": "statements of the submitted manuscript that contradict each other or the code"},
                      "internal_inconsistencies.yaml", "contradictions inside the manuscript, with the sections involved")
        ctx.result("manuscript_contradictions", len(inc), "items", "internal contradictions listed",
                   "steps/15_manuscript_audit/internal_inconsistencies.yaml")


if __name__ == "__main__":
    raise SystemExit(run_stage("15_manuscript_audit", main, RESULTS_VERSION))

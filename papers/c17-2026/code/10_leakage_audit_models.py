# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 10_leakage_audit_models — full-chain anti-leakage test of every learned model (RQ0).

Why: stage 04 proved the data path is causal for simple references; a learned
model could still leak through its own feature code or tensor builder. This
stage repeats the full-chain test (raw CSV → QC → derived variables → context
→ features or tensors → forecast) for the four tree families, the LSTM and both
TFTs: every observation at or after t0 is replaced in five ways at the 33
distinct origins and the 720 forecasts must stay bitwise identical. The C1
oracle model, which reads exogenous observations at the valid time by
design, is the positive control: the same test must flag it.

Models are loaded from outputs/models/ exactly as trained (trees are accepted
only if they reproduce their recorded control predictions; networks only if
their recorded cache key matches).

Depends on: 05_trees_benchmark, 07_exogenous_availability, 08_lstm, 09_tft.
Writes    : steps/10_leakage_audit_models/
            test_antifuga_modelos.csv    one row per (model, origin, corruption)
            resumen_antifuga.csv         identical cases per model and verdict
Checks    : F2-T07..T10 trees · F2-T11 C1 control detected · F3-T06..T08 networks
Methodology: src/c17_integrity.py (verificar_antifuga), src/c17_boosted_trees.py, src/c17_deep_models.py.
"""

from __future__ import annotations

import pandas as pd

import _common as C
import _data as D
from _stage import run_stage

RESULTS_VERSION = 1


def main(ctx) -> None:
    import c17_boosted_trees as f2
    import c17_integrity as f1

    c, serie, art, man = D.bundle()
    c2 = f2.ConfigF2()
    sha_csv = D.csv_sha256()
    specs = D.tree_specs(c2)
    origenes = D.eval_origins(man)
    crudo = D.load_raw()
    resumen = C.read_json(C.STEPS / "05_trees_benchmark" / "resumen_matriz_entrenamiento.json")
    tablas, filas = [], []

    def record(t, codigo, nombre, ok, detalle, operativo):
        tablas.append(t)
        ctx.check(codigo, nombre, ok, detalle)
        filas.append({"modelo": t["modelo"].iloc[0], "modo_contexto": t["modo_contexto"].iloc[0],
                      "casos": int(len(t)), "identicos": int(t["predicciones_identicas"].sum()),
                      "esperado": "identical" if operativo else "leak detected", "veredicto": "PASS" if ok else "FAIL"})

    with ctx.step("tree models (operational C0)"):
        for i, e in enumerate(specs["familias"]):
            m = D.load_tree(e, serie, art, c, c2, man, sha_csv, resumen)
            t = f1.verificar_antifuga(crudo, origenes, m, art, c, modo="causal")
            ok = bool(t["predicciones_identicas"].all() and t["prefijo_procesado_identico"].all())
            record(t, f"F2-T{7 + i:02d}", f"Anti-leakage {e.id}: 720 forecasts bitwise identical under "
                   f"{len(c.corrupciones)} corruptions x {len(origenes)} origins", ok,
                   f"{int(t['predicciones_identicas'].sum())}/{len(t)}", True)

    with ctx.step("positive control: C1 exogenous oracle"):
        m = D.load_tree(specs["c1"], serie, art, c, c2, man, sha_csv, resumen)
        t = f1.verificar_antifuga(crudo, origenes, m, art, c, modo="fuga_total")
        det = ~t["predicciones_identicas"]
        record(t, "F2-T11", "Control C1 (exogenous oracle): the test detects the leak",
               bool(det.groupby(t["origen_t0"]).any().all()), f"detected in {int(det.sum())}/{len(t)} cases", False)

    with ctx.step("networks (LSTM, TFT, TFT_sens_lr)"):
        redes = D.load_networks(serie, art, c, ctx.smoke)
        for i, (nombre, m) in enumerate(redes.items()):
            t = f1.verificar_antifuga(crudo, origenes, m, art, c, modo="causal")
            ok = bool(t["predicciones_identicas"].all() and t["prefijo_procesado_identico"].all())
            record(t, f"F3-T{6 + i:02d}", f"Anti-leakage {nombre}: 720 forecasts bitwise identical under "
                   f"{len(c.corrupciones)} corruptions x {len(origenes)} origins", ok,
                   f"{int(t['predicciones_identicas'].sum())}/{len(t)}", True)

    audit = pd.concat(tablas, ignore_index=True)
    res = pd.DataFrame(filas)
    ops = audit[audit["modo_contexto"] == "causal"]
    ctx.result("antileak_model_identical_cases", int(ops["predicciones_identicas"].sum()), "cases",
               f"operational model cases with bitwise-identical forecasts (of {len(ops)})",
               "steps/10_leakage_audit_models/test_antifuga_modelos.csv", total=int(len(ops)),
               models=int(ops["modelo"].nunique()))
    ctx.result("antileak_c1_detected_cases", int((~audit.loc[audit["modo_contexto"] == "fuga_total",
                                                              "predicciones_identicas"]).sum()), "cases",
               "cases where the test flagged the C1 oracle (positive control)",
               "steps/10_leakage_audit_models/test_antifuga_modelos.csv")
    ctx.save_table(audit, "test_antifuga_modelos.csv",
                   "Anti-leakage detail: model, context mode, origin, corruption, identical?, max |Δ|")
    ctx.save_table(res, "resumen_antifuga.csv", "Anti-leakage verdict per model")


if __name__ == "__main__":
    raise SystemExit(run_stage("10_leakage_audit_models", main, RESULTS_VERSION))

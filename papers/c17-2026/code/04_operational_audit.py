# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 04_operational_audit — causal context, reference forecasts, anti-leakage test (RQ0, RQ3).

Why: "strictly operational constraints" is a testable property, not a claim.
Every model sees the data only through a forecast context whose history ends
at t0 - 1 h and whose future holds only the calendar and the training
climatology. This stage verifies that contract and runs the full-chain
anti-leakage test (raw CSV → QC → derived variables → context → forecast):
every observation with time stamp >= t0 is replaced in five ways at the 33
distinct origins, and the 720 forecasts must stay bitwise identical. Two
negative controls with deliberate leakage must be detected, which shows the
test has power. It also produces the two reference forecasts against which
every learned model is judged (RQ3): month-hour climatology and daily
persistence.

Depends on: 02_forecast_windows, 03_training_artifacts.
Writes    : steps/04_operational_audit/
            predicciones_referencias.parquet   climatology and persistence, every window and lead time
            metricas_referencias.csv           MAE, RMSE, MBE, MASE by set and lead-time band
            test_antifuga_referencias.csv      one row per (model, origin, corruption)
Checks    : T06 causal context · T08-T09 anti-leakage of the references ·
            T10-T11 negative controls detected
Methodology: src/c17_integrity.py (construir_contexto, verificar_antifuga, Climatologia,
             PersistenciaDiaria, OraculoControl); src/c17_boosted_trees.py (predecir_ventanas).
"""

from __future__ import annotations

import pandas as pd

import _data as D
from _stage import run_stage

RESULTS_VERSION = 1


def main(ctx) -> None:
    import c17_boosted_trees as f2
    import c17_integrity as f1

    c, serie, art, man = D.bundle()
    origenes = D.eval_origins(man)
    ctx.log.info(f"{len(origenes)} distinct origins over the three calendars")

    with ctx.step("causal context contract"):
        f1.tests_contexto(ctx, serie, art, origenes, c)          # T06

    with ctx.step("anti-leakage test of the reference forecasts and negative controls"):
        crudo = D.load_raw()
        tablas = []
        for codigo, modelo in (("T08", f1.Climatologia()), ("T09", f1.PersistenciaDiaria(c.persistencia_dias_busqueda))):
            t = f1.verificar_antifuga(crudo, origenes, modelo, art, c, modo="causal")
            tablas.append(t)
            ok = bool(t["predicciones_identicas"].all() and t["prefijo_procesado_identico"].all())
            ctx.check(codigo, f"Anti-leakage {modelo.nombre}: 720 forecasts bitwise identical under "
                      f"{len(c.corrupciones)} corruptions x {len(origenes)} origins", ok,
                      f"{int(t['predicciones_identicas'].sum())}/{len(t)} identical")
        t1 = f1.verificar_antifuga(crudo, origenes, f1.PersistenciaDiaria(c.persistencia_dias_busqueda),
                                   art, c, modo="fuga_t0")
        t2 = f1.verificar_antifuga(crudo, origenes, f1.OraculoControl(), art, c, modo="fuga_total")
        tablas += [t1, t2]
        for codigo, nombre, t in (("T10", "Control: off-by-one leak at t0 (persistence)", t1),
                                  ("T11", "Control: oracle reading the whole future", t2)):
            det = ~t["predicciones_identicas"]
            por_origen = det.groupby(t["origen_t0"]).any()
            obligatorias = t["corrupcion"].isin(["aleatorio_plausible", "extremo"])
            ctx.check(codigo, f"{nombre}: the test detects the leak",
                      bool(por_origen.all()) and bool(det[obligatorias].all()),
                      f"detected in {int(det.sum())}/{len(t)} cases")
        audit = pd.concat(tablas, ignore_index=True)
        ops = audit[audit["modo_contexto"] == "causal"]
        ctx.result("antileak_reference_identical_cases", int(ops["predicciones_identicas"].sum()), "cases",
                   f"operational reference cases with bitwise-identical forecasts (of {len(ops)})",
                   "steps/04_operational_audit/test_antifuga_referencias.csv", total=int(len(ops)))

    with ctx.step("reference forecasts over every window"):
        pred = pd.concat([
            f2.predecir_ventanas(f1.Climatologia(), serie, art, c, man, D.CLIM),
            f2.predecir_ventanas(f1.PersistenciaDiaria(c.persistencia_dias_busqueda), serie, art, c, man, D.PERS)],
            ignore_index=True)
        met = f2.tabla_metricas(pred, art.escala_mase["m24"], c)
        g = met[(met["conjunto"] == "prueba_corregido") & (met["tramo"] == "global")].set_index("modelo")
        for m, k in ((D.CLIM, "climatology"), (D.PERS, "persistence")):
            ctx.result(f"mae_test_{k}", float(g.loc[m, "MAE"]), "°C", f"global MAE of {k}, test 2025 (corrected)",
                       "steps/04_operational_audit/metricas_referencias.csv")

    with ctx.step("write"):
        ctx.save_table(pred, "predicciones_referencias.parquet",
                       "Reference forecasts (month-hour climatology, daily persistence): one row per model, set, "
                       "window and lead time, with observation y and forecast yhat")
        ctx.save_table(met, "metricas_referencias.csv", "Reference metrics by set and lead-time band")
        ctx.save_table(audit, "test_antifuga_referencias.csv",
                       "Anti-leakage test detail: model, context mode, origin, corruption, identical?, max |Δ|")


if __name__ == "__main__":
    raise SystemExit(run_stage("04_operational_audit", main, RESULTS_VERSION))

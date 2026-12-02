# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 02_forecast_windows — forecast-origin manifests (RQ0).

Why: the operational constraint is defined per forecast origin t0. This stage
fixes, before any model exists, every origin and valid time that will be
scored: 12 origins every 30 days from 2024-01-01 (validation, epoch selection
of the networks only), 12 from 2025-01-01 (test) and the original
first-of-month calendar (kept only to reconcile earlier results). Valid time
= t0 + (h - 1) h; the last admissible observation is t0 - 1 h.

Depends on: 01_data_qc (processed series).
Writes    : steps/02_forecast_windows/
            manifiesto_ventanas_<set>.csv       one row per window
            manifiesto_horizontes_<set>.csv.gz  one row per (window, lead time)
            manifiesto_cobertura.json           distinct hours, overlap, valid targets
            manifiesto_hashes.json              content hashes, verified by every later stage
Checks    : T02 valid-time identity · T03 corrected test calendar · T04 original
            calendar overlap · T05 train/validation/test separation
Methodology: src/c17_integrity.py (origenes_calendario, construir_manifiesto).
"""

from __future__ import annotations

import _data as D
from _stage import run_stage

RESULTS_VERSION = 1


def main(ctx) -> None:
    import c17_integrity as f1

    c = D.cfg()
    serie = D.load_series()
    with ctx.step("build the three calendars"):
        man = D.build_manifests(serie, c)
        cobertura = {}
        for clave, (vent, _) in man.items():
            anio = 2024 if clave.startswith("validacion") else 2025
            cobertura[clave] = f1.resumen_cobertura(man[clave][1], anio)
            cobertura[clave]["n_objetivo_valido"] = int(vent["n_objetivo_valido"].sum())
            cobertura[clave]["n_objetivo_faltante"] = int(vent["n_objetivo_faltante"].sum())
            ctx.log.info(f"{clave}: {cobertura[clave]['horas_unicas']} distinct hours, "
                         f"{cobertura[clave]['horas_solapadas']} overlapping, "
                         f"{cobertura[clave]['n_objetivo_valido']} valid targets")
        f1.tests_manifiesto(ctx, man, c)                         # T02-T05
        for clave in man:
            cv = cobertura[clave]
            ctx.result(f"{clave}.distinct_hours", cv["horas_unicas"], "h", f"distinct valid hours, {clave}",
                       "steps/02_forecast_windows/manifiesto_cobertura.json")
            ctx.result(f"{clave}.overlap_hours", cv["horas_solapadas"], "h", f"hours scored twice, {clave}",
                       "steps/02_forecast_windows/manifiesto_cobertura.json")
            ctx.result(f"{clave}.valid_targets", cv["n_objetivo_valido"], "h", f"valid targets, {clave}",
                       "steps/02_forecast_windows/manifiesto_cobertura.json")

    with ctx.step("write the manifests"):
        for clave, (vent, largo) in man.items():
            ctx.save_table(vent, f"manifiesto_ventanas_{clave}.csv",
                           f"Forecast windows of {clave}: origin, last admissible observation, valid targets")
            ctx.save_table(largo, f"manifiesto_horizontes_{clave}.csv.gz",
                           f"One row per (window, lead time) of {clave}, with lead-time band")
        ctx.save_json(cobertura, "manifiesto_cobertura.json", "Coverage of each calendar")
        ctx.save_json(D.manifest_hashes(man), "manifiesto_hashes.json",
                      "Content hashes of the manifests; later stages rebuild and verify them")


if __name__ == "__main__":
    raise SystemExit(run_stage("02_forecast_windows", main, RESULTS_VERSION))

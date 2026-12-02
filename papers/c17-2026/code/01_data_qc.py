# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 01_data_qc — ingestion, quality control and derived variables (RQ0).

Why: every later result rests on one processed hourly series. This stage reads
the raw CSV once, audits the hourly grid, flags suspicious values without
modifying them, derives the wind vector and the dew-point depression T_dep
(Magnus, Alduchov & Eskridge 1996) and verifies that time stamps are local
time (UTC-5) from the diurnal cycle.

Depends on: nothing (data/raw/<csv>, verified by SHA-256 against config.yaml).
Writes    : steps/01_data_qc/
            serie_procesada.parquet   processed series (+ split label) read by every stage
            serie_meta.json           content hash of that series (verified on every read)
            qc_banderas_horarias.csv.gz, qc_huecos_TT.csv, qc_resumen.json
Checks    : T01 complete hourly grid · T12 consistent derived variables · T13 local time
Methodology: src/c17_integrity.py (leer_csv, auditar_crudo, preparar_serie, ...).
"""

from __future__ import annotations

import _common as C
import _data as D
from _stage import run_stage

RESULTS_VERSION = 1


def main(ctx) -> None:
    import c17_integrity as f1

    c = D.cfg()
    D.require_parquet()
    with ctx.step("read raw CSV and audit the hourly grid"):
        csv = C.require_csv()
        crudo = f1.leer_csv(csv)
        audit = f1.auditar_crudo(crudo, c)
        ctx.result("csv_sha256", C.sha256_file(csv), "", "SHA-256 of the input CSV", C.CONFIG["data"]["csv"])
        ctx.result("raw_rows", audit["filas"], "rows", "rows in the raw CSV", "qc_resumen.json")

    with ctx.step("quality control and derived variables"):
        serie, flags = f1.preparar_serie(crudo, c)
        qc = f1.resumen_qc(serie, flags, c)
        zona = f1.verificar_zona_horaria(serie, c)
        huecos = f1.inventario_huecos(serie["TT"])
        f1.tests_estructura(ctx, audit, serie, zona, c)          # T01, T12, T13
        outages = int(qc["conteo_banderas"]["apagon_registrador"])
        ctx.result("hours_total", len(serie), "h", "hourly time stamps 2018-01-01 00:00 → 2025-12-31 23:00",
                   "steps/01_data_qc/serie_procesada.parquet")
        ctx.result("logger_outage_hours", outages, "h", "hours with all six variables missing",
                   "steps/01_data_qc/qc_resumen.json")
        ctx.result("tt_missing_hours", int(huecos["horas"].sum()) if len(huecos) else 0, "h",
                   "hours with missing TT (never imputed)", "steps/01_data_qc/qc_huecos_TT.csv")
        ctx.result("diurnal_max_hour", zona["hora_maximo_TT"], "h local", "hour of the mean TT maximum",
                   "steps/01_data_qc/qc_resumen.json")
        ctx.result("diurnal_min_hour", zona["hora_minimo_TT"], "h local", "hour of the mean TT minimum",
                   "steps/01_data_qc/qc_resumen.json")

    with ctx.step("write the processed series and the QC record"):
        ctx.save_table(D.series_frame(serie, c), "serie_procesada.parquet",
                       "Processed hourly series (QC applied, u, v, Td, Tdep, missing masks) with split label; "
                       "the only source of the series for every later stage")
        ctx.save_json({"sha256_contenido": f1.sha256_dataframe(serie), "filas": len(serie),
                       "columnas": [str(x) for x in serie.columns], "indice": "ts (local time, UTC-5, naive)"},
                      "serie_meta.json", "Content hash of the processed series, verified by every stage that reads it")
        ctx.save_table(flags.reset_index(), "qc_banderas_horarias.csv.gz",
                       "Hourly QC flags (informative except out-of-range values, which become NaN)")
        ctx.save_table(huecos, "qc_huecos_TT.csv", "Runs of missing TT: start, end, hours")
        ctx.save_json({"auditoria_cruda": audit, "qc": qc, "zona_horaria": zona}, "qc_resumen.json",
                      "Raw-grid audit, flag counts by year, time-zone check")


if __name__ == "__main__":
    raise SystemExit(run_stage("01_data_qc", main, RESULTS_VERSION))

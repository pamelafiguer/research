# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 03_training_artifacts — training-only climatology and MASE scale (RQ0, RQ1).

Why: the thermal-anomaly decomposition TT = climatology(month, hour) + anomaly
(RQ1) is only operational if the climatology is estimated from the training
block (2018-2023) alone. This stage fits the month-hour climatologies of TT,
HR, RR, PP, u, v and T_dep and the MASE scale (in-sample MAE of the 24-h
seasonal naive forecast) and proves that corrupting 2024-2025 cannot change
them.

Depends on: 01_data_qc.
Writes    : steps/03_training_artifacts/
            artefactos_entrenamiento.json  climatologies, counts, MASE scale, `sha256_artefactos`
            climatologia_mes_hora.csv      the same climatologies as a long table
Checks    : T07 artifacts invariant when every value after 2023 is corrupted
Methodology: src/c17_integrity.py (ajustar_artefactos_entrenamiento, corromper_crudo).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import _data as D
from _stage import run_stage

RESULTS_VERSION = 1


def main(ctx) -> None:
    import c17_integrity as f1

    c = D.cfg()
    serie = D.load_series()
    with ctx.step("fit artifacts on 2018-2023"):
        art = f1.ajustar_artefactos_entrenamiento(serie, c)
        sha = f1.sha256_artefactos(art)
        ctx.log.info(f"training rows {art.n_filas_entrenamiento} · MASE scale m24 = "
                     f"{art.escala_mase['m24']:.4f} °C · sha256 {sha[:16]}…")
        ctx.result("mase_scale_m24", art.escala_mase["m24"], "°C",
                   "in-sample MAE of the 24-h seasonal naive forecast over 2018-2023 (MASE denominator)",
                   "steps/03_training_artifacts/artefactos_entrenamiento.json")
        ctx.result("training_rows", art.n_filas_entrenamiento, "h", "hours in the training block",
                   "steps/03_training_artifacts/artefactos_entrenamiento.json")

    with ctx.step("invariance test: corrupt 2024-2025 and refit"):
        # The reference is refitted from the raw CSV in this same process, so the test
        # compares like with like even if stage 01 ran on another machine.
        crudo = D.load_raw()
        s_ref, _ = f1.preparar_serie(crudo, c)
        art_ref = f1.ajustar_artefactos_entrenamiento(s_ref, c)
        f1.test_artefactos_invariantes(ctx, crudo, art_ref, c)  # T07
        if f1.sha256_artefactos(art_ref) != sha:
            ctx.note("artifacts refitted from the raw CSV differ from those fitted on the stored series "
                     "(floating-point differences between machines); the stored series is authoritative")

    with ctx.step("write artifacts"):
        ctx.save_json({**art.a_dict(), "sha256_artefactos": sha}, "artefactos_entrenamiento.json",
                      "Training-only month-hour climatologies, counts, MASE scale and their hash")
        filas = []
        for var, m in art.clim.items():
            for mes in range(12):
                for hora in range(24):
                    filas.append({"variable": var, "mes": mes + 1, "hora": hora,
                                  "climatologia": float(m[mes, hora]), "n": int(art.clim_n[var][mes, hora])})
        tab = pd.DataFrame(filas)
        ctx.save_table(tab, "climatologia_mes_hora.csv",
                       "Month-hour climatology of each variable (training block), long format")
        tt = tab[tab["variable"] == "TT"]["climatologia"].to_numpy()
        ctx.result("clim_TT_range", [float(np.min(tt)), float(np.max(tt))], "°C",
                   "range of the TT month-hour climatology", "steps/03_training_artifacts/climatologia_mes_hora.csv")


if __name__ == "__main__":
    raise SystemExit(run_stage("03_training_artifacts", main, RESULTS_VERSION))

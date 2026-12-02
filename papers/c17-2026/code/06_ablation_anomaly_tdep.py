# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 06_ablation_anomaly_tdep — 2x2x2 factorial ablation in LightGBM (RQ1, RQ2).

Why: RQ1 asks whether the thermal-anomaly decomposition preserves predictive
skill; RQ2 asks the same of the causal thermodynamic predictor T_dep and of the
wind vector. A full 2^3 design isolates each factor and its interactions with
every other setting held fixed:

    A  wind history (u, v)          off / on
    B  T_dep history                off / on
    C  target                       absolute TT / anomaly TT - clim(month, hour)

All eight models share the training rows, hyperparameters (LightGBM), rainfall
policy P2 and scenario C0. The cell (A+, B+, C+) is the main LightGBM of stage
05 and is reloaded from the shared model cache, not retrained. Factorial
effects here are point estimates (Yates); their window-bootstrap intervals and
tests are computed in 15_statistical_inference.

Depends on: 05_trees_benchmark (training-matrix summary and the main model).
Writes    : steps/06_ablation_anomaly_tdep/
            predicciones_ablacion.parquet       8 configurations x 3 sets x 12 windows x 720 h
            metricas_ablacion.csv               MAE, RMSE, MBE, MASE by set and band
            ablacion_2x2x2_mae.csv              wide table: factor levels x (set, band)
            ablacion_efectos_factoriales.csv    Yates effects (negative = the '+' level lowers MAE)
            modelos_entrenados.csv
Checks    : F2-T04 save/load round trip of the eight models
Methodology: src/c17_boosted_trees.py (EspecModelo, efectos_factoriales).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import _data as D
from _stage import run_stage

RESULTS_VERSION = 1


def main(ctx) -> None:
    import c17_boosted_trees as f2

    c, serie, art, man = D.bundle()
    c2 = f2.ConfigF2()
    sha_csv = D.csv_sha256()
    ablacion = D.tree_specs(c2)["ablacion"]
    etq = {e.id: e for e in ablacion}

    with ctx.step("training matrix (same rows as 05)"):
        M = D.training_matrix(serie, art, c, c2, ctx.smoke)
        D.verify_matrix_summary(M)

    with ctx.step("train or load the eight configurations"):
        modelos, info = D.train_trees(ablacion, M, serie, art, c, c2, man, sha_csv)
        del M
        ctx.check("F2-T04", "Persistence: reloaded ablation models predict exactly as in memory",
                  bool(info["roundtrip_identico"].all()), f"{int(info['roundtrip_identico'].sum())}/{len(info)} models")

    with ctx.step("predict every window and estimate factorial effects"):
        pred = D.predict_trees(modelos, ablacion, serie, art, c, man)
        met = f2.tabla_metricas(pred, art.escala_mase["m24"], c)
        efectos = f2.efectos_factoriales(met, ablacion)
        tr_orden = ["global"] + [f"{a:03d}-{b:03d}" for a, b in c.tramos_horizonte]
        abl = met.copy()
        abl["viento"] = abl["modelo"].map(lambda m: etq[m].viento)
        abl["Tdep"] = abl["modelo"].map(lambda m: etq[m].tdep)
        abl["objetivo"] = abl["modelo"].map(lambda m: etq[m].objetivo)
        ancha = abl.pivot_table(index=["viento", "Tdep", "objetivo", "modelo"], columns=["conjunto", "tramo"],
                                values="MAE")
        ancha = ancha.reindex(columns=pd.MultiIndex.from_product([list(man), tr_orden]), fill_value=np.nan)
        ancha.columns = [f"{a}|{b}" for a, b in ancha.columns]
        e = efectos[(efectos["conjunto"] == "prueba_corregido") & (efectos["tramo"] == "global")].iloc[0]
        for k, rq in (("C_anomalia", "RQ1"), ("B_Tdep", "RQ2"), ("A_viento", "RQ2")):
            ctx.result(f"effect_test_global.{k}", float(e[k]), "°C",
                       f"Yates effect of factor {k} on global MAE, test 2025 (point estimate; negative = helps)",
                       "steps/06_ablation_anomaly_tdep/ablacion_efectos_factoriales.csv", rq=rq)
        g = met[(met["conjunto"] == "prueba_corregido") & (met["tramo"] == "global")].set_index("modelo")["MAE"]
        ctx.result("mae_test_range", [float(g.min()), float(g.max())], "°C",
                   "range of global test MAE across the eight configurations",
                   "steps/06_ablation_anomaly_tdep/metricas_ablacion.csv")
        ctx.log.info("global MAE by configuration:\n" + met[met["tramo"] == "global"]
                     .pivot(index="modelo", columns="conjunto", values="MAE").round(4).to_string())

    with ctx.step("write"):
        ctx.save_table(pred, "predicciones_ablacion.parquet", "Forecasts of the eight ablation configurations")
        ctx.save_table(met, "metricas_ablacion.csv", "Ablation metrics by set and lead-time band")
        ctx.save_table(ancha.reset_index(), "ablacion_2x2x2_mae.csv",
                       "MAE of each configuration (rows: wind, T_dep, target) by set|band (columns)")
        ctx.save_table(efectos, "ablacion_efectos_factoriales.csv",
                       "Yates effects A (wind), B (T_dep), C (anomaly) and interactions, by set and band; "
                       "effect = mean MAE at '+' minus mean MAE at '-'")
        ctx.save_table(info, "modelos_entrenados.csv", "Trained or cached ablation models and their checks")


if __name__ == "__main__":
    raise SystemExit(run_stage("06_ablation_anomaly_tdep", main, RESULTS_VERSION))

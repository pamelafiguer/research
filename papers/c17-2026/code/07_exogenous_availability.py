# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 07_exogenous_availability — what exogenous information is available, and what it is worth (RQ5).

Why: the second half of the research question asks how the picture changes
with the availability of exogenous predictors. Two contrasts answer it with
the main LightGBM configuration held fixed:

  Rainfall policy (operational, C0), applied to the rainfall history:
    P0  no rainfall predictor
    P1  missing hours filled with 0, plus the fraction of missing hours
    P2  missing hours filled with the training month-hour climatology, plus
        the fraction of missing hours (main configuration)
  Exogenous oracle (C1, NOT operational, diagnostic only):
    the same model also receives humidity, wind (u, v) and T_dep OBSERVED at
    the valid time, i.e. a perfect exogenous forecast. C1 bounds what a
    numerical weather prediction feed could add; it is never compared with
    operational models as if it were one.

P2 is the main model of stage 05 and is reloaded from the shared cache.

Depends on: 06_ablation_anomaly_tdep (runs after the ablation so the main model is cached once).
Writes    : steps/07_exogenous_availability/
            predicciones_exogenas.parquet                 P0, P1 and C1 forecasts
            metricas_exogenas.csv                         P0, P1, P2 and C1 metrics
            precipitacion_P0_P1_P2.csv                    MAE and ΔMAE vs P2 by set and band
            precipitacion_ventanas_con_RR_faltante.csv    missing rainfall in each window's 720-h look-back
            modelos_entrenados.csv
Checks    : F2-T04 save/load round trip · F2-T06 C1 oracle columns identical between
            training and inference
Methodology: src/c17_boosted_trees.py (politica_rr, escenario C1, oraculo_desde_serie).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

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
    principal, c1 = specs["principal"], specs["c1"]
    nuevas = [e for e in specs["precipitacion"] if e != principal] + [c1]
    con_p2 = [principal] + [e for e in specs["precipitacion"] if e != principal] + [c1]   # legacy row order

    with ctx.step("training matrix (same rows as 05)"):
        M = D.training_matrix(serie, art, c, c2, ctx.smoke)
        D.verify_matrix_summary(M)

    with ctx.step("train or load P0, P1, P2 (main) and C1"):
        modelos, info = D.train_trees(con_p2, M, serie, art, c, c2, man, sha_csv)
        del M
        ctx.check("F2-T04", "Persistence: reloaded models predict exactly as in memory",
                  bool(info["roundtrip_identico"].all()), f"{int(info['roundtrip_identico'].sum())}/{len(info)} models")

    with ctx.step("C1 oracle equivalence"):
        _, _, ctx_c, _ = D.control_inputs(serie, art, c, c2, man)
        ctx_f = f1.construir_contexto(serie, ctx_c.origen, c, art, modo="fuga_total", _permitir_fuga=True)
        cols_or = [f"{v}_fut_ORACULO" for v in f2.VARS_ORACULO]
        a = f2.construir_caracteristicas(ctx_f, art, c2, cols_or)
        b = f2.oraculo_desde_serie(serie, ctx_f.fechas_validas)
        ctx.check("F2-T06", "C1: oracle columns identical between training and inference",
                  bool(np.array_equal(a, b, equal_nan=True)))

    with ctx.step("predict every window"):
        pred_all = D.predict_trees(modelos, con_p2, serie, art, c, man)
        met = f2.tabla_metricas(pred_all, art.escala_mase["m24"], c)
        pred = pred_all[pred_all["modelo"].isin([e.id for e in nuevas])].reset_index(drop=True)

    with ctx.step("rainfall-policy contrast and missing-rainfall windows"):
        pre = met[met["modelo"].isin([e.id for e in specs["precipitacion"]])].copy()
        pre["politica_rr"] = pre["modelo"].str.split("|").str[4]
        ref = pre[pre["politica_rr"] == "P2"].set_index(["conjunto", "tramo"])["MAE"]
        pre["delta_MAE_vs_P2"] = pre.apply(lambda r: r["MAE"] - ref.loc[(r["conjunto"], r["tramo"])], axis=1)
        vent_rr = []
        for conj, (vent, _) in man.items():
            for _, w in vent.iterrows():
                t0 = pd.Timestamp(w["origen_t0"])
                hh = serie.loc[t0 - pd.Timedelta(hours=c2.lookback_h): t0 - pd.Timedelta(hours=1), "RR"]
                vent_rr.append({"conjunto": conj, "ventana_k": int(w["ventana_k"]), "origen_t0": t0,
                                "horas_RR_faltante_en_lookback": int(hh.isna().sum())})
        vent_rr = pd.DataFrame(vent_rr)
        g = pre[(pre["conjunto"] == "prueba_corregido") & (pre["tramo"] == "global")].set_index("politica_rr")
        for pol in ("P0", "P1"):
            ctx.result(f"delta_mae_test.{pol}_minus_P2", float(g.loc[pol, "delta_MAE_vs_P2"]), "°C",
                       f"global test MAE of policy {pol} minus P2 (point estimate)",
                       "steps/07_exogenous_availability/precipitacion_P0_P1_P2.csv", rq="RQ5")
        gm = met[(met["conjunto"] == "prueba_corregido") & (met["tramo"] == "global")].set_index("modelo")["MAE"]
        ctx.result("mae_test.C1_oracle", float(gm[c1.id]), "°C",
                   "global test MAE with exogenous variables observed at the valid time (NOT operational)",
                   "steps/07_exogenous_availability/metricas_exogenas.csv", rq="RQ5")
        ctx.result("mae_test.C0_main", float(gm[principal.id]), "°C",
                   "global test MAE of the same model under operational constraints",
                   "steps/07_exogenous_availability/metricas_exogenas.csv", rq="RQ5")
        ctx.result("windows_with_missing_rainfall", int((vent_rr["horas_RR_faltante_en_lookback"] > 0).sum()),
                   "windows", "windows whose look-back contains missing rainfall (where P1 and P2 can differ)",
                   "steps/07_exogenous_availability/precipitacion_ventanas_con_RR_faltante.csv",
                   total=int(len(vent_rr)))

    with ctx.step("write"):
        ctx.save_table(pred, "predicciones_exogenas.parquet",
                       "Forecasts of P0, P1 (operational) and C1 (exogenous oracle, NOT operational)")
        ctx.save_table(met, "metricas_exogenas.csv", "Metrics of P0, P1, P2 (main) and C1 by set and band")
        ctx.save_table(pre, "precipitacion_P0_P1_P2.csv", "Rainfall-policy MAE and ΔMAE vs P2 by set and band")
        ctx.save_table(vent_rr, "precipitacion_ventanas_con_RR_faltante.csv",
                       "Missing rainfall hours in the 720-h look-back of every window")
        ctx.save_table(info, "modelos_entrenados.csv", "Trained or cached models of this stage and their checks")


if __name__ == "__main__":
    raise SystemExit(run_stage("07_exogenous_availability", main, RESULTS_VERSION))

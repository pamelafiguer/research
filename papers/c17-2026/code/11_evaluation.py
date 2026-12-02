# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 11_evaluation — one table of every forecast, point metrics and the RQ3 hierarchy.

Why: every comparison of the paper must use the same windows, lead times and
observations. This stage merges the forecasts of stages 04-09 into one long
table (legacy model order), verifies that every model covers the same 3 x 12
x 720 grid with the same target, recomputes MAE, RMSE, MBE and MASE by
lead-time band, and ranks the operational models in each band (RQ3:
"how much does the performance hierarchy change with the lead-time regime").
Skill is reported against the month-hour climatology (1 - MAE / MAE_clim).
The ranking is descriptive; whether gaps are distinguishable from sampling
noise is decided in 15_statistical_inference.

Depends on: 04_operational_audit, 05_trees_benchmark, 06_ablation_anomaly_tdep,
            07_exogenous_availability, 08_lstm, 09_tft.
Writes    : steps/11_evaluation/
            predicciones_combinadas.parquet   every model x set x window x lead time (y, yhat, q10/q50/q90)
            metricas_puntuales_todas.csv      MAE, RMSE, MBE, MASE by model, set and band
            mae_por_ventana_todas.csv         MAE per model and window (the unit of inference)
            tabla_comparativa_modelos.csv     references, four tree families, networks, C1 flagged
            jerarquia_por_tramo.csv           rank, MAE, skill vs climatology, per band (test 2025)
            reconciliacion_cifras_previas.csv MAE on the original calendar vs the earlier figures
Checks    : EV-T01 the main LightGBM forecasts are identical in 05 and 06 (cache reuse is exact) ·
            EV-T02 every model covers the full grid with the same observations
Methodology: src/c17_boosted_trees.py (tabla_metricas, mae_por_ventana).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import _common as C
import _data as D
from _stage import run_stage

RESULTS_VERSION = 1

OPERATIONAL = [D.CLIM, D.PERS, D.PRINCIPAL, "XGBoost|W1|D1|anom|P2|C0", "CatBoost|W1|D1|anom|P2|C0",
               "RandomForest|W1|D1|anom|P2|C0", "LSTM", "TFT", "TFT_sens_lr"]


def combined_predictions(ctx) -> pd.DataFrame:
    import c17_boosted_trees as f2
    c2 = f2.ConfigF2()
    sp = D.tree_specs(c2)
    S = C.STEPS
    refs = D.read_long(S / "04_operational_audit" / "predicciones_referencias.parquet")
    arb = D.read_long(S / "05_trees_benchmark" / "predicciones_arboles.parquet")
    abl = D.read_long(S / "06_ablation_anomaly_tdep" / "predicciones_ablacion.parquet")
    exo = D.read_long(S / "07_exogenous_availability" / "predicciones_exogenas.parquet")
    lstm = D.read_long(S / "08_lstm" / "predicciones_lstm.parquet")
    tft = D.read_long(S / "09_tft" / "predicciones_tft.parquet")

    a = arb[arb["modelo"] == D.PRINCIPAL].reset_index(drop=True)
    b = abl[abl["modelo"] == D.PRINCIPAL].reset_index(drop=True)
    ctx.check("EV-T01", "Main LightGBM forecasts bitwise identical in 05_trees_benchmark and 06_ablation "
              "(one model, reused through the cache)", bool(a.equals(b)), f"{len(a)} rows")

    def take(df, ids):
        return [df[df["modelo"] == m] for m in ids if m in set(df["modelo"])]

    orden = (take(refs, [D.CLIM, D.PERS]) + take(abl, [e.id for e in sp["ablacion"]])
             + take(exo, [e.id for e in sp["precipitacion"] if e != sp["principal"]])
             + take(arb, [e.id for e in sp["familias"] if e != sp["principal"]])
             + take(exo, [sp["c1"].id]))
    trees = pd.concat(orden, ignore_index=True).assign(q10=np.nan, q50=np.nan, q90=np.nan)
    comb = pd.concat([trees, lstm, tft], ignore_index=True)
    comb["origen_t0"] = pd.to_datetime(comb["origen_t0"])
    comb["fecha_valida"] = pd.to_datetime(comb["fecha_valida"])
    return comb


def hierarchy(met: pd.DataFrame, models: list) -> pd.DataFrame:
    filas = []
    for (conj, tramo), g in met[met["modelo"].isin(models)].groupby(["conjunto", "tramo"], sort=False):
        g = g.set_index("modelo")
        clim = float(g.loc[D.CLIM, "MAE"])
        r = g["MAE"].rank(method="min").astype(int)
        for m in g.index:
            filas.append({"conjunto": conj, "tramo": tramo, "modelo": m, "rango_MAE": int(r[m]),
                          "MAE": float(g.loc[m, "MAE"]), "habilidad_vs_climatologia": 1 - float(g.loc[m, "MAE"]) / clim,
                          "MBE": float(g.loc[m, "MBE"]), "n": int(g.loc[m, "n"])})
    return pd.DataFrame(filas).sort_values(["conjunto", "tramo", "rango_MAE"], kind="stable").reset_index(drop=True)


def main(ctx) -> None:
    import c17_boosted_trees as f2

    c = D.cfg()
    escala = float(C.read_json(C.STEPS / "03_training_artifacts" / "artefactos_entrenamiento.json")
                   ["escala_mase"]["m24"])
    c2 = f2.ConfigF2()
    sp = D.tree_specs(c2)

    with ctx.step("merge forecasts of stages 04-09"):
        comb = combined_predictions(ctx)
        modelos = list(dict.fromkeys(comb["modelo"]))
        ctx.log.info(f"{len(modelos)} models: {modelos}")
        n_ok, y_ok = True, True
        for conj, g in comb.groupby("conjunto", sort=False):
            K = g["ventana_k"].nunique()
            ref = None
            for m, gm in g.groupby("modelo", sort=False):
                n_ok &= len(gm) == K * c.horizonte
                y = gm.sort_values(["ventana_k", "h"])["y"].to_numpy()
                if ref is None:
                    ref = y
                y_ok &= bool(np.array_equal(y, ref, equal_nan=True))
        ctx.check("EV-T02", "Every model covers 12 windows x 720 h per set with the same observations",
                  n_ok and y_ok, f"{len(modelos)} models x {comb['conjunto'].nunique()} sets")

    with ctx.step("point metrics, per-window MAE and hierarchy by lead-time band"):
        met = f2.tabla_metricas(comb, escala, c)
        mvent = f2.mae_por_ventana(comb)
        ids_comp = [D.CLIM, D.PERS] + [e.id for e in sp["familias"]] + ["LSTM", "TFT", "TFT_sens_lr", sp["c1"].id]
        comp = met[met["modelo"].isin(ids_comp)].copy()
        comp["escenario"] = np.where(comp["modelo"].str.endswith("|C1"), "C1 diagnostic, NOT operational",
                                     "C0 operational")
        jer = hierarchy(met, [m for m in OPERATIONAL if m in modelos])
        jt = jer[jer["conjunto"] == "prueba_corregido"]
        for tramo, g in jt.groupby("tramo", sort=False):
            best = g.iloc[0]
            ctx.result(f"best_model_test.{tramo}", best["modelo"], "", f"lowest MAE among operational models, "
                       f"band {tramo}, test 2025 (descriptive)", "steps/11_evaluation/jerarquia_por_tramo.csv",
                       rq="RQ3", mae=float(best["MAE"]), skill_vs_climatology=float(best["habilidad_vs_climatologia"]))
        g = met[(met["conjunto"] == "prueba_corregido") & (met["tramo"] == "global")].set_index("modelo")["MAE"]
        for m in [x for x in OPERATIONAL if x in g.index] + [sp["c1"].id]:
            ctx.result(f"mae_test_global.{m}", float(g[m]), "°C", f"global MAE of {m}, test 2025 corrected",
                       "steps/11_evaluation/metricas_puntuales_todas.csv")

    with ctx.step("reconciliation with the earlier figures (original calendar)"):
        etq = {e.id: e for e in sp["ablacion"]}
        recon = list(dict.fromkeys([e.id for e in sp["ablacion"]] + [e.id for e in sp["familias"]] + [sp["c1"].id]
                                   + [D.CLIM, D.PERS]))
        rec = (met[(met["tramo"] == "global") & met["modelo"].isin(recon)]
               .pivot(index="modelo", columns="conjunto", values="MAE").reindex(recon))
        for v in c2.valores_previos:
            rec[f"Δ_vs_{v:.4f}_prueba_original"] = rec["prueba_original"] - v
        rec.insert(0, "descripcion", [etq[i].etiqueta_ablacion if i in etq else
                                      ("C1 exogenous oracle (NOT operational)" if i.endswith("|C1") else i)
                                      for i in rec.index])

    with ctx.step("write"):
        ctx.save_table(comb, "predicciones_combinadas.parquet",
                       "Every forecast: model, set, window, lead time, valid time, y, yhat, q10/q50/q90 (TFT only)")
        ctx.save_table(met, "metricas_puntuales_todas.csv", "MAE, RMSE, MBE, MASE by model, set and band")
        ctx.save_table(mvent, "mae_por_ventana_todas.csv", "MAE per model and forecast window")
        ctx.save_table(comp, "tabla_comparativa_modelos.csv",
                       "Main comparison: references, tree families, networks; C1 flagged as NOT operational")
        ctx.save_table(jer, "jerarquia_por_tramo.csv",
                       "Operational models ranked by MAE in each lead-time band, with skill vs climatology")
        ctx.save_table(rec.reset_index(), "reconciliacion_cifras_previas.csv",
                       "Global MAE per set and difference with the previously reported figures")


if __name__ == "__main__":
    raise SystemExit(run_stage("11_evaluation", main, RESULTS_VERSION))

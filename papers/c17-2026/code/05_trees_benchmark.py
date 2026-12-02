# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 05_trees_benchmark — direct multi-horizon tree ensembles, main configuration (RQ3).

Why: RQ3 compares model families under the same operational information set.
This stage trains LightGBM, XGBoost and CatBoost with the hyperparameters of
the original submission, and a declared Random Forest, all in the main
configuration fixed before seeing any result: wind and T_dep history, anomaly
target, precipitation policy P2, scenario C0. One model per family predicts
the 720 lead times directly (the lead time h is a predictor), so no forecast
is ever fed back as an input.

Training rows: every (daily 00:00 origin, lead time) of 2018-2023 whose target
is observed (1,518,262 rows in full mode); smoke mode uses one origin per week.

Depends on: 04_operational_audit (the audit must pass before any model is trained).
Writes    : steps/05_trees_benchmark/
            predicciones_arboles.parquet        4 families x 3 sets x 12 windows x 720 h
            metricas_arboles.csv                MAE, RMSE, MBE, MASE by set and band
            resumen_matriz_entrenamiento.json   training-matrix summary (also the cache key input)
            modelos_entrenados.csv              origin (trained/cache), seconds, round-trip check
            importancia_LightGBM_principal.csv  gain and split importance
            hiperparametros.csv, diccionario_variables.csv
            outputs/models/trees/<model>__<key>/  saved models (reused by 06, 07 and 10)
Checks    : F2-T01 feature sets match every factor · F2-T02 causal training rows ·
            F2-T03 precipitation policies · F2-T04 save/load round trip ·
            F2-T05 bitwise-deterministic retraining
Methodology: src/c17_boosted_trees.py.
"""

from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd

import _data as D
from _stage import StageError, run_stage

RESULTS_VERSION = 1


def feature_checks(ctx, especs, c2, f2) -> None:
    ok = True
    for e in especs:
        cols = f2.columnas_modelo(e, c2)
        ok &= (any(x.startswith(("u_", "v_")) for x in cols) == e.viento)
        ok &= (any(x.startswith("Tdep_") for x in cols) == e.tdep)
        rep_ok = "TT_anom_lag1" if e.objetivo == "anomalia" else "TT_abs_lag1"
        rep_no = "TT_abs_lag1" if e.objetivo == "anomalia" else "TT_anom_lag1"
        ok &= rep_ok in cols and rep_no not in cols
        ok &= (any(x.startswith(("RR_", "falta_RR")) for x in cols) == (e.politica_rr != "P0"))
        ok &= all(not x.startswith(f"RR_{p}") for p in ("P1", "P2") if p != e.politica_rr for x in cols)
        ok &= (any(x.endswith("_ORACULO") for x in cols) == (e.escenario == "C1"))
        ok &= len(set(cols)) == len(cols)
    ctx.check("F2-T01", "Feature sets consistent with every factor (wind, T_dep, target, rainfall policy, "
              "scenario); C0 has no oracle column", ok, f"{len(especs)} specifications")


def main(ctx) -> None:
    import c17_boosted_trees as f2
    import c17_integrity as f1

    c, serie, art, man = D.bundle()
    c2 = f2.ConfigF2()
    paso = D.tree_step(c2, ctx.smoke)
    sha_csv = D.csv_sha256()
    specs = D.tree_specs(c2)
    principal, familias = specs["principal"], specs["familias"]
    todas = []
    for e in specs["ablacion"] + specs["precipitacion"] + familias + [specs["c1"]]:
        if e not in todas:
            todas.append(e)

    with ctx.step("feature specification"):
        dicc = f2.diccionario_variables(c2)
        feature_checks(ctx, todas, c2, f2)
        ctx.log.info(f"{len(f2.columnas_superset(c2))} columns in the superset · "
                     f"{len(f2.columnas_modelo(principal, c2))} in the main configuration")

    with ctx.step(f"training matrix (origins every {paso} h)"):
        M = D.training_matrix(serie, art, c, c2, ctx.smoke)
        for k, v in M.resumen.items():
            ctx.log.info(f"{k}: {v}")
        if list(M.columnas) != list(f2.columnas_superset(c2)):
            raise StageError("training-matrix columns differ from columnas_superset(): the control probe "
                             "used to verify cached models would be misaligned")
        fin = pd.Timestamp(c.fin_entrenamiento)
        ctx.check("F2-T02", "Training rows: targets <= end of training, history <= t0 - 1 h, origins at "
                  "00:00, target never imputed",
                  pd.Timestamp(M.fecha_valida.max()) <= fin and M.resumen["max_historia_menos_origen_h"] == -1.0
                  and bool((pd.DatetimeIndex(M.origen).hour == c2.hora_origen).all())
                  and not np.isnan(M.y_abs).any(), f"last valid time {pd.Timestamp(M.fecha_valida.max())}")
        cP1 = [M.columnas.index(f"RR_P1_sum{V}") for V in c2.ventanas]
        cP2 = [M.columnas.index(f"RR_P2_sum{V}") for V in c2.ventanas]
        cF = [M.columnas.index(f"falta_RR_frac{V}") for V in c2.ventanas]
        sin = M.X[:, cF] == 0
        n_con = int((~sin[:, -1]).sum())
        ctx.check("F2-T03", "P1 and P2 coincide without missing rainfall and P2 >= P1 with it",
                  bool(np.all((M.X[:, cP1] == M.X[:, cP2])[sin])) and bool(np.all((M.X[:, cP2] >= M.X[:, cP1])[~sin])),
                  f"rows with missing rainfall in the 360-h window: {n_con} ({100 * n_con / len(M.y_abs):.2f} %)")
        ctx.result("training_rows", M.resumen["filas_objetivo_valido"], "rows",
                   "(origin, lead time) training rows with observed target",
                   "steps/05_trees_benchmark/resumen_matriz_entrenamiento.json",
                   origins=M.resumen["n_origenes"], origin_step_h=paso)

    with ctx.step("train or load the four families"):
        modelos, info = D.train_trees(familias, M, serie, art, c, c2, man, sha_csv)
        ctx.check("F2-T04", "Persistence: reloaded model predicts exactly as the in-memory model",
                  bool(info["roundtrip_identico"].all()), f"{int(info['roundtrip_identico'].sum())}/{len(info)} models")
        Xc, _, _, _ = D.control_inputs(serie, art, c, c2, man)

    with ctx.step("deterministic retraining (LightGBM, subset)"):
        cols_p = f2.columnas_modelo(principal, c2)
        n_sub = min(c2.n_filas_test_determinismo, len(M.y_abs))
        Xs, ys = M.sub(cols_p)[:n_sub], M.y_anom[:n_sub]
        idx = [M.columnas.index(x) for x in cols_p]
        preds = []
        for _ in range(2):
            f1.fijar_semilla(c.semilla)
            est = f2._crear_estimador("LightGBM", c2.params("LightGBM"), c.semilla)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est.fit(Xs, ys)
            preds.append(est.predict(Xc[:, idx]))
        ctx.check("F2-T05", "Two retrainings with seed 42 give bitwise-identical predictions",
                  bool(np.array_equal(preds[0], preds[1])), f"{n_sub} rows")
        del Xs

    with ctx.step("predict every window"):
        t0 = time.perf_counter()
        pred = D.predict_trees(modelos, familias, serie, art, c, man)
        met = f2.tabla_metricas(pred, art.escala_mase["m24"], c)
        ctx.log.info(f"windows predicted in {time.perf_counter() - t0:.1f} s")
        g = met[(met["conjunto"] == "prueba_corregido") & (met["tramo"] == "global")].set_index("modelo")
        for e in familias:
            ctx.result(f"mae_test.{e.familia}", float(g.loc[e.id, "MAE"]), "°C",
                       f"global MAE of {e.familia} (main configuration), test 2025 corrected",
                       "steps/05_trees_benchmark/metricas_arboles.csv")

    with ctx.step("importance, hyperparameters and records"):
        b = modelos[principal.id].estimador
        imp = pd.DataFrame({"variable": f2.columnas_modelo(principal, c2),
                            "ganancia": b.feature_importance(importance_type="gain"),
                            "divisiones": b.feature_importance(importance_type="split")})
        imp["ganancia_rel"] = imp["ganancia"] / imp["ganancia"].sum()
        imp = imp.sort_values("ganancia", ascending=False).merge(
            dicc[["columna", "tipo", "factor"]], left_on="variable", right_on="columna", how="left").drop(columns="columna")
        hiper = pd.DataFrame([{"familia": f, "parametro": k, "valor": v,
                               "fuente": "manuscript" if f != "RandomForest" else "own (not documented in the manuscript)"}
                              for f in ("LightGBM", "XGBoost", "CatBoost", "RandomForest")
                              for k, v in c2.params(f).items()])
        nl = dict(c2.lightgbm)
        hiper = pd.concat([hiper, pd.DataFrame([{
            "familia": "LightGBM", "parametro": "hojas_efectivas_max", "valor": min(nl["num_leaves"], 2 ** nl["max_depth"]),
            "fuente": f"derived: min(num_leaves={nl['num_leaves']}, 2^max_depth={2 ** nl['max_depth']})"}])],
            ignore_index=True)
        ctx.save_table(pred, "predicciones_arboles.parquet",
                       "Tree forecasts, main configuration: model, set, window, lead time, y, yhat")
        ctx.save_table(met, "metricas_arboles.csv", "Tree-model metrics by set and lead-time band")
        ctx.save_json(M.resumen, "resumen_matriz_entrenamiento.json",
                      "Training-matrix summary: origins, rows, last valid time (input of the model cache key)")
        ctx.save_table(info, "modelos_entrenados.csv", "Trained or cached tree models and their checks")
        ctx.save_table(imp, "importancia_LightGBM_principal.csv", "LightGBM gain and split importance (descriptive)")
        ctx.save_table(hiper, "hiperparametros.csv", "Hyperparameters and their source")
        ctx.save_table(dicc, "diccionario_variables.csv", "Every predictor: type, factor, in the main configuration?")
        ctx.result("lightgbm_effective_max_leaves", min(nl["num_leaves"], 2 ** nl["max_depth"]), "leaves",
                   "num_leaves=62 has no effect at max_depth=4", "steps/05_trees_benchmark/hiperparametros.csv")


if __name__ == "__main__":
    raise SystemExit(run_stage("05_trees_benchmark", main, RESULTS_VERSION))

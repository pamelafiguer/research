# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 12_calibration — calibration hierarchy on a common footing (RQ4).  NEW ANALYSIS.

Why: RQ4 asks how the hierarchy changes when models are judged on calibration
instead of point accuracy. Only the TFT emits quantiles natively, so comparing
it with point models needs a common, operational way to turn a point forecast
into a P10/P50/P90 forecast. This stage uses the simplest one that respects
the protocol:

  residual quantiles  r_q(band) = empirical q-quantile of (y - yhat) over the
                      12 VALIDATION windows of 2024, per lead-time band,
                      q in {0.1, 0.5, 0.9};
  recalibrated model  P_q(t0, h) = yhat(t0, h) + r_q(band(h)).

2025 is never used to fit r_q. The same recalibration is applied to the TFT
P50 ("TFT#cal") so the native TFT quantiles can be compared with a
residual-based interval built from its own median. Calibration is scored on
2025 with the window bootstrap of 15_statistical_inference (PICP, MPIW, tail
shares and quantile loss, 95 % percentile intervals over the 12 origins).

This analysis was NOT in the original submission: review it before citing.

Depends on: 11_evaluation.
Writes    : steps/12_calibration/
            cuantiles_residuales_validacion.csv  r_q per model and band (fitted on 2024)
            calibracion_metricas.csv             PICP, MPIW, tails, QL with 95 % CI, per model, set and band
            jerarquia_calibracion.csv            ranks by quantile loss and by |PICP - 0.80|
Checks    : CAL-T01 residual quantiles use validation hours only · CAL-T02 recalibrated
            quantiles monotone · CAL-T03 in-sample validation coverage close to nominal (sanity)
Methodology: src/c17_statistics.py (construir_paneles, probabilisticas_con_ic); this file.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import _common as C
import _data as D
from _stage import run_stage

RESULTS_VERSION = 1

POINT_MODELS = [D.PRINCIPAL, "XGBoost|W1|D1|anom|P2|C0", "CatBoost|W1|D1|anom|P2|C0",
                "RandomForest|W1|D1|anom|P2|C0", "LSTM", "TFT", "TFT_sens_lr", D.CLIM, D.PERS]
NATIVE = ["TFT", "TFT_sens_lr"]
SUFFIX = "#cal"


def display(m: str) -> str:
    return D.display_name(m) if m.endswith(SUFFIX) else f"{D.display_name(m)} (native quantiles)"


def main(ctx) -> None:
    import c17_statistics as st

    c = D.cfg()
    cal = C.CONFIG["calibration"]
    qs = tuple(float(q) for q in cal["quantiles"])
    if qs != (0.1, 0.5, 0.9):
        raise ValueError("calibration.quantiles must be [0.1, 0.5, 0.9]: the scoring code is written for P10/P50/P90")
    fit_set, eval_sets = cal["fit_set"], list(cal["eval_sets"])
    B = int(C.CONFIG["smoke"]["bootstrap_B"]) if ctx.smoke else st.ConfigF4().B
    c4 = st.ConfigF4(B=B)
    tramos = ["global"] + [f"{a:03d}-{b:03d}" for a, b in c.tramos_horizonte]
    bands = tramos[1:]

    with ctx.step("load forecasts"):
        comb = D.read_long(C.STEPS / "11_evaluation" / "predicciones_combinadas.parquet")
        point = [m for m in POINT_MODELS if m in set(comb["modelo"])]
        native = [m for m in NATIVE if m in set(comb["modelo"])]
        ctx.log.info(f"recalibrating {len(point)} point models; native quantiles: {native}")

    with ctx.step(f"fit residual quantiles on {fit_set}"):
        fit = comb[(comb["conjunto"] == fit_set) & comb["modelo"].isin(point)].dropna(subset=["y"])
        ctx.check("CAL-T01", "Residual quantiles fitted on validation hours only (all valid times < 2025-01-01)",
                  bool(pd.to_datetime(fit["fecha_valida"]).max() < pd.Timestamp(c.inicio_prueba)),
                  f"last valid time used {pd.to_datetime(fit['fecha_valida']).max()}")
        fit = fit.assign(r=fit["y"] - fit["yhat"])
        rq = (fit.groupby(["modelo", "tramo"])["r"].quantile(list(qs)).unstack()
              .rename(columns={0.1: "r_q10", 0.5: "r_q50", 0.9: "r_q90"}).reset_index())
        rq["n_horas_validacion"] = fit.groupby(["modelo", "tramo"]).size().reindex(
            pd.MultiIndex.from_frame(rq[["modelo", "tramo"]])).to_numpy()

    with ctx.step("build recalibrated quantile forecasts"):
        sub = comb[comb["modelo"].isin(point)].merge(rq[["modelo", "tramo", "r_q10", "r_q50", "r_q90"]],
                                                    on=["modelo", "tramo"], how="left")
        cal_df = sub.assign(q10=sub["yhat"] + sub["r_q10"], q50=sub["yhat"] + sub["r_q50"],
                            q90=sub["yhat"] + sub["r_q90"], modelo=sub["modelo"] + SUFFIX
                            ).drop(columns=["r_q10", "r_q50", "r_q90"])
        ctx.check("CAL-T02", "Recalibrated quantiles monotone (P10 <= P50 <= P90)",
                  bool(((cal_df["q10"] <= cal_df["q50"]) & (cal_df["q50"] <= cal_df["q90"])).all()),
                  f"{len(cal_df)} rows")
        allq = pd.concat([comb[comb["modelo"].isin(native)], cal_df], ignore_index=True)
        cols = ["modelo", "conjunto", "calendario", "split", "ventana_k", "origen_t0", "h", "tramo",
                "fecha_valida", "y", "yhat", "q10", "q50", "q90"]
        allq = allq[cols]

    with ctx.step(f"score calibration with window-bootstrap 95 % intervals (B = {B})"):
        paneles, control = st.construir_paneles(allq, c.horizonte)
        if not (control["y_identica_entre_modelos"] and control["filas_por_modelo_ok"]):
            raise ValueError(f"inconsistent calibration panels: {control}")
        met = pd.concat([st.probabilisticas_con_ic(paneles[s], tramos, c4) for s in [fit_set] + eval_sets],
                        ignore_index=True)
        met["modelo_nombre"] = met["modelo"].map(display)
        met["tipo"] = np.where(met["modelo"].str.endswith(SUFFIX), "residual-recalibrated", "native quantiles")
        v = met[(met["conjunto"] == fit_set) & met["modelo"].str.endswith(SUFFIX) & met["tramo"].isin(bands)]
        dev = float((v["PICP"] - 0.8).abs().max())
        ctx.check("CAL-T03", "In-sample validation coverage of the recalibrated intervals within 0.05 of 0.80 "
                  "(sanity check of the construction, not evidence of calibration)", dev <= 0.05,
                  f"max |PICP - 0.80| = {dev:.4f}")

    with ctx.step("calibration hierarchy"):
        filas = []
        for (conj, tramo), g in met[met["conjunto"].isin(eval_sets)].groupby(["conjunto", "tramo"], sort=False):
            g = g.assign(desvio_PICP=(g["PICP"] - g["nominal_PICP"]).abs())
            g["rango_QL"] = g["QL_media"].rank(method="min").astype(int)
            g["rango_desvio_PICP"] = g["desvio_PICP"].rank(method="min").astype(int)
            filas.append(g[["conjunto", "tramo", "modelo", "modelo_nombre", "tipo", "rango_QL", "QL_media",
                            "QL_media_IC_inf", "QL_media_IC_sup", "rango_desvio_PICP", "PICP", "PICP_IC_inf",
                            "PICP_IC_sup", "desvio_PICP", "nominal_dentro_IC", "MPIW"]])
        jer = pd.concat(filas, ignore_index=True).sort_values(["conjunto", "tramo", "rango_QL"], kind="stable")
        jt = jer[(jer["conjunto"] == "prueba_corregido")]
        for tramo, g in jt.groupby("tramo", sort=False):
            b = g.iloc[0]
            ctx.result(f"best_quantile_loss_test.{tramo}", b["modelo"], "", f"lowest mean quantile loss, band "
                       f"{tramo}, test 2025 (descriptive)", "steps/12_calibration/jerarquia_calibracion.csv",
                       rq="RQ4", ql=float(b["QL_media"]), picp=float(b["PICP"]))
        gg = jt[jt["tramo"] == "global"].set_index("modelo")
        for m in gg.index:
            ctx.result(f"picp_test_global.{m}", float(gg.loc[m, "PICP"]), "fraction",
                       f"P10-P90 coverage of {display(m)}, test 2025 (nominal 0.80)",
                       "steps/12_calibration/calibracion_metricas.csv", rq="RQ4",
                       ci95=[float(gg.loc[m, "PICP_IC_inf"]), float(gg.loc[m, "PICP_IC_sup"])],
                       nominal_inside_ci=bool(gg.loc[m, "nominal_dentro_IC"]))
        ctx.note("Stage 12 is a NEW analysis (not in the original submission): residual-quantile "
                 "recalibration fitted on 2024 validation windows. Review before citing.")

    with ctx.step("write"):
        ctx.save_table(rq, "cuantiles_residuales_validacion.csv",
                       "Empirical residual quantiles r_q = quantile(y - yhat) per model and band, 2024 validation")
        ctx.save_table(met, "calibracion_metricas.csv",
                       "PICP, MPIW, shares below P10 / above P90, quantile loss, with window-bootstrap 95 % CI")
        ctx.save_table(jer, "jerarquia_calibracion.csv",
                       "Calibration hierarchy: rank by mean quantile loss and by |PICP - 0.80|, per set and band")


if __name__ == "__main__":
    raise SystemExit(run_stage("12_calibration", main, RESULTS_VERSION))

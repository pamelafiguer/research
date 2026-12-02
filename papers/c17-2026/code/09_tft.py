# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 09_tft — Temporal Fusion Transformer with P10/P50/P90 quantiles (RQ3, RQ4).

Why: the TFT is the only model in the study that is trained to be
probabilistic (quantile loss on P10, P50 and P90), so it anchors the
calibration half of RQ4, and its P50 enters the point-accuracy hierarchy of
RQ3. Hyperparameters are those of the manuscript (hidden size 16, 2 heads,
dropout 0.1801, Adam 1.1e-5, at most 15 epochs, batch 64). Because 1.1e-5
allows only ~510 optimiser steps, a declared sensitivity run with lr 1e-3
(TFT_sens_lr) checks that conclusions do not hinge on an under-trained model.
Quantiles are sorted after prediction (rearrangement) and the share of hours
that needed it is reported.

Depends on: 08_lstm (training-only scaler, verified; same training samples).
Writes    : steps/09_tft/
            predicciones_tft.parquet                TFT and TFT_sens_lr: yhat = P50, q10, q50, q90
            metricas_tft.csv                        point metrics by set and band
            metricas_probabilisticas_TFT.csv        PICP, MPIW, tail shares, quantile loss by set and band
            historial_entrenamiento.csv, redes_entrenadas.csv
            tft_pesos_seleccion_variables.csv       mean variable-selection weights (encoder/decoder)
            tft_atencion_por_rezago.csv             mean attention by lag before t0
            outputs/models/networks/<full|smoke>/TFT*/
Checks    : F3-T04 bitwise-deterministic training (CPU) · F3-T09 monotone quantiles after
            rearrangement
Methodology: src/c17_deep_models.py (TFT, perdida_cuantil, interpretabilidad_tft).
"""

from __future__ import annotations

import os

import pandas as pd

import _common as C
import _data as D
import _networks as N
from _stage import run_stage

RESULTS_VERSION = 1


def main(ctx) -> None:
    import torch
    import c17_deep_models as f3

    c, serie, art, man = D.bundle()
    c3 = f3.ConfigF3()
    disp = D.device()
    torch.set_num_threads(os.cpu_count() or 2)
    sha_csv = D.csv_sha256()
    especs = [f3.EspecRed("TFT", "tft", c3.tft_lr, c3.tft_epocas, c3.tft_lote, "principal")]
    if ctx.smoke and C.CONFIG["smoke"].get("skip_tft_sensitivity", True):
        ctx.note("smoke mode: the TFT learning-rate sensitivity run (TFT_sens_lr) is skipped")
    else:
        especs.append(f3.EspecRed("TFT_sens_lr", "tft", c3.tft_lr_sensibilidad, c3.tft_epocas, c3.tft_lote,
                                  "sensibilidad"))

    with ctx.step("scaler (verified against 08_lstm) and tensors"):
        esc = D.load_scaler(serie, art, c)
        orig = f3.origenes_entrenamiento(c, c3)
        ent = f3.construir_datos(serie, orig, art, esc, c, c3)
        v_val, _ = man["validacion_corregido"]
        val = f3.construir_datos(serie, list(v_val["origen_t0"]), art, esc, c, c3)

    with ctx.step("determinism test (CPU, subset)"):
        N.determinism(ctx, especs[:1], ent, val, esc, c, c3, sha_csv, C.OUTPUTS / "tmp" / "09_tft", resume=False)

    with ctx.step("train TFT models (epoch selected on validation 2024)"):
        modelos, hist, recs = {}, [], []
        for esp in especs:
            ep = N.epochs_for(esp, ctx.smoke)
            red, h, meta = f3.entrenar_red(esp, ent, val, esc, c, c3, disp, D.net_cache(esp.nombre, ctx.smoke),
                                           sha_csv, usar_cache=D.use_cache(), epocas=ep)
            modelos[esp.nombre] = f3.ModeloRed(esp.nombre, red, esp.tipo, art, esc, c3, disp)
            hist.append(h.assign(modelo=esp.nombre))
            recs.append(N.train_record(esp, meta, c3, sha_csv, len(ent.y), disp, ep))
            ctx.log.info(f"{esp.nombre}: selected epoch {meta['mejor_epoca']} · origin {meta['origen']}")
            ctx.result(f"selected_epoch.{esp.nombre}", int(meta["mejor_epoca"]), "epoch",
                       f"epoch with the lowest validation loss, {esp.nombre}", "steps/09_tft/redes_entrenadas.csv",
                       max_epochs=int(ep or esp.epocas))
        del ent

    with ctx.step("predict every window (quantiles)"):
        tablas, cruces = [], {}
        for nombre, m in modelos.items():
            t, cr = f3.predecir_ventanas(m, serie, art, c, man)
            tablas.append(t)
            cruces[nombre] = cr
        pred = pd.concat(tablas, ignore_index=True)
        ctx.check("F3-T09", "TFT quantiles monotone after rearrangement (P10 <= P50 <= P90)",
                  bool(((pred["q10"] <= pred["q50"]) & (pred["q50"] <= pred["q90"]))[pred["q10"].notna()].all()),
                  "crossing before rearrangement: " + ", ".join(f"{k} {100 * v:.2f} %" for k, v in cruces.items()))
        met = f3.tabla_metricas(pred, art.escala_mase["m24"], c)
        prob = f3.metricas_probabilisticas(pred, c, c3.cuantiles)
        gm = met[(met["conjunto"] == "prueba_corregido") & (met["tramo"] == "global")].set_index("modelo")
        gp = prob[(prob["conjunto"] == "prueba_corregido") & (prob["tramo"] == "global")].set_index("modelo")
        for nombre in modelos:
            ctx.result(f"mae_test.{nombre}", float(gm.loc[nombre, "MAE"]), "°C",
                       f"global MAE of {nombre} (P50), test 2025 corrected", "steps/09_tft/metricas_tft.csv")
            ctx.result(f"picp_test.{nombre}", float(gp.loc[nombre, "PICP"]), "fraction",
                       f"coverage of the P10-P90 interval of {nombre} (nominal 0.80), test 2025",
                       "steps/09_tft/metricas_probabilisticas_TFT.csv", rq="RQ4")
            ctx.result(f"quantile_crossing.{nombre}", cruces[nombre], "fraction",
                       "share of hours whose raw quantiles crossed before rearrangement",
                       "steps/09_tft/predicciones_tft.parquet")

    with ctx.step("TFT interpretability (variable selection and attention, test windows)"):
        v_te, _ = man["prueba_corregido"]
        vsn, atn = [], []
        for nombre, m in modelos.items():
            pe, pdd, ate = f3.interpretabilidad_tft(m, serie, art, c, v_te)
            vsn.append(pd.concat([pe.assign(modelo=nombre), pdd.assign(modelo=nombre)]))
            atn.append(ate.assign(modelo=nombre))

    with ctx.step("write"):
        ctx.save_table(pred, "predicciones_tft.parquet", "TFT forecasts: yhat = P50, plus q10, q50, q90")
        ctx.save_table(met, "metricas_tft.csv", "TFT point metrics (P50) by set and lead-time band")
        ctx.save_table(prob, "metricas_probabilisticas_TFT.csv",
                       "PICP (nominal 0.80), MPIW, shares below P10 / above P90, quantile loss, by set and band")
        ctx.save_table(pd.concat(hist, ignore_index=True), "historial_entrenamiento.csv",
                       "Training loss, validation loss and validation MAE per epoch")
        ctx.save_table(pd.DataFrame(recs), "redes_entrenadas.csv",
                       "Trained networks: selected epoch, parameters, seconds, device, cache key")
        ctx.save_table(pd.concat(vsn, ignore_index=True), "tft_pesos_seleccion_variables.csv",
                       "Mean variable-selection weights of the TFT encoder and decoder (descriptive)")
        ctx.save_table(pd.concat(atn, ignore_index=True), "tft_atencion_por_rezago.csv",
                       "Mean TFT attention by lag before the origin (descriptive)")


if __name__ == "__main__":
    raise SystemExit(run_stage("09_tft", main, RESULTS_VERSION))

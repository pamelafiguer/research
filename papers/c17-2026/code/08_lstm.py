# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 08_lstm — sequence-to-vector LSTM under the same operational contract (RQ3).

Why: RQ3 compares tree ensembles with recurrent and attention networks. The
LSTM (2 layers x 64 units, dropout 0.20, Adam 5e-4, at most 35 epochs, batch
128; manuscript hyperparameters) reads 360 h of past observations and known
calendar/climatology inputs and emits the 720 hourly anomalies at once. It
uses the same daily 00:00 training origins as the trees and the same causal
context, so any difference with stage 05 comes from the model, not from the
information set. The epoch is selected on the 12 validation windows of 2024
only; 2025 is never seen during training or selection.

This stage also owns the network scaler (means and standard deviations fitted
on 2018-2023), which 09_tft reuses and verifies.

Depends on: 05_trees_benchmark (same training origins; checked).
Writes    : steps/08_lstm/
            predicciones_lstm.parquet       3 sets x 12 windows x 720 h
            metricas_lstm.csv               MAE, RMSE, MBE, MASE by set and band
            escalado_entrenamiento.json     training-only scaler and its hash (verified by 09-11)
            historial_entrenamiento.csv     loss and validation MAE per epoch
            redes_entrenadas.csv            selected epoch, parameters, seconds, cache key
            outputs/models/networks/<full|smoke>/LSTM/  model (reused by 10_leakage_audit_models)
Checks    : F3-T01 scaler invariant to corrupting 2024-2025 · F3-T02 decoder only sees
            calendar, climatology and lead time · F3-T03 causal training samples, same
            origins as the trees · F3-T04 bitwise-deterministic training (CPU) ·
            F3-T05 resuming after an interruption reproduces uninterrupted training
Methodology: src/c17_deep_models.py.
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
    import dataclasses
    import torch
    import c17_deep_models as f3

    c, serie, art, man = D.bundle()
    c3 = f3.ConfigF3()
    disp = D.device()
    torch.set_num_threads(os.cpu_count() or 2)
    sha_csv = D.csv_sha256()
    ctx.log.info(f"torch {torch.__version__} · device {disp} · threads {torch.get_num_threads()}")
    esp = f3.EspecRed("LSTM", "lstm", c3.lstm_lr, c3.lstm_epocas, c3.lstm_lote, "principal")

    with ctx.step("training-only scaler and tensors"):
        esc, ent, val = N.scaler_and_samples(ctx, c, serie, art, man, c3)

    with ctx.step("determinism and resume tests (CPU, subset)"):
        N.determinism(ctx, [esp], ent, val, esc, c, c3, sha_csv, C.OUTPUTS / "tmp" / "08_lstm", resume=True)

    with ctx.step("train LSTM (epoch selected on validation 2024)"):
        ep = N.epochs_for(esp, ctx.smoke)
        red, hist, meta = f3.entrenar_red(esp, ent, val, esc, c, c3, disp, D.net_cache(esp.nombre, ctx.smoke),
                                          sha_csv, usar_cache=D.use_cache(), epocas=ep)
        rec = N.train_record(esp, meta, c3, sha_csv, len(ent.y), disp, ep)
        modelo = f3.ModeloRed(esp.nombre, red, esp.tipo, art, esc, c3, disp)
        ctx.log.info(f"LSTM: selected epoch {meta['mejor_epoca']} · origin {meta['origen']}")
        ctx.result("selected_epoch", int(meta["mejor_epoca"]), "epoch", "epoch with the lowest validation loss",
                   "steps/08_lstm/redes_entrenadas.csv", max_epochs=int(ep or esp.epocas))
        del ent

    with ctx.step("predict every window"):
        pred, _ = f3.predecir_ventanas(modelo, serie, art, c, man)
        met = f3.tabla_metricas(pred, art.escala_mase["m24"], c)
        g = met[(met["conjunto"] == "prueba_corregido") & (met["tramo"] == "global")].iloc[0]
        ctx.result("mae_test.LSTM", float(g["MAE"]), "°C", "global MAE of the LSTM, test 2025 corrected",
                   "steps/08_lstm/metricas_lstm.csv")

    with ctx.step("write"):
        ctx.save_table(pred, "predicciones_lstm.parquet", "LSTM forecasts (point; quantile columns empty)")
        ctx.save_table(met, "metricas_lstm.csv", "LSTM metrics by set and lead-time band")
        ctx.save_json({"escalas": dataclasses.asdict(esc), "sha256": esc.sha(), "enc": list(f3.ENC_VARS),
                       "dec": list(f3.DEC_VARS)}, "escalado_entrenamiento.json",
                      "Training-only network scaler (means, standard deviations) and its hash")
        ctx.save_table(hist.assign(modelo=esp.nombre), "historial_entrenamiento.csv",
                       "Training loss, validation loss and validation MAE per epoch")
        ctx.save_table(pd.DataFrame([rec]), "redes_entrenadas.csv",
                       "Trained network: selected epoch, parameters, seconds, device, cache key")


if __name__ == "__main__":
    raise SystemExit(run_stage("08_lstm", main, RESULTS_VERSION))

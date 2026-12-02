# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Helpers shared by the network stages (08_lstm, 09_tft): scaler checks, tensors, determinism tests.

The numerics are those of src/c17_deep_models.py; this module only arranges them
so each network stage runs the checks that concern it.
"""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd

import _common as C
import _data as D


def epochs_for(esp, smoke: bool):
    return min(esp.epocas, int(C.CONFIG["smoke"]["max_epochs"])) if smoke else None


def train_record(esp, meta: dict, c3, sha_csv: str, n_ent: int, disp, epocas) -> dict:
    import c17_deep_models as f3
    ep = epocas or esp.epocas
    return {"modelo": esp.nombre, "rol": esp.rol, **meta,
            "clave_cache": f3.clave_red(esp, c3, sha_csv, n_ent, disp) + f"_e{ep}"}


def scaler_and_samples(ctx, c, serie, art, man, c3):
    """Shared by 08 and 09: scaler checks (F3-T01/T02) and training/validation tensors (F3-T03)."""
    import c17_deep_models as f3
    import c17_integrity as f1
    esc = f3.ajustar_escalas(serie, art, c)
    crudo = D.load_raw()
    rng = np.random.default_rng(c.semilla)
    corte = pd.Timestamp(c.fin_entrenamiento) + pd.Timedelta(hours=1)
    s_ref, _ = f1.preparar_serie(crudo, c)
    ref = f3.ajustar_escalas(s_ref, art, c).sha()
    oks = []
    for tipo in ("aleatorio_plausible", "nulos"):
        s2, _ = f1.preparar_serie(f1.corromper_crudo(crudo, corte, tipo, art, c, rng), c)
        oks.append(f3.ajustar_escalas(s2, art, c).sha() == ref)
    ctx.check("F3-T01", "Scaler fitted on training only (hash invariant when 2024-2025 are corrupted)",
              all(oks), f"sha {esc.sha()[:16]}…")
    ctx.check("F3-T02", "Decoder sees only calendar, climatology and lead time; no observed variable",
              set(f3.DEC_VARS) <= f3.DEC_PERMITIDAS and not (set(f3.DEC_VARS) & set(f3.ENC_OBS + f3.ENC_MASK)),
              f"decoder = {list(f3.DEC_VARS)}")
    orig = f3.origenes_entrenamiento(c, c3)
    ent = f3.construir_datos(serie, orig, art, esc, c, c3)
    v_val, _ = man["validacion_corregido"]
    val = f3.construir_datos(serie, list(v_val["origen_t0"]), art, esc, c, c3)
    ok = (orig[-1] + pd.Timedelta(hours=c.horizonte - 1) <= pd.Timestamp(c.fin_entrenamiento)) \
        and bool((orig.hour == c3.hora_origen).all())
    detalle = f"{len(orig)} origins {orig[0].date()} → {orig[-1].date()} · {int((~np.isnan(ent.y)).sum())} targets"
    r2 = C.read_json(C.STEPS / "05_trees_benchmark" / "resumen_matriz_entrenamiento.json")
    if int(r2["paso_origen_h"]) == c3.paso_origen_h:
        ok &= (r2["n_origenes"] == len(orig) and pd.Timestamp(r2["primer_origen"]) == orig[0]
               and pd.Timestamp(r2["ultimo_origen"]) == orig[-1])
        detalle += " · same origins as the trees"
    else:
        ok &= pd.Timestamp(r2["primer_origen"]) == orig[0]
        detalle += f" · trees use one origin every {r2['paso_origen_h']} h in this mode (first origin compared)"
    ctx.check("F3-T03", "Training samples: targets <= end of training, origins at 00:00", ok, detalle)
    ctx.log.info(f"enc {ent.enc.shape} · dec {ent.dec.shape} · {(ent.enc.nbytes + ent.dec.nbytes) / 2**20:.0f} MB")
    return esc, ent, val


def determinism(ctx, esps, ent, val, esc, c, c3, sha_csv, tmp, resume: bool) -> None:
    """F3-T04 (and F3-T05 when resume): seconds-long CPU tests on a small subset."""
    import dataclasses
    import torch
    import c17_deep_models as f3
    n = c3.n_muestras_test_det
    sub = f3.Datos(ent.enc[:n], ent.dec[:n], ent.est[:n], ent.y[:n], ent.origenes[:n])
    vsub = f3.Datos(val.enc[:2], val.dec[:2], val.est[:2], val.y[:2], val.origenes[:2])
    cpu = torch.device("cpu")
    shutil.rmtree(tmp, ignore_errors=True)
    ok = True
    for e in esps:
        ed = dataclasses.replace(e, lote=16)
        pesos = []
        for r in range(2):
            red, _, _ = f3.entrenar_red(ed, sub, vsub, esc, c, c3, cpu, tmp / f"det_{e.nombre}_{r}", sha_csv,
                                        usar_cache=False, epocas=1, verbose=False)
            pesos.append(torch.cat([p.detach().flatten() for p in red.state_dict().values()]))
        ok &= bool(torch.equal(pesos[0], pesos[1]))
    ctx.check("F3-T04", f"Two trainings with seed 42 give bitwise-identical weights "
              f"({', '.join(e.nombre for e in esps)}, CPU)", ok)
    if resume:
        el = dataclasses.replace(esps[0], lote=16)
        a, _, _ = f3.entrenar_red(el, sub, vsub, esc, c, c3, cpu, tmp / "rea_a", sha_csv, usar_cache=False,
                                  epocas=2, verbose=False)
        f3.entrenar_red(el, sub, vsub, esc, c, c3, cpu, tmp / "rea_b", sha_csv, usar_cache=True, epocas=2,
                        verbose=False, detener_tras=1)
        b, _, _ = f3.entrenar_red(el, sub, vsub, esc, c, c3, cpu, tmp / "rea_b", sha_csv, usar_cache=True,
                                  epocas=2, verbose=False)
        wa = torch.cat([p.flatten() for p in a.state_dict().values()])
        wb = torch.cat([p.flatten() for p in b.state_dict().values()])
        ctx.check("F3-T05", "Resuming after an interruption reproduces uninterrupted training (identical weights)",
                  bool(torch.equal(wa, wb)))
    shutil.rmtree(tmp, ignore_errors=True)

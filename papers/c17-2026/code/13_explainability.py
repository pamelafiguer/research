# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 13_explainability — what drives each forecast, by input and by time lag (RQ6, RQ1, RQ2).

Why: a skill score says how good a model is, not why. This stage attributes
every forecast of the 12 test windows of 2025 (8,640 forecast hours per model)
to its inputs with SHAP values (Lundberg & Lee, 2017): each value is the
contribution, in °C of temperature anomaly, of one input to the gap between
that forecast and the model's average forecast.

  Tree models (LightGBM, XGBoost, CatBoost, Random Forest)
    exact TreeSHAP (Lundberg et al., 2020) through the `shap` package. Additivity
    is checked: base value + sum of SHAP values = model output, row by row.
  Networks (LSTM, TFT median)
    expected gradients (Erion et al., 2021), the SHAP estimator implemented by
    shap.GradientExplainer, written here directly on the PyTorch model so it
    works for the three inputs (encoder history, decoder calendar, static) and
    on GPU. The explained output is the MEAN forecast anomaly (°C) over each
    lead-time band (e.g. the average of hours 337-720), not each of the 720
    hourly values: the attributions say what moves a band's average forecast,
    not why one particular hour was forecast at a given temperature. The
    baseline is a sample of training-period origins (2018-2023), so no
    2024-2025 information enters it. Expected gradients are a Monte-Carlo
    estimate: the stage repeats them with another draw of baselines and twice
    the samples and reports how much the group shares move (XAI-T05).

Inputs are aggregated into the physical groups of the paper (temperature
history, humidity, pressure, wind, T_dep, rainfall, calendar, climatology,
lead time, missing-data mask) and, for history inputs, by time lag before the
origin, which shows how far back each model looks.

SHAP describes the fitted models; it is not a causal statement about the
atmosphere, and the ablation of stage 06/15 remains the test of whether an
input improves accuracy.

Depends on: 05_trees_benchmark, 08_lstm, 09_tft (models loaded from outputs/models/, never retrained).
Writes    : steps/13_explainability/
            shap_importancia_arboles.csv    mean |SHAP| per model, feature and band
            shap_grupos_arboles.csv         mean |sum of SHAP in group| and share, per model, group and band
            shap_rezagos_arboles.csv        same, by look-back of the history features
            shap_valores_LightGBM.parquet   per-row SHAP of the top features of the main LightGBM (+ values)
            atribucion_redes_variables.csv  networks: mean |attribution| per input variable and band
            atribucion_redes_grupos.csv     networks: by physical group and band, with share
            atribucion_redes_rezagos.csv    networks: by lag 1..360 h before the origin and band
            completitud_redes.csv           expected-gradient completeness check per window and band
            atribucion_redes_estabilidad.csv  second attribution run (other baselines, 2x samples) vs the first
Checks    : XAI-T01 TreeSHAP additivity · XAI-T02 explained rows are 2025 test hours only ·
            XAI-T03 expected-gradient completeness · XAI-T04 baseline from training origins only ·
            XAI-T05 stability of the network attributions
Methodology: shap (TreeExplainer); src/c17_boosted_trees.py and src/c17_deep_models.py for inputs.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

import _common as C
import _data as D
from _progress import prog
from _stage import run_stage

RESULTS_VERSION = 1

TREE_GROUP = {"TT": "Temperature history", "HR": "Humidity", "PP": "Pressure", "u": "Wind", "v": "Wind",
              "Tdep": "T_dep", "RR": "Rainfall", "falta": "Rainfall", "h": "Lead time", "hora": "Calendar",
              "mes": "Calendar", "doy_sin": "Calendar", "doy_cos": "Calendar", "hora_sin": "Calendar",
              "hora_cos": "Calendar", "clim_TT": "Climatology"}
NET_GROUP = {"TT_anom": "Temperature history", "HR": "Humidity", "PP": "Pressure", "u": "Wind", "v": "Wind",
             "Tdep": "T_dep", "RR_log1p": "Rainfall", "falta_RR": "Rainfall",
             "falta_registro": "Missing-data mask", "hora_sin": "Calendar", "hora_cos": "Calendar",
             "doy_sin": "Calendar", "doy_cos": "Calendar", "clim_TT": "Climatology", "h_rel": "Lead time",
             "est_doy_sin": "Calendar", "est_doy_cos": "Calendar"}
LAG_BUCKETS = [(1, "1 h"), (24, "2-24 h"), (72, "25-72 h"), (168, "73-168 h"), (360, "169-360 h")]


def opts(smoke: bool) -> dict:
    o = dict(C.CONFIG["explainability"])
    if smoke:
        o.update(o.get("smoke") or {})
    return o


def bands(c) -> list:
    return [("global", 1, c.horizonte)] + [(f"{a:03d}-{b:03d}", a, b) for a, b in c.tramos_horizonte]


def lag_bucket(col: str) -> str:
    """Look-back covered by a tree feature: the furthest hour before t0 it reads."""
    if "perfil_ult" in col:
        return "2-24 h"
    if "perfil_med7" in col:
        return "73-168 h"
    m = re.search(r"(lag|med|sum|frac|rango)(\d+)$", col)
    if not m:
        return "known future (no look-back)"
    n = int(m.group(2))
    for lim, lab in LAG_BUCKETS:
        if n <= lim:
            return lab
    return "169-360 h"


def bucket_of_lag(lag: int) -> str:
    for lim, lab in LAG_BUCKETS:
        if lag <= lim:
            return lab
    return "169-360 h"


# --------------------------------------------------------------------------- trees

def test_matrix(serie, art, c, c2, man, cols, explain_set):
    import c17_boosted_trees as f2
    import c17_integrity as f1
    vent, _ = man[explain_set]
    Xs, meta = [], []
    for k, t0 in zip(vent["ventana_k"], vent["origen_t0"]):
        ctx = f1.construir_contexto(serie, pd.Timestamp(t0), c, art)
        Xs.append(f2.construir_caracteristicas(ctx, art, c2, cols))
        meta.append(pd.DataFrame({"ventana_k": int(k), "origen_t0": pd.Timestamp(t0), "h": np.arange(1, c.horizonte + 1),
                                  "fecha_valida": ctx.fechas_validas}))
    return np.vstack(Xs), pd.concat(meta, ignore_index=True)


def stratified_rows(meta, c, n_per_band: int, rng) -> tuple:
    """Same number of rows from every lead-time band, plus weights that restore each band's true share
    of forecast hours in the 'global' row (TreeSHAP on deep Random Forest trees costs ~0.15 s per row)."""
    h = meta["h"].to_numpy()
    idx, w = [], []
    for _, a, b in bands(c)[1:]:
        pool = np.flatnonzero((h >= a) & (h <= b))
        k = min(n_per_band, len(pool))
        idx.append(rng.choice(pool, k, replace=False))
        w.append(np.full(k, len(pool) / k))
    order = np.argsort(np.concatenate(idx))
    return np.concatenate(idx)[order], np.concatenate(w)[order]


def tree_tables(model_id, sv, X, cols, meta, c, dicc, weights=None):
    var = dicc.set_index("columna")["variable"]
    wts = np.ones(len(sv)) if weights is None else np.asarray(weights, dtype=float)
    avg = lambda v, m: np.average(v, axis=0, weights=wts[m])   # noqa: E731
    grp = np.array([TREE_GROUP.get(var.get(col, col), "Other") for col in cols])
    lag = np.array([lag_bucket(col) for col in cols])
    imp, gr, lg = [], [], []
    for name, a, b in bands(c):
        m = (meta["h"].to_numpy() >= a) & (meta["h"].to_numpy() <= b)
        s = sv[m]
        mabs, msig = avg(np.abs(s), m), avg(s, m)
        for j, col in enumerate(cols):
            imp.append({"modelo": model_id, "tramo": name, "columna": col, "variable": var.get(col, col),
                        "grupo": grp[j], "rezago": lag[j], "media_abs_shap": float(mabs[j]),
                        "media_shap": float(msig[j]), "n_filas": int(m.sum())})
        tot = 0.0
        tmp = []
        for g in dict.fromkeys(grp):
            v = float(avg(np.abs(s[:, grp == g].sum(1)), m))
            tmp.append({"modelo": model_id, "tramo": name, "grupo": g, "media_abs_shap": v, "n_filas": int(m.sum())})
            tot += v
        for r in tmp:
            r["proporcion"] = r["media_abs_shap"] / tot if tot > 0 else np.nan
        gr += tmp
        tot, tmp = 0.0, []
        for L in dict.fromkeys(lag):
            v = float(avg(np.abs(s[:, lag == L].sum(1)), m))
            tmp.append({"modelo": model_id, "tramo": name, "rezago": L, "media_abs_shap": v})
            tot += v
        for r in tmp:
            r["proporcion"] = r["media_abs_shap"] / tot if tot > 0 else np.nan
        lg += tmp
    return pd.DataFrame(imp), pd.DataFrame(gr), pd.DataFrame(lg)


def explain_trees(ctx, serie, art, c, man, o):
    import shap
    import c17_boosted_trees as f2
    c2 = f2.ConfigF2()
    specs = D.tree_specs(c2)["familias"]
    sha_csv = D.csv_sha256()
    resumen = C.read_json(C.STEPS / "05_trees_benchmark" / "resumen_matriz_entrenamiento.json")
    dicc = f2.diccionario_variables(c2)
    cols = f2.columnas_modelo(specs[0], c2)
    X, meta = test_matrix(serie, art, c, c2, man, cols, o["explain_set"])
    ctx.check("XAI-T02", "Explained rows are forecast hours of the 2025 test windows only",
              bool((pd.to_datetime(meta["fecha_valida"]) >= pd.Timestamp(c.inicio_prueba)).all()),
              f"{len(meta)} rows, {meta['ventana_k'].nunique()} windows")
    rng = np.random.default_rng(c.semilla)
    imps, grs, lgs, add, base = [], [], [], [], []
    top_rows = None
    for i, e in enumerate(specs, 1):
        prog("model", i, len(specs), "TreeSHAP")
        assert f2.columnas_modelo(e, c2) == cols
        m = D.load_tree(e, serie, art, c, c2, man, sha_csv, resumen)
        wts = None
        if e.familia == "RandomForest" or ctx.smoke:
            n_band = int(o["rf_max_rows"]) // (len(bands(c)) - 1) * (1 if e.familia == "RandomForest" else 4)
            idx, wts = stratified_rows(meta, c, n_band, rng)
        else:
            idx = np.arange(len(X))
        Xi, mi = X[idx], meta.iloc[idx].reset_index(drop=True)
        expl = shap.TreeExplainer(m.estimador)
        sv = np.asarray(expl.shap_values(Xi, check_additivity=False), dtype="float64")
        ev = float(np.ravel(expl.expected_value)[0])
        raw = np.asarray(m.estimador.predict(Xi), dtype="float64").reshape(-1)
        err = float(np.max(np.abs(ev + sv.sum(1) - raw)))
        add.append({"modelo": e.id, "max_abs_error_aditividad": err, "filas": int(len(Xi)),
                    "escala_salida_sd": float(np.std(raw))})
        base.append({"modelo": e.id, "valor_base_anomalia": ev, "filas_explicadas": int(len(Xi))})
        a, g, l = tree_tables(e.id, sv, Xi, cols, mi, c, dicc, wts)
        imps.append(a), grs.append(g), lgs.append(l)
        ctx.log.info(f"{e.familia}: {len(Xi)} rows · base {ev:+.3f} °C · additivity max |error| {err:.2e}")
        if e.id == D.PRINCIPAL:
            order = np.argsort(-np.abs(sv).mean(0))[: int(o["top_features"])]
            top_rows = pd.concat([mi[["ventana_k", "origen_t0", "h"]]] +
                                 [pd.DataFrame({f"shap|{cols[j]}": sv[:, j], f"valor|{cols[j]}": Xi[:, j]})
                                  for j in order], axis=1)
    add = pd.DataFrame(add)
    tol = add["max_abs_error_aditividad"] <= 1e-4 * np.maximum(1.0, add["escala_salida_sd"])
    ctx.check("XAI-T01", "TreeSHAP additivity: base value + sum of SHAP values = model output for every row",
              bool(tol.all()), "; ".join(f"{r.modelo.split('|')[0]} {r.max_abs_error_aditividad:.1e}"
                                         for r in add.itertuples()))
    return (pd.concat(imps, ignore_index=True), pd.concat(grs, ignore_index=True), pd.concat(lgs, ignore_index=True),
            add.merge(pd.DataFrame(base), on="modelo"), top_rows)


# ------------------------------------------------------------------------ networks

class BandMean:
    """Network output reduced to the mean forecast anomaly (°C) over each lead-time band."""

    def __init__(self, modelo, c):
        import torch
        self.m = modelo
        H = c.horizonte
        W = np.zeros((H, len(bands(c))), dtype="float32")
        for j, (_, a, b) in enumerate(bands(c)):
            W[a - 1:b, j] = 1.0 / (b - a + 1)
        self.W = torch.from_numpy(W).to(modelo.disp)
        self.scale = float(modelo.esc.desv_y)

    def __call__(self, enc, dec, est):
        out = self.m.red(enc, dec, est)                       # (B, H, n_q), standardised anomaly
        q = out[..., out.shape[-1] // 2]                      # P50 for the TFT, the point output for the LSTM
        return self.scale * (q @ self.W)                      # (B, n_bands) °C (the mean shift cancels in SHAP)


def expected_gradients(f, x, bg, n, gen, disp, chunk: int = 64):
    """Expected-gradient attributions of the outputs of f at x (one sample) against background bg.

    phi_i = E_{x'~bg, a~U(0,1)} [ (x_i - x'_i) * d f(x' + a (x - x')) / d x_i ], per output.
    The n Monte-Carlo samples are processed in chunks of `chunk` so memory does not grow with n
    (a 256-sample TFT batch over 1,080 time steps does not fit in 8 GB of RAM).
    Returns a list (enc, dec, est) of arrays (n_out, *input_shape) and E[f(x')] over the drawn baselines.
    """
    import torch
    idx_all = torch.randint(0, bg[0].shape[0], (n,), generator=gen)
    alpha_all = torch.rand(n, generator=gen)
    sums, fsum = None, None
    for start in range(0, n, chunk):
        idx, alpha = idx_all[start:start + chunk], alpha_all[start:start + chunk]
        base = [b[idx].to(disp) for b in bg]
        xs = [xi.to(disp).unsqueeze(0).expand_as(b) for xi, b in zip(x, base)]
        al = [alpha.to(disp).view(-1, *([1] * (b.dim() - 1))) for b in base]
        inter = [(b + a * (xx - b)).detach().requires_grad_(True) for b, a, xx in zip(base, al, xs)]
        out = f(*inter)                                        # (m, n_out)
        part = [[] for _ in inter]
        for k in range(out.shape[1]):
            # allow_unused: the LSTM never reads the decoder input, so its gradient (and attribution) is zero.
            g = torch.autograd.grad(out[:, k].sum(), inter, retain_graph=k < out.shape[1] - 1, allow_unused=True)
            for i, (gi, xx, b) in enumerate(zip(g, xs, base)):
                gi = torch.zeros_like(xx) if gi is None else gi
                part[i].append(((xx - b) * gi).sum(0).detach().cpu().numpy())
        part = [np.stack(p_) for p_ in part]
        with torch.no_grad():
            fb = f(*base).sum(0).cpu().numpy()
        sums = part if sums is None else [a + b for a, b in zip(sums, part)]
        fsum = fb if fsum is None else fsum + fb
        del out, inter, base, xs
    return [s_ / n for s_ in sums], fsum / n


def explain_networks(ctx, serie, art, c, man, o, seed_offset: int = 0, n_samples: int | None = None,
                     checks: bool = True):
    import torch
    import c17_deep_models as f3
    redes = D.load_networks(serie, art, c, ctx.smoke)
    c3 = f3.ConfigF3()
    esc = D.load_scaler(serie, art, c)
    vent, _ = man[o["explain_set"]]
    test = f3.construir_datos(serie, list(vent["origen_t0"]), art, esc, c, c3)
    orig = f3.origenes_entrenamiento(c, c3)
    rng = np.random.default_rng(c.semilla + seed_offset)
    pick = sorted(rng.choice(len(orig), int(o["background_origins"]), replace=False))
    bg_orig = [orig[i] for i in pick]
    n_eg = int(n_samples or o["eg_samples"])
    if checks:
        ctx.check("XAI-T04", "Expected-gradient baseline drawn from training origins only (targets <= end of 2023)",
                  max(bg_orig) + pd.Timedelta(hours=c.horizonte - 1) <= pd.Timestamp(c.fin_entrenamiento),
                  f"{len(bg_orig)} origins {min(bg_orig).date()} → {max(bg_orig).date()}")
    bgd = f3.construir_datos(serie, bg_orig, art, esc, c, c3)
    bg = [torch.from_numpy(bgd.enc), torch.from_numpy(bgd.dec), torch.from_numpy(bgd.est)]
    names = [list(f3.ENC_VARS), list(f3.DEC_VARS), ["est_doy_sin", "est_doy_cos"]]
    kinds = ["encoder (history)", "decoder (known future)", "static"]
    bnames = [b[0] for b in bands(c)]
    var_rows, lag_rows, comp = [], [], []
    disp = D.device()
    jobs = [n for n in ("LSTM", "TFT", "TFT_sens_lr") if n in redes]
    step = 0
    for name in jobs:
        m = redes[name]
        f = BandMean(m, c)
        gen = torch.Generator().manual_seed(c.semilla + seed_offset)
        enc_attr = []
        with torch.backends.cudnn.flags(enabled=False):       # cuDNN RNNs cannot backprop in eval mode
            for i in range(len(test.y)):
                step += 1
                prog("window", step, len(jobs) * len(test.y), "expected gradients")
                x = [torch.from_numpy(test.enc[i]), torch.from_numpy(test.dec[i]), torch.from_numpy(test.est[i])]
                (pe, pd_, ps), fb = expected_gradients(f, x, bg, n_eg, gen, disp)
                with torch.no_grad():
                    fx = f(*[xi.unsqueeze(0).to(disp) for xi in x])[0].cpu().numpy()
                tot = pe.sum((1, 2)) + pd_.sum((1, 2)) + ps.sum(1)
                for j, bn in enumerate(bnames):
                    comp.append({"modelo": name, "ventana_k": int(vent["ventana_k"].iloc[i]), "tramo": bn,
                                 "suma_atribuciones": float(tot[j]), "f_x_menos_E_f_base": float(fx[j] - fb[j])})
                enc_attr.append(pe)
                for kind, arr, vn in zip(kinds, (pe, pd_, ps[:, None, :]), names):
                    s = arr.sum(1)                                     # (n_out, n_vars): summed over time
                    for j, bn in enumerate(bnames):
                        for v, val in zip(vn, s[j]):
                            var_rows.append({"modelo": name, "ventana_k": int(vent["ventana_k"].iloc[i]),
                                             "tramo": bn, "entrada": kind, "variable": v,
                                             "grupo": NET_GROUP.get(v, "Other"), "atribucion": float(val)})
        E = np.stack(enc_attr)                                         # (W, n_out, L, n_enc)
        L = E.shape[2]
        per_lag = np.abs(E.sum(3)).mean(0)                             # (n_out, L): |sum over variables|
        for j, bn in enumerate(bnames):
            tot = per_lag[j].sum()
            for t in range(L):
                lag = L - t                                            # position L-1 is t0 - 1 h
                lag_rows.append({"modelo": name, "tramo": bn, "rezago_h": int(lag), "media_abs_atribucion": float(per_lag[j, t]),
                                 "proporcion": float(per_lag[j, t] / tot) if tot > 0 else np.nan,
                                 "bloque_rezago": bucket_of_lag(lag)})
        ctx.log.info(f"{name}: {len(test.y)} windows explained against {len(bg_orig)} training baselines")
    vr = pd.DataFrame(var_rows)
    variables = (vr.assign(abs_attr=vr["atribucion"].abs())
                 .groupby(["modelo", "tramo", "entrada", "variable", "grupo"], sort=False)
                 .agg(media_abs_atribucion=("abs_attr", "mean"), media_atribucion=("atribucion", "mean"))
                 .reset_index())
    g = (vr.groupby(["modelo", "tramo", "ventana_k", "grupo"], sort=False)["atribucion"].sum().abs()
         .groupby(["modelo", "tramo", "grupo"], sort=False).mean().rename("media_abs_atribucion").reset_index())
    g["proporcion"] = g["media_abs_atribucion"] / g.groupby(["modelo", "tramo"])["media_abs_atribucion"].transform("sum")
    comp = pd.DataFrame(comp)
    r = np.corrcoef(comp["suma_atribuciones"], comp["f_x_menos_E_f_base"])[0, 1]
    med = float(np.median(np.abs(comp["suma_atribuciones"] - comp["f_x_menos_E_f_base"])))
    spread = float(np.median(np.abs(comp["f_x_menos_E_f_base"])))
    if not checks:
        return variables, g, pd.DataFrame(lag_rows), comp
    name = ("Expected-gradient completeness: sum of attributions tracks f(x) - E[f(baseline)] "
            "(correlation >= 0.9 over windows x bands x models)")
    detail = f"r = {r:.3f}; median |gap| {med:.3f} °C vs median |f(x) - E f| {spread:.3f} °C"
    if ctx.smoke:
        # Completeness holds in expectation; with the smoke budget (16 samples, 8 baselines, 2-epoch networks
        # whose outputs barely vary) the Monte-Carlo noise dominates, so the test has no power here. The exact
        # property is unit-tested on a linear model (tests/test_explain_robust.py).
        ctx.skip("XAI-T03", name, "smoke budget: " + detail)
    else:
        ctx.check("XAI-T03", name, bool(r >= 0.9), detail)
    return variables, g, pd.DataFrame(lag_rows), comp


def stability_table(g1, g2, l1, l2) -> pd.DataFrame:
    from scipy.stats import spearmanr
    rows = []
    for (m, tr), a in g1.groupby(["modelo", "tramo"], sort=False):
        b = g2[(g2["modelo"] == m) & (g2["tramo"] == tr)].set_index("grupo")["proporcion"]
        a = a.set_index("grupo")["proporcion"]
        b = b.reindex(a.index)
        la = l1[(l1["modelo"] == m) & (l1["tramo"] == tr) & (l1["rezago_h"] <= 24)]["proporcion"].sum()
        lb = l2[(l2["modelo"] == m) & (l2["tramo"] == tr) & (l2["rezago_h"] <= 24)]["proporcion"].sum()
        rows.append({"modelo": m, "tramo": tr, "max_abs_dif_proporcion": float((a - b).abs().max()),
                     "spearman": float(spearmanr(a, b).statistic), "mismo_grupo_principal": a.idxmax() == b.idxmax(),
                     "grupo_principal": a.idxmax(), "proporcion_ult24h_run1": float(la),
                     "proporcion_ult24h_run2": float(lb)})
    return pd.DataFrame(rows)


def main(ctx) -> None:
    c, serie, art, man = D.bundle()
    o = opts(ctx.smoke)

    with ctx.step("TreeSHAP for the four tree families (test windows 2025)"):
        imp, grp, lag, add, top = explain_trees(ctx, serie, art, c, man, o)
        g = grp[(grp["modelo"] == D.PRINCIPAL)]
        for tramo, s in g.groupby("tramo", sort=False):
            b = s.sort_values("media_abs_shap", ascending=False).iloc[0]
            ctx.result(f"lightgbm_top_group.{tramo}", b["grupo"], "", f"input group with the largest mean |SHAP| "
                       f"in LightGBM, band {tramo}", "steps/13_explainability/shap_grupos_arboles.csv", rq="RQ6",
                       share=float(b["proporcion"]), mean_abs_shap_C=float(b["media_abs_shap"]))
        gg = g[g["tramo"] == "global"].set_index("grupo")
        for grupo, rq in (("T_dep", "RQ2"), ("Wind", "RQ2"), ("Temperature history", "RQ1"), ("Lead time", "RQ6")):
            if grupo in gg.index:
                ctx.result(f"lightgbm_share_global.{grupo}", float(gg.loc[grupo, "proporcion"]), "fraction",
                           f"share of LightGBM's mean |SHAP| carried by {grupo} (all lead times)",
                           "steps/13_explainability/shap_grupos_arboles.csv", rq=rq)

    with ctx.step("expected-gradient SHAP for the networks"):
        var, ngrp, nlag, comp = explain_networks(ctx, serie, art, c, man, o)
        for name, s in nlag[nlag["tramo"] == "global"].groupby("modelo", sort=False):
            ctx.result(f"{name}.attribution_share_last_24h", float(s[s["rezago_h"] <= 24]["proporcion"].sum()),
                       "fraction", f"share of {name}'s history attribution in the last 24 h before the origin",
                       "steps/13_explainability/atribucion_redes_rezagos.csv", rq="RQ6")
        for (name, tramo), s in ngrp.groupby(["modelo", "tramo"], sort=False):
            if tramo != "global":
                continue
            b = s.sort_values("media_abs_atribucion", ascending=False).iloc[0]
            ctx.result(f"{name}.top_group.global", b["grupo"], "", f"input group with the largest attribution in "
                       f"{name} (all lead times)", "steps/13_explainability/atribucion_redes_grupos.csv", rq="RQ6",
                       share=float(b["proporcion"]))

    with ctx.step("stability of the network attributions (other baselines, more samples)"):
        k = int(o.get("stability_samples_factor", 2))
        name = (f"Network attributions stable: with another draw of training baselines and {k}x the samples, no "
                "input group's share moves by more than 0.10 (all lead times, every network)")
        if ctx.smoke:
            ctx.skip("XAI-T05", name, "smoke budget: the stability run is skipped")
            stab = pd.DataFrame()
        else:
            _, ngrp2, nlag2, _ = explain_networks(ctx, serie, art, c, man, o, seed_offset=1,
                                                  n_samples=k * int(o["eg_samples"]), checks=False)
            stab = stability_table(ngrp, ngrp2, nlag, nlag2)
            gl = stab[stab["tramo"] == "global"]
            ctx.check("XAI-T05", name, bool((gl["max_abs_dif_proporcion"] <= 0.10).all()),
                      "; ".join(f"{r.modelo}: max Δ {r.max_abs_dif_proporcion:.3f}, Spearman {r.spearman:.2f}, "
                                f"same top group {r.mismo_grupo_principal}" for r in gl.itertuples()))
            for r in gl.itertuples():
                ctx.result(f"{r.modelo}.attribution_stability", float(r.max_abs_dif_proporcion), "share",
                           f"largest change of an input-group share of {r.modelo} between two attribution runs",
                           "steps/13_explainability/atribucion_redes_estabilidad.csv", rq="RQ6",
                           spearman=float(r.spearman), same_top_group=bool(r.mismo_grupo_principal))

    with ctx.step("write"):
        if len(stab):
            ctx.save_table(stab, "atribucion_redes_estabilidad.csv",
                           "Network attributions recomputed with other training baselines and more samples: change of "
                           "each group's share, Spearman correlation of the shares, same top group, share of the last 24 h")
        ctx.save_table(imp, "shap_importancia_arboles.csv",
                       "Mean |SHAP| and mean SHAP (°C of anomaly) per tree model, feature and lead-time band")
        ctx.save_table(grp, "shap_grupos_arboles.csv",
                       "Mean |sum of SHAP within an input group| and its share, per tree model and band")
        ctx.save_table(lag, "shap_rezagos_arboles.csv",
                       "Same by look-back of the history features (1 h ... 169-360 h; known future)")
        ctx.save_table(add, "shap_aditividad_arboles.csv", "TreeSHAP base value and additivity error per model")
        ctx.save_table(top, "shap_valores_LightGBM.parquet",
                       "Per-row SHAP values and feature values of the top features of the main LightGBM (test 2025)")
        ctx.save_table(var, "atribucion_redes_variables.csv",
                       "Networks: mean |attribution| (°C) per input variable (summed over time) and band")
        ctx.save_table(ngrp, "atribucion_redes_grupos.csv", "Networks: attribution by input group and band, with share")
        ctx.save_table(nlag, "atribucion_redes_rezagos.csv",
                       "Networks: mean |attribution| of the history at each lag 1..360 h before the origin, per band")
        ctx.save_table(comp, "completitud_redes.csv",
                       "Expected-gradient completeness: sum of attributions vs f(x) - E[f(baseline)] per window and band")


if __name__ == "__main__":
    raise SystemExit(run_stage("13_explainability", main, RESULTS_VERSION))

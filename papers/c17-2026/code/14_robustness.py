# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 14_robustness — are the conclusions an artefact of 12 origins, of the season or of one seed? (RQ3, RQ4)

Why: the main evaluation uses 12 independent forecast windows per set, which
keeps the inference honest but leaves wide intervals. Three checks ask whether
the conclusions survive other reasonable choices, using the models ALREADY
trained (except for the seed check):

  1. Dense origins. Every day of 2025 at 00:00 whose 720 lead hours fall inside
     2025 (336 origins, about 242,000 forecast hours per model) instead of 12.
     Consecutive windows overlap, so intervals come from a moving-block
     bootstrap over origins (Kunsch, 1989) with one block = one window length
     (30 origins = 720 h, config `block_origins`), drawn only inside runs of
     consecutive origins; the conclusions are recomputed for other block
     lengths (`block_sensitivity`). p-values use the (k + 1)/(B + 1)
     correction, so none is reported as exactly 0. Reported: skill
     vs climatology per lead-time band, LightGBM minus every other model, and
     P10-P90 coverage (TFT native; point models with the residual quantiles that
     stage 12 fitted on 2024).
  2. Season. The same dense origins split by origin month: wet (Dec-Mar), dry
     (May-Aug) and transition (Apr, Sep-Nov). Blocks are drawn inside each
     contiguous run of a season (Jan-Mar and Dec are separate runs). Descriptive.
  3. Random seeds. Models whose fit depends on the seed (CatBoost, Random Forest,
     LSTM, TFT) are retrained with extra seeds and scored on the 12 test windows.
     LightGBM and XGBoost are configured without row or feature subsampling,
     so the seed does not enter their fit; the stage confirms it with two seeds
     on a training subset (ROB-T03).

Depends on: 05_trees_benchmark, 08_lstm, 09_tft (models), 11_evaluation, 12_calibration (residual quantiles).
Writes    : steps/14_robustness/
            predicciones_origenes_diarios.parquet  every model x dense origin x lead hour
            habilidad_origenes_diarios.csv         MAE and skill vs climatology with 95 % block-bootstrap CI, per band
            diferencias_origenes_diarios.csv       LightGBM minus each model, CI, bootstrap p and Holm, per band
            habilidad_por_estacion.csv             skill per season and band with CI
            cobertura_origenes_diarios.csv         P10-P90 coverage and quantile loss on the dense origins
            semillas_metricas.csv                  MAE per model, seed and band on the 12 test windows
            semillas_resumen.csv                   spread across seeds vs the LightGBM-TFT gap
            sensibilidad_bloque.csv                every comparison recomputed for each block length
Checks    : ROB-T01 dense origins are all in 2025 and complete · ROB-T02 dense-origin forecasts on the
            12 test origins equal those of 11_evaluation · ROB-T03 LightGBM and XGBoost predictions do not
            depend on the seed · ROB-T04 seed models load/train and predict the full test grid
Methodology: src/c17_integrity.py, src/c17_boosted_trees.py, src/c17_deep_models.py; bootstrap here.
"""

from __future__ import annotations

import dataclasses
import math
import os
import warnings

import numpy as np
import pandas as pd

import _common as C
import _data as D
import _networks as N
from _progress import prog
from _stage import run_stage

RESULTS_VERSION = 1

POINT = [D.CLIM, D.PERS, D.PRINCIPAL, "XGBoost|W1|D1|anom|P2|C0", "CatBoost|W1|D1|anom|P2|C0",
         "RandomForest|W1|D1|anom|P2|C0", "LSTM", "TFT", "TFT_sens_lr"]
FAMILY_ID = {"LightGBM": D.PRINCIPAL, "XGBoost": "XGBoost|W1|D1|anom|P2|C0", "CatBoost": "CatBoost|W1|D1|anom|P2|C0",
             "RandomForest": "RandomForest|W1|D1|anom|P2|C0"}


def opts(smoke: bool) -> dict:
    o = dict(C.CONFIG["robustness"])
    if smoke:
        o.update(o.get("smoke") or {})
    return o


def band_list(c) -> list:
    return [("global", 1, c.horizonte)] + [(f"{a:03d}-{b:03d}", a, b) for a, b in c.tramos_horizonte]


def season_of(month: int, seasons: dict) -> str:
    for k, months in seasons.items():
        if month in months:
            return k
    return "transition"


# --------------------------------------------------------------- dense predictions

def dense_origins(serie, c, o) -> list:
    t0 = pd.Timestamp(o["dense_start"])
    end = serie.index.max()
    out = []
    while t0 + pd.Timedelta(hours=c.horizonte - 1) <= end:
        out.append(t0)
        t0 += pd.Timedelta(hours=int(o["dense_step_h"]))
    return out


def dense_predictions(ctx, serie, art, c, man, origins) -> pd.DataFrame:
    import c17_boosted_trees as f2
    import c17_integrity as f1
    c2 = f2.ConfigF2()
    sha_csv = D.csv_sha256()
    resumen = C.read_json(C.STEPS / "05_trees_benchmark" / "resumen_matriz_entrenamiento.json")
    models = {D.CLIM: f1.Climatologia(), D.PERS: f1.PersistenciaDiaria(c.persistencia_dias_busqueda)}
    for e in D.tree_specs(c2)["familias"]:
        models[e.id] = D.load_tree(e, serie, art, c, c2, man, sha_csv, resumen)
    models.update(D.load_networks(serie, art, c, ctx.smoke))
    tramo = f1.tramo_de(np.arange(1, c.horizonte + 1), c)
    rows = []
    for i, t0 in enumerate(origins, 1):
        prog("origin", i, len(origins), "dense-origin forecasts")
        cx = f1.construir_contexto(serie, t0, c, art)
        y = serie["TT"].reindex(cx.fechas_validas).to_numpy(dtype="float64")
        for name, m in models.items():
            q = None
            if hasattr(m, "predict_cuantiles") and getattr(m, "tipo", "") == "tft":
                q, _ = m.predict_cuantiles(cx)
                yhat = q[:, q.shape[1] // 2]
            else:
                yhat = m.predict(cx)
            d = {"modelo": name, "origen_t0": t0, "h": np.arange(1, c.horizonte + 1), "tramo": tramo,
                 "fecha_valida": cx.fechas_validas, "y": y, "yhat": np.asarray(yhat, dtype="float64")}
            d.update({"q10": q[:, 0], "q50": q[:, 1], "q90": q[:, 2]} if q is not None else
                     {"q10": np.nan, "q50": np.nan, "q90": np.nan})
            rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True)


# ----------------------------------------------------------------------- bootstrap

def origin_sums(pred: pd.DataFrame, c, extra=None) -> dict:
    """{(model, band): (sum |e| per origin, n valid per origin)} with origins in time order."""
    pred = pred.dropna(subset=["y"]).assign(ae=lambda d: (d["yhat"] - d["y"]).abs())
    out = {}
    origins = sorted(pred["origen_t0"].unique())
    for name, a, b in band_list(c):
        s = pred[(pred["h"] >= a) & (pred["h"] <= b)]
        g = s.groupby(["modelo", "origen_t0"])["ae"].agg(["sum", "count"])
        for m in g.index.get_level_values(0).unique():
            gm = g.loc[m].reindex(origins, fill_value=0)
            out[(m, name)] = (gm["sum"].to_numpy(float), gm["count"].to_numpy(float))
    return out, origins


def runs_of(origins, step_h: int) -> list:
    """Split time-ordered origins into runs of consecutive origins (gap == step_h hours)."""
    t = pd.to_datetime(pd.Series(origins)).to_numpy()
    if len(t) == 0:
        return []
    gaps = np.diff(t) != np.timedelta64(int(step_h), "h")
    cuts = np.flatnonzero(gaps) + 1
    return [np.arange(a, b) for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(t)])]


def block_indices(origins, step_h: int, block: int, B: int, rng) -> np.ndarray:
    """Moving-block bootstrap (Kunsch, 1989) inside each run of consecutive origins.

    Every replicate keeps the length of every run and only draws blocks of
    `block` consecutive origins that lie entirely inside one run, so origins far
    apart in time (e.g. 30 April and 1 September in the transition season, or
    the end and the start of the year) are never glued together. A run shorter
    than `block` is drawn as one block of its own length. Returns B x n indices.
    """
    parts = []
    for run in runs_of(origins, step_h):
        n, L = len(run), min(block, len(run))
        k = math.ceil(n / L)
        starts = rng.integers(0, n - L + 1, size=(B, k))
        idx = (starts[:, :, None] + np.arange(L)[None, None, :]).reshape(B, -1)[:, :n]
        parts.append(run[idx])
    return np.concatenate(parts, axis=1)


def p_two_sided(rep: np.ndarray) -> float:
    """Two-sided bootstrap p-value with the (k + 1)/(B + 1) correction (Davison & Hinkley, 1997).

    The plain share of replicates beyond zero can be exactly 0, which only says
    that none of the B replicates crossed it; the smallest reportable p is 2/(B + 1).
    """
    B = len(rep)
    k = min(int((rep <= 0).sum()), int((rep >= 0).sum()))
    return float(min(1.0, 2 * (k + 1) / (B + 1)))


def skill_table(sums, origins, models, c, block, B, seed, step_h, label="all") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = block_indices(origins, step_h, block, B, rng)
    rows = []
    for name, _, _ in band_list(c):
        if (D.CLIM, name) not in sums:
            continue
        cs, cn = sums[(D.CLIM, name)]
        clim = cs.sum() / cn.sum()
        clim_b = cs[idx].sum(1) / cn[idx].sum(1)
        for m in models:
            if (m, name) not in sums:
                continue
            s, n = sums[(m, name)]
            mae = s.sum() / n.sum()
            mae_b = s[idx].sum(1) / n[idx].sum(1)
            sk_b = 1 - mae_b / clim_b
            rows.append({"subconjunto": label, "tramo": name, "modelo": m, "modelo_nombre": D.display_name(m),
                         "n_origenes": len(origins), "MAE": mae, "MAE_IC_inf": np.quantile(mae_b, 0.025),
                         "MAE_IC_sup": np.quantile(mae_b, 0.975), "habilidad": 1 - mae / clim,
                         "habilidad_IC_inf": np.quantile(sk_b, 0.025), "habilidad_IC_sup": np.quantile(sk_b, 0.975),
                         "bloque_origenes": block, "p_boot_habilidad": p_two_sided(sk_b)})
    out = pd.DataFrame(rows)
    if len(out):
        import c17_statistics as st
        out["p_Holm_habilidad"] = np.nan          # Holm over the models compared with climatology, within band
        for _, ix in out.groupby(["subconjunto", "tramo"]).groups.items():
            out.loc[ix, "p_Holm_habilidad"] = st.holm(out.loc[ix, "p_boot_habilidad"].to_numpy())
    return out


def difference_table(sums, origins, ref, others, c, block, B, seed, step_h) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 1)
    idx = block_indices(origins, step_h, block, B, rng)
    rows = []
    for name, _, _ in band_list(c):
        rs, rn = sums[(ref, name)]
        for m in others:
            if (m, name) not in sums:
                continue
            s, n = sums[(m, name)]
            d = rs.sum() / rn.sum() - s.sum() / n.sum()
            d_b = rs[idx].sum(1) / rn[idx].sum(1) - s[idx].sum(1) / n[idx].sum(1)
            rows.append({"tramo": name, "A": ref, "B": m, "A_nombre": D.display_name(ref), "B_nombre": D.display_name(m),
                         "dMAE": d, "IC_inf": np.quantile(d_b, 0.025), "IC_sup": np.quantile(d_b, 0.975),
                         "bloque_origenes": block, "p_boot": p_two_sided(d_b)})
    out = pd.DataFrame(rows)
    import c17_statistics as st
    out["p_Holm"] = np.nan
    for _, ix in out.groupby("tramo").groups.items():
        out.loc[ix, "p_Holm"] = st.holm(out.loc[ix, "p_boot"].to_numpy())
    return out


def coverage_table(pred, rq, c, block, B, seed, step_h) -> pd.DataFrame:
    """P10-P90 coverage and quantile loss on the dense origins with block-bootstrap CI."""
    sub = pred[pred["modelo"].isin(["TFT", "TFT_sens_lr"])].copy()
    rec = pred.merge(rq[["modelo", "tramo", "r_q10", "r_q50", "r_q90"]].assign(
        modelo=lambda d: d["modelo"].str.replace("#cal", "", regex=False)), on=["modelo", "tramo"], how="inner")
    rec = rec.assign(q10=rec["yhat"] + rec["r_q10"], q50=rec["yhat"] + rec["r_q50"], q90=rec["yhat"] + rec["r_q90"],
                     modelo=rec["modelo"] + "#cal").drop(columns=["r_q10", "r_q50", "r_q90"])
    allq = pd.concat([sub, rec], ignore_index=True).dropna(subset=["y", "q10"])
    y, q10, q50, q90 = (allq[k].to_numpy() for k in ("y", "q10", "q50", "q90"))
    allq["dentro"] = ((y >= q10) & (y <= q90)).astype(float)
    ql = lambda q, t: np.maximum(t * (y - q), (t - 1) * (y - q))   # noqa: E731
    allq["QL"] = (ql(q10, 0.1) + ql(q50, 0.5) + ql(q90, 0.9)) / 3
    allq["ancho"] = q90 - q10
    origins = sorted(allq["origen_t0"].unique())
    rng = np.random.default_rng(seed + 2)
    idx = block_indices(origins, step_h, block, B, rng)
    rows = []
    for name, a, b in band_list(c):
        s = allq[(allq["h"] >= a) & (allq["h"] <= b)]
        g = s.groupby(["modelo", "origen_t0"])[["dentro", "QL", "ancho"]].agg(["sum", "count"])
        for m in s["modelo"].unique():
            gm = g.loc[m].reindex(origins, fill_value=0)
            n = gm[("dentro", "count")].to_numpy(float)
            vals = {}
            for k in ("dentro", "QL", "ancho"):
                v = gm[(k, "sum")].to_numpy(float)
                vals[k] = (v.sum() / n.sum(), v[idx].sum(1) / n[idx].sum(1))
            rows.append({"tramo": name, "modelo": m, "modelo_nombre": D.display_name(m) if m.endswith("#cal")
                         else f"{D.display_name(m)} (native quantiles)", "n_origenes": len(origins),
                         "PICP": vals["dentro"][0], "PICP_IC_inf": np.quantile(vals["dentro"][1], 0.025),
                         "PICP_IC_sup": np.quantile(vals["dentro"][1], 0.975), "QL_media": vals["QL"][0],
                         "QL_IC_inf": np.quantile(vals["QL"][1], 0.025), "QL_IC_sup": np.quantile(vals["QL"][1], 0.975),
                         "MPIW": vals["ancho"][0]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- seeds

def seed_runs(ctx, serie, art, c, man, o) -> tuple:
    import torch
    import c17_boosted_trees as f2
    import c17_deep_models as f3
    import c17_integrity as f1
    c2 = f2.ConfigF2()
    sha_csv = D.csv_sha256()
    seeds = [int(s) for s in o["seeds"]]
    wanted = list(o["seed_models"])
    test = {"prueba_corregido": man["prueba_corregido"]}
    preds = []

    trees = [f for f in wanted if f in FAMILY_ID]
    if True:   # the training matrix is needed for ROB-T03 even when no tree family is re-seeded
        M = D.training_matrix(serie, art, c, c2, ctx.smoke)
        D.verify_matrix_summary(M)
        Xc, climc, _, sup = D.control_inputs(serie, art, c, c2, man)
        # ROB-T03: seed invariance of LightGBM and XGBoost (subset fit, seeds 42 vs 43).
        n = min(c2.n_filas_test_determinismo, len(M.y_abs))
        ok, det = True, []
        for fam in ("LightGBM", "XGBoost"):
            esp = dataclasses.replace(D.tree_specs(c2)["principal"], familia=fam)
            cols = f2.columnas_modelo(esp, c2)
            ix = [M.columnas.index(x) for x in cols]
            p = []
            for s in (c.semilla, c.semilla + 1):
                est = f2._crear_estimador(fam, c2.params(fam), s)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    est.fit(M.sub(cols)[:n], M.y_anom[:n])
                p.append(np.asarray(est.predict(Xc[:, ix]), dtype="float64"))
            same = bool(np.array_equal(p[0], p[1]))
            ok &= same
            det.append(f"{fam} {'identical' if same else 'DIFFERENT'}")
        ctx.check("ROB-T03", "LightGBM and XGBoost (no row or feature subsampling): seeds 42 and 43 give bitwise-"
                  f"identical predictions when fitted on a training subset of {n} rows", ok, "; ".join(det))
        for fam in trees:
            esp = dataclasses.replace(D.tree_specs(c2)["principal"], familia=fam)
            for s in seeds:
                prog("seed model", len(preds) + 1, len(trees) * len(seeds), "seed runs (trees)")
                cs = dataclasses.replace(c, semilla=s)
                m, _ = f2.entrenar_o_cargar(esp, M, art, cs, c2, D.tree_cache(), sha_csv, D.use_cache(), Xc, climc)
                preds.append(f2.predecir_ventanas(m, serie, art, c, test, f"{esp.id}", modo="causal").assign(semilla=s))
        del M

    nets = [n_ for n_ in wanted if n_ in ("LSTM", "TFT", "TFT_sens_lr")]
    if nets:
        c3 = f3.ConfigF3()
        recs = D.network_records()
        nets = [n_ for n_ in nets if n_ in recs]
        esc = D.load_scaler(serie, art, c)
        orig = f3.origenes_entrenamiento(c, c3)
        ent = f3.construir_datos(serie, orig, art, esc, c, c3)
        v_val, _ = man["validacion_corregido"]
        val = f3.construir_datos(serie, list(v_val["origen_t0"]), art, esc, c, c3)
        disp = D.device()
        torch.set_num_threads(os.cpu_count() or 2)
        for name in nets:
            r = recs[name]
            esp = f3.EspecRed(name, "lstm" if name == "LSTM" else "tft", float(r["lr"]), int(r["epocas"]),
                              int(r["lote"]), r["rol"])
            for s in seeds:
                ctx.log.info(f"training {name} with seed {s}")
                cs = dataclasses.replace(c, semilla=s)
                folder = C.MODELS / "networks" / ("smoke" if ctx.smoke else "full") / f"seed_{s}" / name
                red, _, meta = f3.entrenar_red(esp, ent, val, esc, cs, c3, disp, folder, sha_csv,
                                               usar_cache=D.use_cache(), epocas=N.epochs_for(esp, ctx.smoke),
                                               verbose=False)
                m = f3.ModeloRed(name, red, esp.tipo, art, esc, c3, disp)
                p, _ = f3.predecir_ventanas(m, serie, art, c, test)
                preds.append(p.assign(semilla=s, epoca_elegida=int(meta["mejor_epoca"])))
        del ent
    return pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()


def main(ctx) -> None:
    import c17_boosted_trees as f2
    c, serie, art, man = D.bundle()
    o = opts(ctx.smoke)
    B = int(o["bootstrap_B"])
    step = int(o["dense_step_h"])
    auto = max(1, math.ceil(c.horizonte / step))            # one window length, in origins
    block = int(o["block_origins"]) if o.get("block_origins") else auto
    sens = [int(b) for b in (o.get("block_sensitivity") or []) if int(b) != block]
    seed = c.semilla

    with ctx.step(f"forecasts from dense origins (every {step} h in 2025)"):
        origins = dense_origins(serie, c, o)
        pred = dense_predictions(ctx, serie, art, c, man, origins)
        ok = (min(origins) >= pd.Timestamp(c.inicio_prueba)
              and pd.to_datetime(pred["fecha_valida"]).max() <= serie.index.max()
              and pred.groupby("modelo").size().nunique() == 1)
        ctx.check("ROB-T01", "Dense origins all in 2025 with the full 720-h grid for every model", bool(ok),
                  f"{len(origins)} origins {origins[0].date()} → {origins[-1].date()} · block = {block} origins")
        comb = D.read_long(C.STEPS / "11_evaluation" / "predicciones_combinadas.parquet")
        ref = comb[comb["conjunto"] == "prueba_corregido"]
        common = sorted(set(pd.to_datetime(ref["origen_t0"])) & set(origins))
        a = pred[pred["origen_t0"].isin(common)].sort_values(["modelo", "origen_t0", "h"])
        b = ref[ref["origen_t0"].isin(common) & ref["modelo"].isin(POINT)].sort_values(["modelo", "origen_t0", "h"])
        same = len(common) > 0 and len(a) == len(b) and np.array_equal(a["yhat"].to_numpy(), b["yhat"].to_numpy())
        ctx.check("ROB-T02", "On the test origins that coincide with dense origins, forecasts equal 11_evaluation "
                  "(same models, same inputs)", bool(same) or len(common) == 0,
                  f"{len(common)} common origins" + ("" if len(common) else " (none in this mode)"))

    with ctx.step(f"skill and differences, moving-block bootstrap of {block} origins (B = {B})"):
        sums, ords = origin_sums(pred, c)
        models = [m for m in POINT if m != D.CLIM]
        others = [m for m in POINT if m != D.PRINCIPAL]
        skill = skill_table(sums, ords, models, c, block, B, seed, step)
        diff = difference_table(sums, ords, D.PRINCIPAL, others, c, block, B, seed, step)
        for _, r in skill[skill["tramo"].isin(["global", "001-024", "337-720"])].iterrows():
            if r["modelo"] in (D.PRINCIPAL, "LSTM", "TFT"):
                ctx.result(f"dense_skill.{r['modelo_nombre']}.{r['tramo']}", float(r["habilidad"]), "fraction",
                           f"skill vs climatology, {len(ords)} daily origins 2025, band {r['tramo']}",
                           "steps/14_robustness/habilidad_origenes_diarios.csv", rq="RQ3",
                           ci95=[float(r["habilidad_IC_inf"]), float(r["habilidad_IC_sup"])],
                           p_boot=float(r["p_boot_habilidad"]))
        g = diff[(diff["B"] == "TFT") & (diff["tramo"] == "global")]
        if len(g):
            g = g.iloc[0]
            ctx.result("dense.dMAE_LightGBM_minus_TFT", float(g["dMAE"]), "°C",
                       f"LightGBM - TFT global MAE on {len(ords)} daily origins (block bootstrap)",
                       "steps/14_robustness/diferencias_origenes_diarios.csv", rq="RQ3",
                       ci95=[float(g["IC_inf"]), float(g["IC_sup"])], p_boot=float(g["p_boot"]),
                       p_Holm=float(g["p_Holm"]))

    with ctx.step(f"block-length sensitivity ({', '.join(map(str, [block] + sens))} origins)"):
        sk_s, df_s = [skill], [diff]
        for bl in sens:
            sk_s.append(skill_table(sums, ords, models, c, bl, B, seed, step))
            df_s.append(difference_table(sums, ords, D.PRINCIPAL, others, c, bl, B, seed, step))
        sk_s, df_s = pd.concat(sk_s, ignore_index=True), pd.concat(df_s, ignore_index=True)
        sig = df_s.assign(sig=df_s["p_Holm"] < 0.05).pivot_table(index=["tramo", "B"], columns="bloque_origenes",
                                                                  values="sig", aggfunc="first")
        stable = bool((sig.nunique(axis=1) == 1).all())
        g = df_s[(df_s["B"] == "TFT") & (df_s["tramo"] == "global")]
        ctx.result("block_sensitivity.same_conclusions", stable, "", "Holm-significance of every LightGBM comparison "
                   f"is the same for blocks of {sorted(set(df_s['bloque_origenes']))} origins",
                   "steps/14_robustness/sensibilidad_bloque.csv", rq="RQ3",
                   lightgbm_minus_tft_p_holm={int(r.bloque_origenes): float(r.p_Holm) for r in g.itertuples()})
        if not stable:
            ch = sig[sig.nunique(axis=1) > 1].reset_index()
            ctx.note("Holm significance changes with the block length for: "
                     + "; ".join(f"{r['tramo']} LightGBM vs {D.display_name(r['B'])}" for _, r in ch.iterrows()))

    with ctx.step("season split (wet / dry / transition)"):
        seasons = {k: list(v) for k, v in o["seasons"].items()}
        tabs = []
        for sname in list(seasons) + ["transition"]:
            keep = [t for t in ords if season_of(pd.Timestamp(t).month, seasons) == sname]
            if len(keep) < 2:
                continue
            ps = pred[pred["origen_t0"].isin(keep)]
            s2, o2 = origin_sums(ps, c)
            # Blocks are drawn inside each contiguous run of the season (e.g. Jan-Mar and Dec for "wet"),
            # never across the gap between runs.
            tabs.append(skill_table(s2, o2, models, c, block, B, seed, step, label=sname))
        season = pd.concat(tabs, ignore_index=True)

    with ctx.step("coverage on the dense origins"):
        rq = pd.read_csv(C.STEPS / "12_calibration" / "cuantiles_residuales_validacion.csv")
        cov = coverage_table(pred, rq, c, block, B, seed, step)
        for _, r in cov[cov["tramo"] == "global"].iterrows():
            if r["modelo"] in ("TFT", "TFT_sens_lr", D.PRINCIPAL + "#cal", "LSTM#cal"):
                ctx.result(f"dense_picp.{r['modelo_nombre']}", float(r["PICP"]), "fraction",
                           f"P10-P90 coverage on {len(ords)} daily origins (nominal 0.80)",
                           "steps/14_robustness/cobertura_origenes_diarios.csv", rq="RQ4",
                           ci95=[float(r["PICP_IC_inf"]), float(r["PICP_IC_sup"])])

    with ctx.step("random-seed variability"):
        sp = seed_runs(ctx, serie, art, c, man, o)
        filas = []
        base = comb[(comb["conjunto"] == "prueba_corregido")]
        for m in base["modelo"].unique():
            if m in POINT:
                for name, a_, b_ in band_list(c):
                    s = base[(base["modelo"] == m) & (base["h"].between(a_, b_))]
                    filas.append({"modelo": m, "semilla": c.semilla, "tramo": name,
                                  "MAE": float((s["yhat"] - s["y"]).abs().mean())})
        if len(sp):
            for (m, s_), g in sp.groupby(["modelo", "semilla"], sort=False):
                for name, a_, b_ in band_list(c):
                    s = g[g["h"].between(a_, b_)]
                    filas.append({"modelo": m, "semilla": int(s_), "tramo": name,
                                  "MAE": float((s["yhat"] - s["y"]).abs().mean())})
            n_ok = sp.groupby(["modelo", "semilla"]).size()
            ctx.check("ROB-T04", "Every seed model predicts the full 12 x 720 test grid",
                      bool((n_ok == 12 * c.horizonte).all()), f"{len(n_ok)} seed runs")
        sm = pd.DataFrame(filas)
        sm["modelo_nombre"] = sm["modelo"].map(D.display_name)
        seeded = set(sp["modelo"]) if len(sp) else set()
        res = []
        for (m, tr), g in sm[sm["modelo"].isin(seeded)].groupby(["modelo", "tramo"], sort=False):
            res.append({"modelo": m, "modelo_nombre": D.display_name(m), "tramo": tr, "n_semillas": len(g),
                        "MAE_min": g["MAE"].min(), "MAE_max": g["MAE"].max(), "MAE_media": g["MAE"].mean(),
                        "MAE_sd": g["MAE"].std(ddof=1) if len(g) > 1 else np.nan,
                        "rango": g["MAE"].max() - g["MAE"].min()})
        res = pd.DataFrame(res)
        lg = sm[(sm["modelo"] == D.PRINCIPAL)].set_index("tramo")["MAE"]
        if len(res):
            res["MAE_LightGBM"] = res["tramo"].map(lg)
            res["LightGBM_mejor_en_todas"] = res["MAE_LightGBM"] < res["MAE_min"]
            res["LightGBM_mejor_en_ninguna"] = res["MAE_LightGBM"] > res["MAE_max"]
            for _, r in res[res["tramo"] == "global"].iterrows():
                ctx.result(f"seed_range.{r['modelo_nombre']}", float(r["rango"]), "°C",
                           f"range of global test MAE of {r['modelo_nombre']} over {r['n_semillas']} seeds",
                           "steps/14_robustness/semillas_resumen.csv", rq="RQ3",
                           mae_min=float(r["MAE_min"]), mae_max=float(r["MAE_max"]),
                           lightgbm_better_for_every_seed=bool(r["LightGBM_mejor_en_todas"]))

    with ctx.step("write"):
        ctx.save_table(pred, "predicciones_origenes_diarios.parquet",
                       "Forecasts of every operational model from every dense 2025 origin (y, yhat, q10/q50/q90 TFT)")
        ctx.save_table(skill, "habilidad_origenes_diarios.csv",
                       "MAE and skill vs climatology with 95 % moving-block-bootstrap CI and Holm p, per model and band")
        ctx.save_table(diff, "diferencias_origenes_diarios.csv",
                       "LightGBM minus each model: ΔMAE, 95 % CI, two-sided bootstrap p and Holm (within band)")
        ctx.save_table(season, "habilidad_por_estacion.csv", "Skill vs climatology by season (origin month) and band; "
                       "block bootstrap inside each contiguous run of the season")
        ctx.save_table(df_s.merge(sk_s[["subconjunto", "tramo", "modelo", "bloque_origenes", "habilidad", "habilidad_IC_inf",
                                        "habilidad_IC_sup", "p_Holm_habilidad"]].rename(columns={"modelo": "B"}),
                                  on=["tramo", "B", "bloque_origenes"], how="left"),
                       "sensibilidad_bloque.csv", "LightGBM minus each model (and each model's skill) for every block "
                       "length of the sensitivity analysis")
        ctx.save_table(cov, "cobertura_origenes_diarios.csv",
                       "P10-P90 coverage, quantile loss and width on the dense origins (TFT native; point models "
                       "with the 2024 residual quantiles of stage 12)")
        ctx.save_table(sm, "semillas_metricas.csv", "Test MAE per model, seed and band (seed 42 = main run)")
        ctx.save_table(res, "semillas_resumen.csv", "Spread of test MAE across seeds and LightGBM comparison")


if __name__ == "__main__":
    raise SystemExit(run_stage("14_robustness", main, RESULTS_VERSION))

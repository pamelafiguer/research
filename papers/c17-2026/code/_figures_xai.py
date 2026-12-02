# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Figures Fig23-Fig28: SHAP explanations (stage 13) and robustness checks (stage 14).

Same style, writer and caption rules as src/c17_figures.py (`gr`): every figure
is saved as PNG + PDF next to the CSV of the numbers it draws.

  Fig23  TreeSHAP: share of each input group by lead-time band (LightGBM) and by tree family
  Fig24  TreeSHAP summary (beeswarm) of the main LightGBM, top features
  Fig25  Network attributions: input groups by band (LSTM, TFT) and how far back they look
  Fig26  Dense daily origins 2025: skill vs climatology, LightGBM vs others, interval coverage
  Fig27  Skill vs climatology by season (wet, dry, transition) and lead-time band
  Fig28  Random-seed variability of test MAE against the LightGBM-TFT gap
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GROUP_ORDER = ["Temperature history", "Climatology", "Lead time", "Calendar", "Humidity", "T_dep", "Wind",
               "Pressure", "Rainfall", "Missing-data mask"]
BANDS = ["global", "001-024", "025-072", "073-168", "169-336", "337-720"]


def _heat(ax, M, rows, cols, gr, fmt="{:.0%}", cmap=None, vmin=0, vmax=None, norm=None):
    import matplotlib.colors as mcolors
    cmap = cmap or mcolors.LinearSegmentedColormap.from_list("azul", ["#ffffff"] + gr.AZUL_RAMPA)
    im = ax.imshow(M, cmap=cmap, vmin=None if norm else vmin, vmax=None if norm else vmax, norm=norm, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, fontsize=6.3, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=6.5)
    ax.grid(False)
    lim = np.nanmax(np.abs(M)) if np.isfinite(M).any() else 1
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isfinite(v):
                dark = (abs(v) / lim > 0.6) if norm is not None else (v / (vmax or lim) > 0.55)
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=5.6,
                        color="white" if dark else gr.TINTA)
    return im


def fig23_shap_trees(W, gr, grp: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    lg = grp[grp["modelo"] == "LightGBM|W1|D1|anom|P2|C0"]
    groups = [g for g in GROUP_ORDER if g in set(lg["grupo"])]
    M = lg.pivot(index="grupo", columns="tramo", values="proporcion").reindex(index=groups, columns=BANDS).to_numpy()
    fams = [m for m in gr.ESTILO if m in set(grp["modelo"])]
    G = (grp[grp["tramo"] == "global"].pivot(index="grupo", columns="modelo", values="proporcion")
         .reindex(index=groups, columns=fams).to_numpy())
    fig, (a, b) = plt.subplots(1, 2, figsize=(gr.ANCHO2, 78 * gr.MM), width_ratios=[1.25, 1],
                               gridspec_kw={"wspace": 0.55})
    vmax = float(np.nanmax(np.r_[M.ravel(), G.ravel()]))
    _heat(a, M, groups, [gr.TRAMOS_ETQ[t] for t in BANDS], gr, vmax=vmax)
    a.set_xlabel("Lead-time band (h)")
    a.set_title("LightGBM: share of mean |SHAP|\nby input group and lead time", pad=8)
    gr.letra(a, "a")
    _heat(b, G, [""] * len(groups), [gr.ESTILO[m][0] for m in fams], gr, vmax=vmax)
    b.set_title("All lead times:\nshare by tree family", pad=8)
    gr.letra(b, "b")
    datos = grp.copy()
    W.guardar(fig, "Fig23_shap_trees", datos,
              "TreeSHAP attribution of the tree models on the 12 test windows of 2025 (8,640 forecast hours; Random "
              "Forest on a random subset). Each cell is the mean absolute sum of the SHAP values of one input group, "
              "as a share of the total across groups; SHAP values are in °C of temperature anomaly. (a) Main LightGBM "
              "by lead-time band. (b) The four tree families over all lead times. Attribution describes the fitted "
              "models; whether an input improves accuracy is tested by the ablation (Fig07, Fig21).")


def fig24_shap_beeswarm(W, gr, rows: pd.DataFrame, n_top: int = 15) -> None:
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    feats = [c[5:] for c in rows.columns if c.startswith("shap|")][:n_top]
    fig, ax = plt.subplots(figsize=(gr.ANCHO1 * 1.55, (24 + 7 * len(feats)) * gr.MM))
    cmap = mcolors.LinearSegmentedColormap.from_list("bv", ["#2a78d6", "#d9d8d2", "#d03b3b"])
    rng = np.random.default_rng(0)
    datos = []
    for i, f in enumerate(feats[::-1]):
        s = rows[f"shap|{f}"].to_numpy()
        v = rows[f"valor|{f}"].to_numpy(dtype=float)
        pct = pd.Series(v).rank(pct=True).to_numpy()
        y = i + rng.uniform(-0.3, 0.3, len(s))
        ax.scatter(s, y, c=pct, cmap=cmap, s=1.2, alpha=0.5, linewidths=0, rasterized=True)
        datos.append({"feature": f, "mean_abs_shap": float(np.abs(s).mean()), "p05_shap": float(np.quantile(s, 0.05)),
                      "p95_shap": float(np.quantile(s, 0.95))})
    ax.axvline(0, color=gr.TINTA3, lw=0.7)
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels(feats[::-1], fontsize=6.3)
    ax.set_xlabel("SHAP value (°C of anomaly; > 0 raises the forecast)")
    ax.grid(axis="y", visible=False)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=ax, pad=0.02, fraction=0.04)
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["low", "high"])
    cb.set_label("Feature value (percentile)", fontsize=6.5)
    ax.set_title(f"LightGBM: SHAP summary of the {len(feats)} most important inputs", pad=8)
    W.guardar(fig, "Fig24_shap_lightgbm_summary", pd.DataFrame(datos),
              "TreeSHAP summary of the main LightGBM on the 12 test windows of 2025: one dot per forecast hour, "
              "position = SHAP value (°C of anomaly), colour = percentile of the input value. Inputs are ordered by "
              "mean |SHAP|. Names: lagN = value N hours before the origin; medN = mean over the last N hours; h = lead "
              "time; clim_TT = training month-hour climatology.")


def fig25_network_attribution(W, gr, ngrp: pd.DataFrame, nlag: pd.DataFrame, tlag: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    nets = [m for m in ("LSTM", "TFT", "TFT_sens_lr") if m in set(ngrp["modelo"])]
    groups = [g for g in GROUP_ORDER if g in set(ngrp["grupo"])]
    fig, axs = plt.subplots(2, 2, figsize=(gr.ANCHO2, 150 * gr.MM), gridspec_kw={"wspace": 0.45, "hspace": 0.75})
    axs = axs.ravel()
    Ms = [ngrp[ngrp["modelo"] == n].pivot(index="grupo", columns="tramo", values="proporcion")
          .reindex(index=groups, columns=BANDS).to_numpy() for n in nets]
    vmax = float(np.nanmax(np.concatenate([m.ravel() for m in Ms])))
    for k, (n, M) in enumerate(zip(nets, Ms)):
        ax = axs[k]
        _heat(ax, M, groups, [gr.TRAMOS_ETQ[t] for t in BANDS], gr, vmax=vmax)
        ax.set_title(f"{gr.ESTILO[n][0]}: share of attribution", pad=8)
        ax.set_xlabel("Lead-time band (h)")
        gr.letra(ax, "abcd"[k])
    for ax in axs[len(nets):-1]:
        ax.set_visible(False)
    ax = axs[-1]
    for n in nets:
        s = nlag[(nlag["modelo"] == n) & (nlag["tramo"] == "global")].sort_values("rezago_h")
        lab, col, _, ls = gr.ESTILO[n]
        ax.plot(s["rezago_h"], s["proporcion"].cumsum(), color=col, ls=ls, lw=1.4, label=lab)
    lgb = tlag[(tlag["modelo"] == "LightGBM|W1|D1|anom|P2|C0") & (tlag["tramo"] == "global")]
    edges = {"1 h": 1, "2-24 h": 24, "25-72 h": 72, "73-168 h": 168, "169-360 h": 360}
    lgb = lgb[lgb["rezago"].isin(edges)].assign(x=lambda d: d["rezago"].map(edges)).sort_values("x")
    if len(lgb):
        sh = lgb["media_abs_shap"] / lgb["media_abs_shap"].sum()
        ax.step(lgb["x"], sh.cumsum(), where="post", color=gr.ESTILO["LightGBM|W1|D1|anom|P2|C0"][1], lw=1.2,
                label="LightGBM (history features)")
    ax.set_xscale("log")
    ax.set_xticks([1, 6, 24, 72, 168, 360])
    ax.set_xticklabels(["1", "6", "24", "72", "168", "360"])
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Hours before the origin (log scale)")
    ax.set_ylabel("Cumulative share of\nhistory attribution")
    ax.set_title("How far back the models look", pad=8)
    ax.legend(loc="upper left", fontsize=6)
    gr.letra(ax, "d")
    W.guardar(fig, "Fig25_network_attribution", pd.concat([ngrp.assign(tabla="groups"), nlag.assign(tabla="lags")]),
              "Expected-gradient SHAP attributions of the networks on the 12 test windows of 2025. They explain the MEAN "
              "forecast anomaly of each lead-time band (not each hourly value) against a baseline of training-period "
              "origins; a second run with other baselines and twice the samples checks their stability (XAI-T05). (a-c) Share of "
              "the attribution carried by each input group (calendar includes the static day-of-year input). (d) "
              "Cumulative share of the attribution of the 360-h history by hours before the origin, over all lead "
              "times; for LightGBM, by the look-back of its history features (TreeSHAP).")


def fig26_dense(W, gr, skill: pd.DataFrame, diff: pd.DataFrame, cov: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(gr.ANCHO2, 165 * gr.MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.62, wspace=1.0)
    a = fig.add_subplot(gs[0, :])
    b = fig.add_subplot(gs[1, 0])
    cax = fig.add_subplot(gs[1, 1])
    s = skill[skill["subconjunto"] == "all"]
    # Daily persistence (skill about -0.36) is left out of the panels: it squeezed every other model into a
    # thin band. Its numbers are in the data CSV.
    models = [m for m in gr.ESTILO if m in set(s["modelo"]) and m != "REF|Persistencia_diaria"]
    off = np.linspace(-0.32, 0.32, len(models))
    for k, m in enumerate(models):
        lab, col, mk, ls = gr.ESTILO[m]
        g = s[s["modelo"] == m].set_index("tramo").reindex(BANDS)
        x = np.arange(len(BANDS)) + off[k]
        a.errorbar(x, g["habilidad"], yerr=[g["habilidad"] - g["habilidad_IC_inf"], g["habilidad_IC_sup"] - g["habilidad"]],
                   fmt=mk or "o", color=col, ms=3, lw=0.8, capsize=0, label=lab, mfc="white" if ls != "-" else col)
    a.axhline(0, color=gr.TINTA, lw=0.8)
    a.set_xticks(range(len(BANDS)))
    a.set_xticklabels([gr.TRAMOS_ETQ[t] for t in BANDS], fontsize=6.3, rotation=40, ha="right", rotation_mode="anchor")
    a.set_xlabel("Lead-time band (h)")
    a.set_ylabel("Skill vs climatology (1 − MAE/MAE_clim)")
    n = int(s["n_origenes"].iloc[0]) if len(s) else 0
    a.set_title(f"Skill on {n} daily origins of 2025", pad=8)
    a.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=6, ncol=1)
    gr.letra(a, "a")
    d = diff[(diff["tramo"] == "global") & (diff["B"] != "REF|Persistencia_diaria")].iloc[::-1]
    y = np.arange(len(d))
    b.errorbar(d["dMAE"], y, xerr=[d["dMAE"] - d["IC_inf"], d["IC_sup"] - d["dMAE"]], fmt="o", color=gr.TINTA, ms=3,
               lw=0.9, capsize=0)
    b.axvline(0, color=gr.TINTA3, lw=0.8)
    b.xaxis.set_major_locator(plt.MaxNLocator(nbins=4))
    b.set_yticks(y)
    b.set_yticklabels([gr.ESTILO.get(m, (m,))[0] for m in d["B"]], fontsize=6.2)
    b.set_xlabel("ΔMAE LightGBM − model (°C)\n← LightGBM better")
    b.set_title("LightGBM vs each model", pad=8)
    b.grid(axis="y", visible=False)
    gr.letra(b, "b")
    c = cov[cov["tramo"] == "global"].sort_values("PICP")
    y = np.arange(len(c))
    nat = ~c["modelo"].str.endswith("#cal")
    cax.errorbar(c["PICP"], y, xerr=[c["PICP"] - c["PICP_IC_inf"], c["PICP_IC_sup"] - c["PICP"]], fmt="none",
                 ecolor=gr.TINTA2, lw=0.8)
    cax.scatter(c["PICP"][~nat], y[~nat], s=16, color="#2a78d6", zorder=3)
    cax.scatter(c["PICP"][nat], y[nat], s=20, marker="D", color="#b33a3a", zorder=3)
    cax.axvline(0.8, color=gr.TINTA3, ls="--", lw=0.8)
    cax.set_yticks(y)
    cax.set_yticklabels([t.replace(" + residual quantiles", " + RQ").replace(" (native quantiles)", " (native)")
                         for t in c["modelo_nombre"]], fontsize=6.0)
    cax.set_xlabel("P10–P90 coverage (nominal 0.80)")
    cax.set_title("Interval coverage", pad=8)
    cax.grid(axis="y", visible=False)
    gr.letra(cax, "c")
    W.guardar(fig, "Fig26_dense_origins", pd.concat([skill.assign(tabla="skill"), diff.assign(tabla="diff"),
                                                     cov.assign(tabla="coverage")]),
              f"Robustness to the number of forecast origins: {n} daily origins of 2025 instead of 12, with the models "
              "already trained. Bars: 95 % moving-block-bootstrap intervals over origins (block = 30 consecutive origins, "
              "one window length, so overlapping windows stay together; other block lengths in sensibilidad_bloque.csv). (a) Skill vs the month-hour climatology by lead-time band. "
              "(b) Global MAE of LightGBM minus each model. Daily persistence (skill ≈ −0.36) is omitted from (a) and (b) for "
              "scale; see the data CSV. (c) Global P10–P90 coverage: TFT native quantiles (diamonds) "
              "and point models with the residual quantiles fitted on 2024 (RQ, stage 12).")


def fig27_seasons(W, gr, season: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    labels = {"wet": "Wet season (Dec–Mar)", "dry": "Dry season (May–Aug)", "transition": "Transition (Apr, Sep–Nov)"}
    subs = [k for k in ("wet", "dry", "transition") if k in set(season["subconjunto"])]
    models = [m for m in gr.ESTILO if m in set(season["modelo"])]
    fig, axs = plt.subplots(1, len(subs), figsize=(gr.ANCHO2, 74 * gr.MM), sharey=True, gridspec_kw={"wspace": 0.08})
    axs = np.atleast_1d(axs)
    Ms = [season[season["subconjunto"] == k].pivot(index="modelo", columns="tramo", values="habilidad")
          .reindex(index=models, columns=BANDS).to_numpy() for k in subs]
    lim = float(np.nanmax(np.abs(np.concatenate([m.ravel() for m in Ms]))))
    norm = mcolors.TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    cmap = mcolors.LinearSegmentedColormap.from_list("div", gr.DIVERGENTE[::-1])
    for k, (ax, sname, M) in enumerate(zip(axs, subs, Ms)):
        n = int(season[season["subconjunto"] == sname]["n_origenes"].iloc[0])
        _heat(ax, M, [gr.ESTILO[m][0] for m in models], [gr.TRAMOS_ETQ[t] for t in BANDS], gr, fmt="{:+.2f}",
              cmap=cmap, norm=norm)
        ax.set_title(f"{labels[sname]}\n{n} origins", pad=8, fontsize=7.5)
        ax.set_xlabel("Lead-time band (h)")
        gr.letra(ax, "abc"[k])
    W.guardar(fig, "Fig27_seasonal_skill", season,
              "Skill vs the month-hour climatology (1 − MAE/MAE_clim) of every operational model by season of the "
              "forecast origin and lead-time band, on the daily origins of 2025. Blue: better than climatology; red: "
              "worse. Descriptive: intervals are in steps/14_robustness/habilidad_por_estacion.csv.")


def fig28_seeds(W, gr, sm: pd.DataFrame, gap: float) -> None:
    import matplotlib.pyplot as plt
    g = sm[sm["tramo"] == "global"]
    models = [m for m in gr.ESTILO if m in set(g["modelo"])]
    fig, (a, b) = plt.subplots(1, 2, figsize=(gr.ANCHO2, 70 * gr.MM), width_ratios=[1, 1.2],
                               gridspec_kw={"wspace": 0.6})
    for i, m in enumerate(models[::-1]):
        lab, col, mk, _ = gr.ESTILO[m]
        s = g[g["modelo"] == m]
        a.plot([s["MAE"].min(), s["MAE"].max()], [i, i], color=col, lw=2.2, alpha=0.35, solid_capstyle="round")
        main = s[s["semilla"] == 42]
        other = s[s["semilla"] != 42]
        a.scatter(other["MAE"], [i] * len(other), s=16, facecolor="white", edgecolor=col, zorder=3)
        a.scatter(main["MAE"], [i] * len(main), s=22, color=col, marker=mk or "o", zorder=4)
    lg = g[g["modelo"] == "LightGBM|W1|D1|anom|P2|C0"]["MAE"]
    if len(lg):
        a.axvline(float(lg.iloc[0]), color=gr.ESTILO["LightGBM|W1|D1|anom|P2|C0"][1], lw=0.8, ls="--")
    a.set_yticks(range(len(models)))
    a.set_yticklabels([gr.ESTILO[m][0] for m in models[::-1]], fontsize=6.3)
    a.set_xlabel("Global test MAE 2025 (°C)")
    a.set_title("Test MAE by random seed", pad=8)
    a.grid(axis="y", visible=False)
    gr.letra(a, "a")
    seeded = sm.groupby("modelo")["semilla"].nunique()
    seeded = [m for m in models if seeded.get(m, 0) > 1]
    for m in seeded:
        lab, col, mk, ls = gr.ESTILO[m]
        s = sm[sm["modelo"] == m].groupby("tramo")["MAE"].agg(["min", "max"]).reindex(BANDS)
        x = np.arange(len(BANDS))
        b.fill_between(x, s["min"], s["max"], color=col, alpha=0.25, lw=0)
        b.plot(x, s["min"], color=col, lw=0.6)
        b.plot(x, s["max"], color=col, lw=0.6, label=f"{lab} (seed range)")
    lb = sm[sm["modelo"] == "LightGBM|W1|D1|anom|P2|C0"].set_index("tramo")["MAE"].reindex(BANDS)
    b.plot(range(len(BANDS)), lb, color=gr.ESTILO["LightGBM|W1|D1|anom|P2|C0"][1], lw=1.4, marker="o", ms=3,
           label="LightGBM (no subsampling: one run)")
    b.set_xticks(range(len(BANDS)))
    b.set_xticklabels([gr.TRAMOS_ETQ[t] for t in BANDS], fontsize=6.3, rotation=40, ha="right", rotation_mode="anchor")
    b.set_xlabel("Lead-time band (h)")
    b.set_ylabel("Test MAE 2025 (°C)")
    b.set_title("Seed range by lead-time band", pad=8)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), fontsize=6, ncol=2)
    gr.letra(b, "b")
    W.guardar(fig, "Fig28_seed_variability", sm,
              "Sensitivity to the random seed, 12 test windows of 2025. (a) Global MAE per seed: filled marker = seed 42 "
              f"(main run), open = extra seeds; dashed line = LightGBM. For reference, the main LightGBM − TFT gap is "
              f"{gap:+.3f} °C. LightGBM and XGBoost are configured without row or feature subsampling, so the seed does "
              "not enter their fit (seeds 42 and 43 gave identical predictions on a training subset, stage 14). (b) Range "
              "across seeds by lead-time band.")

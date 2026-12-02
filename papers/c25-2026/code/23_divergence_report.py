# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 23 · Figures, answers DQ0-DQ5 and the report of the divergence extension.

Figures continue the numbering of stage 16 (main Fig11-Fig17, supplementary
FigS15-FigS18), use the same system (_figstyle.py: print size, black text, colour only
on data, layout checked: a figure with overlapping text fails its FIG check) and are
drawn from stages 18-22 only. Examples of pairs are the most similar pairs of the window
(chosen by D_W), never pairs chosen for their later separation, and every example
figure is accompanied by the result for all pairs (Fig12, Fig14).

Answers (divergence_answers.yaml, DIVERGENCE_REPORT.md) state what each result is
(descriptive, model-based reference, descriptive forecast comparison), the run mode
(a smoke run is verification only and says so), and the limitations.
"""

from __future__ import annotations

import traceback

import _common as C
import _figstyle as FS
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _stage import run_stage
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

RESULTS_VERSION = 6
S = C.STEPS
VAR_LABEL = {"R1_stable_levels": "R1 stable levels", "R2_continued_trends": "R2 continued trends"}
VAR_COL = {"R1_stable_levels": FS.CAT[0], "R2_continued_trends": FS.CAT[1]}
ORIGIN_COL = {"2021-12": FS.NEUTRAL, "2022-12": FS.CAT[0], "2023-12": FS.CAT[1], "2024-12": FS.CAT[2]}
SCEN_LABEL = {"S00_primary": "Primary design", "S01_origin_2021": "Origin Dec 2021 (window with 2020)",
              "S02_window_12m": "12-month window", "S03_window_36m": "36-month window",
              "S04_shape_similarity": "Shape similarity", "S05_quintile": "Lowest 20 % of pairs",
              "S06_nearest_neighbour": "Nearest neighbours", "S07_counts": "Counts instead of rates",
              "S08_missing_imputed": "Inferred zeros imputed", "S09_with_residual_types": "Retired types included",
              "S10_psych_phys_only": "Psychological + physical only"}
METHOD_ORDER = ["ridge", "lasso", "random_forest", "xgboost", "lightgbm", "seasonal_naive", "last_12m_mean", "last_value",
                "stable_distance", "reference_R1_expectation", "reference_R2_expectation"]
MLABEL = {**FS.METHOD, "last_12m_mean": "12-month mean", "last_value": "Last value", "stable_distance": "Stable distance",
          "reference_R1_expectation": "R1 expectation", "reference_R2_expectation": "R2 expectation"}


SHORT = {"Last month - 12-month mean": "Last month vs 12-m mean", "Month t-1 - 12-month mean": "t\u22121 vs 12-m mean",
         "Month t-2 - 12-month mean": "t\u22122 vs 12-m mean", "3-month mean - 12-month mean": "3-m vs 12-m mean",
         "12-month slope": "12-month slope", "Same month last year - 12-month mean": "Seasonal lag vs 12-m mean",
         "Target month (sine)": "Month (sine)", "Target month (cosine)": "Month (cosine)", "Horizon": "Horizon",
         "Last 12-month mean gap": "Gap of 12-month means"}


def olab(o: str) -> str:
    return pd.Timestamp(o + "-01").strftime("Dec %Y")


def entry(fig, name, caption, dq, data, role="main"):
    return {"fig": fig, "name": name, "caption": caption, "rq": dq, "data": data, "role": role}


def mode_note() -> str:
    return " SMOKE RUN: verification only, not results." if C.MODE == "smoke" else ""


# ============================================================================ figures
def trajectories(origin: str, number: str, role: str):
    dv = C.DIVERGENCE
    k = int(dv["figures"]["examples_per_origin"])
    se = pd.read_parquet(S / "18_trajectory_panel/series.parquet")
    pairs = pd.read_csv(S / "19_similarity_divergence/pairs_all.csv")
    tab = pairs[pairs["origin"] == origin].sort_values("D_W").head(k)
    w, p = int(dv["design"]["window_months"]), int(dv["design"]["post_months"])
    T = pd.Timestamp(origin + "-01")
    t0, t1 = T - pd.DateOffset(months=w - 1), T + pd.DateOffset(months=p)
    fig, axes = FS.subplots(2, 4, height=4.3, sharex=True)
    for ax, r in zip(axes.ravel(), tab.itertuples()):
        for dep, col in ((r.a, FS.CAT[0]), (r.b, FS.CAT[1])):
            d = se[(se["REGION"] == dep) & (se["DATE"] >= t0) & (se["DATE"] <= t1)]
            ax.plot(d["DATE"], d["rate"], color=col, lw=1.0, label=FS.dept(dep))
        ax.axvspan(T + pd.DateOffset(days=15), t1 + pd.DateOffset(days=15), color="#f1f0ed", lw=0, zorder=0)
        ax.set_title(f"D: {r.D_W:.2f} → {r.D_P:.2f}", loc="left", fontsize=7, fontweight="normal")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.13), ncol=1, fontsize=6.3, handlelength=1.0, borderaxespad=0)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.margins(y=0.08)
        ax.grid(axis="x", visible=False)
        ax.set_xticks([t0, T, t1], [t0.strftime("%b %y"), T.strftime("%b %y"), t1.strftime("%b %y")], fontsize=6.3)
    for ax in axes[:, 0]:
        ax.set_ylabel("Cases per 100,000")
    cap = (f"Fig. {number}. The {k} most similar pairs of departments in the 24 months up to {olab(origin)} (chosen by the "
           f"window distance D_W only, not by their later separation), monthly registered cases per 100,000 inhabitants; "
           f"shaded: the following 12 months. Panel title: distance D (root mean square of the monthly log(1 + rate) gap) in "
           f"the window and after it; each panel has its own vertical scale (not starting at zero). All 300 pairs are in "
           f"Fig. 12 and Fig. 14.{mode_note()}")
    return entry(fig, f"Fig{number}_similar_pairs_{origin[:4]}", cap, "DQ1", tab, role)


def f11():
    return trajectories(C.DIVERGENCE["forecast"]["explain_origin"], "11", "main")


def f12():
    pairs = pd.read_csv(S / "19_similarity_divergence/pairs_all.csv")
    org = pd.read_csv(S / "19_similarity_divergence/origins.csv").set_index("origin")
    origins = list(dict.fromkeys(pairs["origin"]))
    fig, axes = FS.subplots(1, len(origins), height=2.8, sharex=True, sharey=True)
    lim = float(max(pairs["D_W"].max(), pairs["D_P"].max())) * 1.05
    for ax, o in zip(np.atleast_1d(axes), origins):
        t = pairs[pairs["origin"] == o]
        ax.plot([0, lim], [0, lim], color=FS.MUTED, lw=0.6, ls=(0, (3, 2)))
        ax.scatter(t.loc[~t["selected"], "D_W"], t.loc[~t["selected"], "D_P"], s=6, color=FS.CAT[0], alpha=0.55,
                   linewidths=0, label="Other pairs")
        ax.scatter(t.loc[t["selected"], "D_W"], t.loc[t["selected"], "D_P"], s=10, color=FS.CAT[1], linewidths=0,
                   label="30 most similar")
        ax.set_xlim(-0.04 * lim, lim)            # keeps the first x and y tick labels apart at the corner
        ax.set_ylim(-0.04 * lim, lim)
        ax.set_aspect("equal")
        ax.set_xlabel("Distance in the window, D_W")
        FS.title(ax, "abcd"[origins.index(o)], f"{olab(o)} (ρ = {org.loc[o, 'spearman_DW_DP']:.2f})")
    np.atleast_1d(axes)[0].set_ylabel("Distance in the next 12 months, D_P")
    fig.legend(*np.atleast_1d(axes)[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, markerscale=1.5)
    cap = ("Fig. 12. Distance between every pair of departments in the 24-month window (x) and in the following 12 months "
           "(y), for the three origins; dashed: no change. Orange: the 30 most similar pairs of each window. ρ: Spearman "
           "correlation of the 300 distances (persistence of the ranking). Distances are root mean squares of the monthly "
           f"gap in log(1 + rate per 100,000); 0.10 means one rate is about 10 % higher than the other.{mode_note()}")
    return entry(fig, "Fig12_similarity_vs_distance", cap, "DQ1", pairs)


def f13():
    rs = pd.read_csv(S / "20_divergence_reference/reference_summary.csv")
    rs = rs[rs["role"] == "primary"]
    dr = pd.read_csv(S / "20_divergence_reference/reference_draws.csv")
    origins = list(dict.fromkeys(rs["origin"]))
    fig, ax = FS.subplots(width=FS.HALF + 1.6, height=3.0)
    ylabs, y = [], 0
    for o in origins[::-1]:
        for v in ["R2_continued_trends", "R1_stable_levels"]:
            r = rs[(rs["origin"] == o) & (rs["variant"] == v)].iloc[0]
            d = dr[(dr["origin"] == o) & (dr["variant"] == v)]["mean_dD_selected"].to_numpy()
            parts = ax.violinplot([d], positions=[y], vert=False, widths=0.75, showextrema=False)
            for b in parts["bodies"]:
                b.set_facecolor(VAR_COL[v])
                b.set_alpha(0.35)
                b.set_edgecolor("none")
            ax.hlines(y, r["reference_q025"], r["reference_q975"], color=VAR_COL[v], lw=1.6)
            ax.scatter([r["observed_mean_dD"]], [y], marker="D", s=18, color=FS.INK, zorder=4, linewidths=0)
            ylabs.append(f"{olab(o)}, {VAR_LABEL[v]}")
            y += 1
        y += 0.5
    pos = [i + 0.5 * (i // 2) for i in range(len(ylabs))]
    ax.set_yticks(pos, ylabs)
    ax.axvline(0, color=FS.MUTED, lw=0.6)
    ax.set_xlabel("Mean change of distance of the 30 most similar pairs (dD)")
    ax.grid(axis="y", visible=False)
    handles = [Line2D([], [], marker="D", ls="", color=FS.INK, ms=4, label="Observed"),
               Line2D([], [], color=FS.CAT[0], lw=1.6, label="R1 reference, 95 % range"),
               Line2D([], [], color=FS.CAT[1], lw=1.6, label="R2 reference, 95 % range")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    cap = ("Fig. 13. Observed mean change of distance of the 30 most similar pairs (black) against the change produced by "
           "selection and noise alone in simulations without structural change, with the selection repeated in every "
           "replicate: R1, every department keeps its window level; R2, every department's window trend continues. "
           "Simulated residuals are resampled in 3-month blocks for all departments at once. A model-based comparison under "
           f"these assumptions, not a p-value; origins overlap and are not combined.{mode_note()}")
    return entry(fig, "Fig13_reference_comparison", cap, "DQ2", rs)


def f14():
    pairs = pd.read_csv(S / "19_similarity_divergence/pairs_all.csv")
    rp = pd.read_csv(S / "20_divergence_reference/reference_pairs.csv")
    origins = list(dict.fromkeys(pairs["origin"]))
    fig, axes = FS.subplots(1, len(origins), height=2.6, sharex=True, sharey=True)
    bins = np.linspace(pairs["dD"].min(), pairs["dD"].max(), 31)
    for ax, o in zip(np.atleast_1d(axes), origins):
        t = pairs[pairs["origin"] == o]
        ax.hist(t["dD"], bins=bins, color=FS.CAT[0], alpha=0.55, lw=0, label="All 300 pairs")
        ax.hist(t.loc[t["selected"], "dD"], bins=bins, color=FS.CAT[1], lw=0, label="30 most similar")
        q = rp[(rp["origin"] == o) & (rp["variant"] == "R1_stable_levels")]["ref_q95_selected"].iloc[0]
        ax.axvline(q, color=FS.INK, lw=0.8, ls=(0, (3, 2)))
        ax.axvline(0, color=FS.MUTED, lw=0.6)
        n_ex = int(rp[(rp["origin"] == o) & (rp["variant"] == "R1_stable_levels")]["exceeds_q95"].sum())
        FS.title(ax, "abcd"[origins.index(o)], f"{olab(o)}: {n_ex} above R1 q95")
        ax.set_xlabel("Change of distance dD")
        span = bins[-1] - bins[0]
        ax.set_xlim(bins[0] - 0.06 * span, bins[-1] + 0.06 * span)
        ax.grid(axis="x", visible=False)
    np.atleast_1d(axes)[0].set_ylabel("Pairs")
    fig.legend(*np.atleast_1d(axes)[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    cap = ("Fig. 14. Distribution of the change of distance dD = D_P - D_W for all 300 pairs and for the 30 most similar "
           "pairs of each window. Dashed: 95th percentile of dD among simulated selected pairs under R1 (stable levels); "
           "the count of selected pairs above it is descriptive (pairs share departments, so the flags are not "
           f"independent).{mode_note()}")
    return entry(fig, "Fig14_distance_change", cap, "DQ1", pairs)


def f15():
    mm = pd.read_csv(S / "21_divergence_forecast/monthly_metrics.csv")
    sm = pd.read_csv(S / "21_divergence_forecast/separation_metrics.csv")
    origins = list(dict.fromkeys(mm["origin"]))
    sel = sm[(sm["protocol"] == "MS") & (sm["pairs"] == "selected")]
    fig, axes = FS.subplots(1, 3, height=3.4, sharey=True, gridspec_kw={"width_ratios": [1, 1, 1]})
    meths = [m for m in METHOD_ORDER if m in set(sm["method"])]
    ypos = {m: i for i, m in enumerate(meths[::-1])}
    for ax, data, val, ttl, letter in (
            (axes[0], mm[mm["protocol"] == "MS"], "mae_y", "Monthly series", "a"),
            (axes[1], sel[sel["estimator"].isin(["rms_of_point_forecasts", "direct"])], "mae_DP",
             "Separation (protocol)", "b"),
            (axes[2], sel[~sel["estimator"].eq("rms_of_point_forecasts")], "mae_DP",
             "Separation (A1)", "c")):
        for j, o in enumerate(origins):
            d = data[data["origin"] == o]
            ys = [ypos[m] + (j - 1) * 0.22 for m in d["method"]]
            ax.scatter(d[val], ys, color=ORIGIN_COL[o], s=14, linewidths=0, zorder=3, label=olab(o))
        n_learn = 5
        ax.axhspan(len(meths) - n_learn - 0.5, len(meths) - 0.5, color="#f4f3f0", lw=0, zorder=0)
        ax.set_xlabel("MAE of y" if val == "mae_y" else "MAE of D_P, 30 pairs")
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, None)
        FS.title(ax, letter, ttl)
    axes[0].set_yticks(range(len(meths)), [MLABEL.get(m, m) for m in meths[::-1]])
    axes[0].set_ylim(-0.6, len(meths) - 0.4)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    cap = ("Fig. 15. Forecasts issued at each origin for the next 12 months (MS) by learners refitted at that origin "
           "(shaded rows) and by reference rules. (a) Mean absolute error of y = log(1 + monthly rate per 100,000) over "
           "25 departments x 12 months. (b) Error of the predicted separation D_P of the 30 most similar pairs with the "
           "protocol estimator (root mean square of the gap between two point forecasts) and the direct separation "
           "references (stable distance D_P = D_W; R1 and R2 expectations). (c) The same with the predictive mean of D_P "
           "(point forecasts plus the method's calibration errors, amendment A1, added after the first results). Three "
           f"overlapping origins: descriptive comparison.{mode_note()}")
    return entry(fig, "Fig15_forecast_comparison", cap, "DQ3", sel)


def f16():
    se = pd.read_csv(S / "22_divergence_sensitivity/sensitivity.csv")
    origins = sorted(se["origin"].unique())
    scen = [s for s in SCEN_LABEL if s in set(se["scenario"])]
    fig, axes = FS.subplots(1, len(origins), height=4.0, sharey=True)
    for ax, o in zip(np.atleast_1d(axes), origins):
        for i, s in enumerate(scen[::-1]):
            for k, v in enumerate(["R1_stable_levels", "R2_continued_trends"]):
                r = se[(se["scenario"] == s) & (se["origin"] == o) & (se["variant"] == v)]
                if r.empty:
                    continue
                r = r.iloc[0]
                yy = i + (0.17 if k == 0 else -0.17)
                ax.hlines(yy, r["reference_q025"] - r["reference_mean"], r["reference_q975"] - r["reference_mean"],
                          color=VAR_COL[v], lw=1.4, alpha=0.6)
                ax.scatter([r["excess"]], [yy], color=VAR_COL[v], s=12, zorder=3, linewidths=0)
        ax.axvline(0, color=FS.MUTED, lw=0.6)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.margins(x=0.1)
        ax.grid(axis="y", visible=False)
        FS.title(ax, None, olab(o))
    fig.supxlabel("Point: observed excess; segment: centred reference range (not a confidence interval)", fontsize=7.0)
    np.atleast_1d(axes)[0].set_yticks(range(len(scen)), [SCEN_LABEL[s] for s in scen[::-1]])
    np.atleast_1d(axes)[0].set_ylim(-0.6, len(scen) - 0.4)
    handles = [Line2D([], [], marker="o", color=VAR_COL[v], lw=1.4, ms=3.5, label=f"{VAR_LABEL[v]}") for v in VAR_COL]
    fig.legend(handles=handles, loc="outside upper center", ncol=2)
    cap = ("Fig. 16. Sensitivity of the comparison with the references: observed minus reference mean change of distance "
           "of the selected pairs (points) and the 95 % reference range centred at zero (segments), when one "
           "analysis choice is changed. A point right of its segment means more separation than selection, noise and the "
           "stated levels or trends produce. The December 2021 origin uses a window that contains 2020; the 36-month "
           f"window is run for the 2023 and 2024 origins only.{mode_note()}")
    return entry(fig, "Fig16_sensitivity", cap, "DQ4", se)


def f17():
    cov = pd.read_csv(S / "21_divergence_forecast/interval_coverage.csv")
    shf = pd.read_csv(S / "21_divergence_forecast/shap_features.csv").sort_values("mean_abs")
    shp = pd.read_csv(S / "21_divergence_forecast/shap_pairs.csv")
    fig = FS.figure(height=5.2)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.2])
    a, b, c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    cs = cov[cov["pairs"] == "selected"]
    meths = [m for m in METHOD_ORDER if m in set(cs["method"])]
    for j, o in enumerate(sorted(cs["origin"].unique())):
        d = cs[cs["origin"] == o].set_index("method").reindex(meths)
        a.scatter(100 * d["coverage"], np.arange(len(meths))[::-1] + (j - 1) * 0.22, color=ORIGIN_COL[o], s=12,
                  linewidths=0, label=olab(o))
    lvl = 100 * float(cov["level"].iloc[0])
    a.axvline(lvl, color=FS.INK, lw=0.8, ls=(0, (3, 2)))
    a.set_yticks(range(len(meths)), [MLABEL.get(m, m) for m in meths[::-1]])
    a.set_xlim(0, 100)
    a.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    a.set_xlabel(f"Coverage of {lvl:.0f} % intervals of D_P")
    a.grid(axis="y", visible=False)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, columnspacing=0.8)
    FS.title(a, "a", "Interval coverage")
    if len(shf):
        y = np.arange(len(shf))
        if float(shf["mean_abs"].max()) > 1e-12:
            b.barh(y, shf["mean_abs"], color=FS.CAT[0], height=0.6)
            b.set_yticks(y, [SHORT.get(v, v) for v in shf["label"]])
            b.set_xlabel("Mean |attribution|")
            b.xaxis.set_major_locator(MaxNLocator(3))
            b.grid(axis="y", visible=False)
        else:
            b.set_axis_off()
            b.text(0.5, 0.5, "All fitted feature attributions are zero.\nThe model correction is constant.",
                   ha="center", va="center", transform=b.transAxes, fontsize=8)
        FS.title(b, "b", f"Inputs ({FS.method(shf['method'].iloc[0])})")
        g = shp.groupby("component")["value"].apply(lambda v: np.abs(v).mean()).sort_values()
        g = g[g > 1e-12]
        yc = np.arange(len(g))
        c.barh(yc, g.to_numpy(), color=FS.CAT[1], height=0.6)
        if len(g) == 1:
            c.set_ylim(-1.5, 1.5)  # a single surviving contribution should not fill the entire panel
        c.set_yticks(yc, [SHORT.get(v, v) for v in g.index])
        c.set_xlabel("Mean |contribution| to the predicted mean gap (log1p units)")
        c.xaxis.set_major_locator(MaxNLocator(5))
        c.grid(axis="y", visible=False)
        FS.title(c, "c", "Predicted gap of selected pairs")
    cap = ("Fig. 17. (a) Coverage of the 90 % intervals of the separation D_P of the 30 most similar pairs, from joint draws "
           "of each method's errors from the independent calibration year (the 12 months before the origin, all "
           "departments together; model fitted through the origin minus 12 months), around point paths of the model "
           "refitted through the origin (A3); "
           "these are exploratory predictive ranges, without a coverage guarantee. (b) Mean "
           "absolute attribution of each input to the 12-month forecasts of the learner chosen by the inner validation at "
           "December 2024 (TreeSHAP or exact linear attribution; inputs relative to the department's mean of the last 12 "
           "months, 'seasonal lag' = same month one year earlier). (c) Mean absolute contribution of each component to the "
           "predicted mean gap of the selected pairs (gap of the last 12-month means plus the difference of the two "
           "departments' attributions). Attributions describe what the model uses; they are not causes of violence."
           + mode_note())
    cap += " Zero contributions are omitted from panel (c) but retained in the exported attribution table."
    return entry(fig, "Fig17_intervals_attribution", cap, "DQ3, DQ5", cov)


def s15():
    o = [x for x in C.DIVERGENCE["design"]["origins"] if x != C.DIVERGENCE["forecast"]["explain_origin"]]
    return trajectories(o[0], "S15", "supplementary")


def s16():
    o = [x for x in C.DIVERGENCE["design"]["origins"] if x != C.DIVERGENCE["forecast"]["explain_origin"]]
    return trajectories(o[1], "S16", "supplementary")


def s17():
    lo = pd.read_csv(S / "22_divergence_sensitivity/leave_one_out.csv")
    rs = pd.read_csv(S / "20_divergence_reference/reference_summary.csv")
    rs = rs[(rs["role"] == "primary") & (rs["variant"] == "R1_stable_levels")].set_index("origin")
    l1 = lo[lo["variant"] == "R1_stable_levels"]
    origins = sorted(l1["origin"].unique())
    fig, ax = FS.subplots(width=FS.HALF + 1.6, height=2.4)
    for i, o in enumerate(origins[::-1]):
        d = l1[l1["origin"] == o]
        ax.scatter(d["observed_mean_dD"], np.full(len(d), i), s=10, color=FS.CAT[0], alpha=0.7, linewidths=0)
        ax.scatter([rs.loc[o, "observed_mean_dD"]], [i], marker="D", s=20, color=FS.INK, zorder=4, linewidths=0)
        ax.hlines(i, rs.loc[o, "reference_q025"], rs.loc[o, "reference_q975"], color=FS.CAT[1], lw=1.4)
    ax.set_yticks(range(len(origins)), [olab(o) for o in origins[::-1]])
    ax.set_ylim(-0.6, len(origins) - 0.4)
    ax.axvline(0, color=FS.MUTED, lw=0.6)
    ax.set_xlabel("Mean dD of the selected pairs")
    ax.grid(axis="y", visible=False)
    handles = [Line2D([], [], marker="o", ls="", color=FS.CAT[0], ms=3.5, label="One department removed"),
               Line2D([], [], marker="D", ls="", color=FS.INK, ms=4, label="All departments"),
               Line2D([], [], color=FS.CAT[1], lw=1.4, label="R1 reference, 95 % range")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2)
    cap = ("Fig. S17. Leave-one-department-out: mean change of distance of the selected pairs when each department is "
           f"removed in turn (276 pairs, 28 selected), against the full result and the full-sample R1 reference range. "
           f"This line is not the reference recalculated for each omission; those ranges are in leave_one_out.csv.{mode_note()}")
    return entry(fig, "FigS17_leave_one_out", cap, "DQ4", lo, "supplementary")


def s18():
    ty = pd.read_csv(S / "22_divergence_sensitivity/types.csv")
    tr = ty[ty["origin"].notna()] if "origin" in ty else ty.iloc[0:0]
    if tr.empty:
        raise RuntimeError("no type has enough cases for trajectories")
    types = list(dict.fromkeys(tr["type"]))
    fig, axes = FS.subplots(1, len(types), height=2.6, sharey=True)
    for ax, t in zip(np.atleast_1d(axes), types):
        d = tr[tr["type"] == t]
        origins = sorted(d["origin"].unique())
        for i, o in enumerate(origins[::-1]):
            for k, v in enumerate(["R1_stable_levels", "R2_continued_trends"]):
                r = d[(d["origin"] == o) & (d["variant"] == v)]
                if r.empty:
                    continue
                r = r.iloc[0]
                yy = i + (0.15 if k == 0 else -0.15)
                ax.hlines(yy, r["reference_q025"], r["reference_q975"], color=VAR_COL[v], lw=1.4, alpha=0.7)
                ax.scatter([r["observed_mean_dD"]], [yy], marker="D", s=12, color=FS.INK, zorder=3, linewidths=0)
        ax.axvline(0, color=FS.MUTED, lw=0.6)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.set_xlabel("Mean dD, selected pairs")
        ax.grid(axis="y", visible=False)
        FS.title(ax, None, FS.wrap(FS.mtype(t), 22))
        ax.set_yticks(range(len(origins)), [olab(o) for o in origins[::-1]])
    handles = [Line2D([], [], marker="D", ls="", color=FS.INK, ms=4, label="Observed")] + \
              [Line2D([], [], color=VAR_COL[v], lw=1.4, label=f"{VAR_LABEL[v]}, 95 % range") for v in VAR_COL]
    fig.legend(handles=handles, loc="outside lower center", ncol=3)
    sparse = ty[ty["aggregation"] == "annual description"]["type"].map(FS.mtype).str.lower().tolist()
    cap = ("Fig. S18. Types analysed separately with the primary design (monthly series where the median department-month "
           "count in 2021-2025 is at least 10). Too sparse for trajectories and described annually only: "
           f"{', '.join(sparse) or 'none'} (types_annual.csv).{mode_note()}")
    return entry(fig, "FigS18_types", cap, "DQ4", ty, "supplementary")


FIGURES = [f11, f12, f13, f14, f15, f16, f17, s15, s16, s17, s18]


# ============================================================================ answers
def answers() -> tuple[dict, str]:
    dv = C.DIVERGENCE
    org = pd.read_csv(S / "19_similarity_divergence/origins.csv")
    rs = pd.read_csv(S / "20_divergence_reference/reference_summary.csv")
    rsp = rs[rs["role"] == "primary"]
    sm = pd.read_csv(S / "21_divergence_forecast/separation_metrics.csv")
    mm = pd.read_csv(S / "21_divergence_forecast/monthly_metrics.csv")
    hp = pd.read_csv(S / "21_divergence_forecast/hyperparameters.csv")
    cov = pd.read_csv(S / "21_divergence_forecast/interval_coverage.csv")
    shf = pd.read_csv(S / "21_divergence_forecast/shap_features.csv")
    se = pd.read_csv(S / "22_divergence_sensitivity/sensitivity.csv")
    lo = pd.read_csv(S / "22_divergence_sensitivity/leave_one_out.csv")
    ty = pd.read_csv(S / "22_divergence_sensitivity/types.csv")
    audit = C.read_yaml(S / "18_trajectory_panel/audit.yaml") if hasattr(C, "read_yaml") else {}
    learners = list(dv["forecast"]["models"])
    chosen = hp.loc[hp.groupby("origin")["inner_val_mae_y"].idxmin()].set_index("origin")["method"]

    dq1 = [f"{olab(r.origin)}: the 30 most similar pairs moved from D_W {r.mean_DW_selected:.3f} to D_P "
           f"{r.mean_DP_selected:.3f} (mean dD {r.mean_dD_selected:+.3f}; {100 * r.share_selected_dD_positive:.0f} % of them "
           f"increased); all 300 pairs: mean dD {r.mean_dD_all:+.3f}; Spearman D_W-D_P {r.spearman_DW_DP:.2f}"
           for r in org.itertuples()]
    dq2 = [f"{olab(r.origin)}, {VAR_LABEL[r.variant]}: observed {r.observed_mean_dD:+.3f}, reference mean "
           f"{r.reference_mean:+.3f} (95 % {r.reference_q025:+.3f} to {r.reference_q975:+.3f}), share of replicates >= "
           f"observed {r.share_ge_observed:.3f}: {r.verdict}" for r in rsp.itertuples()]
    n_above_r1 = int(((rsp["variant"] == "R1_stable_levels") & (rsp["verdict"] == "above reference")).sum())
    n_above_r2 = int(((rsp["variant"] == "R2_continued_trends") & (rsp["verdict"] == "above reference")).sum())
    n_or = rsp["origin"].nunique()

    def sep_line(o: str, est: str) -> str:
        d = sm[(sm["origin"] == o) & (sm["protocol"] == "MS") & (sm["pairs"] == "selected")]
        if est == "protocol":
            d = d[d["estimator"].isin(["rms_of_point_forecasts", "direct"])]
        else:
            d = d[d["estimator"] != "rms_of_point_forecasts"]
        d = d.set_index("method")["mae_DP"]
        ch = chosen.get(o)
        best_ref = d.drop(index=[m for m in learners if m in d.index]).idxmin()
        return (f"{olab(o)} ({'protocol estimator' if est == 'protocol' else 'predictive mean, A1'}): learner chosen by "
                f"the inner validation {FS.method(ch)} {d.get(ch, np.nan):.3f}, best learner {d[learners].min():.3f}, "
                f"best reference {MLABEL.get(best_ref, best_ref)} {d[best_ref]:.3f}, stable distance "
                f"{d.get('stable_distance', np.nan):.3f}")

    dq3 = [sep_line(o, e) for o in org["origin"] for e in ("protocol", "A1")]
    wins = {}
    for est in ("protocol", "A1"):
        k = 0
        for o in org["origin"]:
            d = sm[(sm["origin"] == o) & (sm["protocol"] == "MS") & (sm["pairs"] == "selected")]
            d = d[d["estimator"].isin(["rms_of_point_forecasts", "direct"])] if est == "protocol" else \
                d[d["estimator"] != "rms_of_point_forecasts"]
            d = d.set_index("method")["mae_DP"]
            refs = d.drop(index=[m for m in learners if m in d.index])
            k += int(d.get(chosen.get(o), np.inf) < refs.min())
        wins[est] = k
    msm = mm[mm["protocol"] == "MS"]
    mon_wins = 0
    for o in org["origin"]:
        d = msm[msm["origin"] == o].set_index("method")["mae_y"]
        mon_wins += int(d.get(chosen.get(o), np.inf) < d.drop(index=learners).min())
    cv = cov[(cov["pairs"] == "selected") & cov["inner_validation_choice"]]
    a2m = pd.read_csv(S / "21_divergence_forecast/a2_sensitivity_monthly_metrics.csv")
    a2m = a2m[a2m["protocol"] == "MS"]
    a2_wins = sum(int(a2m[a2m["origin"] == o].set_index("method")["mae_y"].get(chosen.get(o), np.inf)
                      < a2m[a2m["origin"] == o].set_index("method")["mae_y"].drop(index=learners).min())
                  for o in org["origin"])
    sa = pd.read_csv(S / "21_divergence_forecast/selection_audit.csv")
    n_collapsed = int(sa["chosen_model_collapsed_to_12m_mean"].sum())
    same = se[se["scenario"] != "S00_primary"]
    prim = se[se["scenario"] == "S00_primary"].set_index(["origin", "variant"])["verdict"]
    agree = [prim.get((r.origin, r.variant)) == r.verdict for r in same.itertuples() if (r.origin, r.variant) in prim.index]
    loo_r1 = lo[lo["variant"] == "R1_stable_levels"].groupby("origin")["verdict"].apply(lambda v: (v == "above reference").mean())
    top = shf[shf["mean_abs"] > 1e-12].sort_values("mean_abs", ascending=False)["label"].head(3).tolist() if len(shf) else []

    status = "verification only (smoke run): numbers are not results" if C.MODE == "smoke" else "full run"
    A = {
        "revision": ("A3: selection in T-23..T-12 and calibration in T-11..T as in A2, final model refitted through T; "
                     "A2 (frozen T-12 fit) kept as sensitivity; retrospective evaluation"),
        "question_es": " ".join(dv["question_es"].split()),
        "question_en": " ".join(dv["question_en"].split()),
        "run_mode": C.MODE, "status": status,
        "DQ0": {"answer": "25 departmental monthly series 2018-2025 (Lima unified, Callao separate), rates per 100,000 "
                          "with the INEI total population; 2026 partial and unused; retired types absent from every "
                          "primary window; retrospective exercise (current population vintage only)",
                "evidence": "steps/18_trajectory_panel/audit.yaml"},
        "DQ1": {"type": "descriptive", "answer": dq1, "evidence": "steps/19_similarity_divergence/origins.csv"},
        "DQ2": {"type": "model-based reference comparison (assumptions R1, R2), not a p-value",
                "answer": dq2, "summary": f"above R1 at {n_above_r1} of {n_or} origins, above R2 at {n_above_r2} of {n_or}",
                "evidence": "steps/20_divergence_reference/reference_summary.csv"},
        "DQ3": {"type": "descriptive comparison over 3 overlapping origins",
                "answer": dq3,
                "summary": (f"the learner chosen before the evaluation beats every reference in separation at "
                            f"{wins['protocol']} of {n_or} origins with the protocol estimator and {wins['A1']} of {n_or} "
                            f"with the predictive mean (A1); in monthly accuracy (MS) at {mon_wins} of {n_or}; interval "
                            f"coverage of D_P for that learner {', '.join(f'{100 * c:.0f} %' for c in cv['coverage'])} "
                            f"(nominal {100 * float(cov['level'].iloc[0]):.0f} %); the chosen learner had no non-zero "
                            f"coefficient (12-month mean plus a constant) at {n_collapsed} of {n_or} origins; with the T-12 "
                            f"fit frozen (A2 sensitivity) it wins in monthly accuracy at {a2_wins} of {n_or}"),
                "evidence": "steps/21_divergence_forecast/separation_metrics.csv"},
        "DQ4": {"type": "sensitivity of DQ1-DQ2 only", "answer": (f"For descriptions and reference comparisons only, {100 * np.mean(agree):.0f} % of scenario rows keep the primary "
                                                  f"verdict; leave-one-out share above R1 per origin: "
                                                  + ", ".join(f"{olab(o)} {100 * v:.0f} %" for o, v in loo_r1.items())),
                "types": [f"{FS.mtype(r.type)}: {r.aggregation}" for r in ty.drop_duplicates("type").itertuples()],
                "evidence": "steps/22_divergence_sensitivity/sensitivity.csv"},
        "DQ5": {"type": "model attribution (not causes)",
                "answer": (f"largest mean attributions: {', '.join(top)}" if top else
                           "all fitted feature attributions are zero; the forecast is its past-12-month mean plus a constant correction"
                           if len(shf) else "not computed"),
                "evidence": "steps/21_divergence_forecast/shap_features.csv"},
        "limitations": [
            ("2023-2025 had been examined before the protocol (stages 03-17 and an exploratory diagnostic); no period is an "
             "unseen test; January-March 2026 is too short for 12-month divergence"),
            "only the current vintage of the INEI projections exists: retrospective, not real-time",
            ("three origins with overlapping windows and 25 departments: comparisons are descriptive; reference "
             "percentiles depend on the R1 / R2 assumptions"),
            "registered cases measure reports to the police, not violence; no cause is attributed to any difference",
            "amendment A1 (predictive-mean separation) was added after the first results and is labelled",
            ("amendments A2 and A3 separate selection (T-23..T-12) from calibration (T-11..T, errors of a model fitted "
             "through T-12); A3 (primary) refits the selected model through T for the forecasts of T+1..T+12, A2 "
             "(sensitivity) keeps the T-12 fit. Both were added after earlier results: they are not the original protocol"),
            ("intervals are exploratory block-bootstrap predictive ranges, not guaranteed calibrated intervals: only one "
             "12-month calibration path is available per origin; resampling blocks of horizons assumes transferable "
             "residual behaviour across horizons and years. Coverage and width are reported, including block lengths 1/3/6"),
            ("the full scenario sensitivity concerns DQ1-DQ2, not forecasting performance; predictive sensitivity here "
             "is restricted to interval block length. The share of agreeing scenarios is not a confidence probability"),
            "SHAP explains model predictions and signed mean gaps, not the nonlinear RMS divergence or its causes",
        ],
        "pending": [
            ("freeze the revised protocol before accessing genuinely unexamined data; January-March 2026 was already "
             "examined by stage 13, and any future evaluation must document the exact data availability and issue date"),
            "optional future research: count models for sparse types, if data support them; not required to close this analysis",
        ],
        "audit": audit.get("population", {}) if isinstance(audit, dict) else {},
    }
    md = [f"# Divergence of departmental trajectories: report ({status})", "",
          f"**Question.** {A['question_en']}", "", "## DQ0 Data", "", A["DQ0"]["answer"], "",
          "## DQ1 Similarity and distance (descriptive)", ""] + [f"- {x}" for x in dq1] + \
         ["", "## DQ2 Against selection and noise (model-based references)", ""] + [f"- {x}" for x in dq2] + \
         ["", f"Summary: {A['DQ2']['summary']}.", "", "## DQ3 Anticipating the separation (descriptive)", ""] + \
         [f"- {x}" for x in dq3] + ["", f"Summary: {A['DQ3']['summary']}.", "", "## DQ4 Sensitivity of descriptions and reference comparisons", "",
                                    A["DQ4"]["answer"], ""] + [f"- {x}" for x in A["DQ4"]["types"]] + \
         ["", "## DQ5 Attribution (not causes)", "", A["DQ5"]["answer"], "", "## Limitations", ""] + \
         [f"- {x}" for x in A["limitations"]] + ["", "## Pending", ""] + [f"- {x}" for x in A["pending"]]
    return A, "\n".join(md) + "\n"


def main(ctx) -> None:
    out = ctx.out / "figures"
    for old in out.glob("Fig*"):
        old.unlink()
    rows, texts, sheet = [], [], []
    for i, fn in enumerate(FIGURES, 1):
        with ctx.step(fn.__name__):
            try:
                e = fn()
                fig = e["fig"]
                FS.freeze(fig)
                FS.typeset_figure(fig)
                e["caption"] = FS.typeset(e["caption"])
                issues = FS.layout_issues(fig)
                texts += [{"figure": e["name"], "text": t} for t in FS.figure_texts(fig)]
                paths = FS.save(fig, out, e["name"], e["data"])
                for pth in paths:
                    ctx.register(pth, f"{e['name']}: {pth.suffix[1:]}")
                rows.append({"figure": e["name"], "role": e["role"], "rq": e["rq"], "caption": e["caption"],
                             "layout_issues": "; ".join(issues),
                             "files": ";".join(str(pth.relative_to(C.OUTPUTS)).replace("\\", "/") for pth in paths)})
                sheet.append({"png": paths[0], "caption": e["caption"]})
                ctx.check(f"FIG-D{i:02d}", f"{e['name']} drawn with no overlapping or misplaced text", not issues,
                          "; ".join(issues) or "layout checked")
            except Exception as exc:  # noqa: BLE001 - one figure must not hide the others
                plt.close("all")
                ctx.log.error(traceback.format_exc())
                ctx.check(f"FIG-D{i:02d}", f"{fn.__name__} drawn", False, f"{type(exc).__name__}: {exc}")
    ctx.save_table(pd.DataFrame(rows), "figure_index.csv", "extension figures: role, caption, question, layout check, files")
    ctx.save_yaml({r["figure"]: r["caption"] for r in rows}, "captions.yaml", "captions of the extension figures")
    ctx.save_table(pd.DataFrame(texts), "figure_text.csv", "every string drawn in the extension figures (spelling review)")
    if sheet:
        ctx.register(FS.review_sheet(sheet, ctx.out / "figures_with_captions.pdf"),
                     "extension figures with captions, one A4 page each")
    with ctx.step("answers"):
        A, md = answers()
        ctx.save_yaml(A, "divergence_answers.yaml", "answers DQ0-DQ5 with type of evidence, limitations and pending work")
        p = ctx.out / "DIVERGENCE_REPORT.md"
        p.write_text(md, encoding="utf-8")
        ctx.register(p, "report of the divergence extension")
        C.RAG.mkdir(parents=True, exist_ok=True)
        (C.RAG / "divergence").mkdir(exist_ok=True)
        C.write_yaml(A, C.RAG / "divergence" / "divergence_answers.yaml")
        (C.RAG / "divergence" / "DIVERGENCE_REPORT.md").write_text(md, encoding="utf-8")
    ctx.result("figures", len(rows), "figures", "extension figures drawn", "steps/23_divergence_report/figure_index.csv")
    ctx.result("run_mode", C.MODE, "", "smoke = verification only", "steps/23_divergence_report/divergence_answers.yaml")


if __name__ == "__main__":
    raise SystemExit(run_stage("23_divergence_report", main, RESULTS_VERSION))

# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 30 · Figures, answers FQ0-FQ6 and the report of the forecasting-system extension.

Figures continue the numbering of stages 16 and 23 (main Fig18-Fig21, supplementary
FigS19-FigS21) with the same figure system (_figstyle.py: print size, black text, colour
only on data, layout checked: a figure with overlapping text fails its FIG check). They
are drawn from stages 24-28 only. Answers (fsys_answers.yaml, FORECAST_SYSTEM_REPORT.md,
copied to outputs/rag/forecast_system/) state the kind of evidence, the run mode (a smoke
run is verification only) and the limitations.
"""

from __future__ import annotations

import json
import traceback

import _common as C
import _figstyle as FS
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from _stage import run_stage
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

RESULTS_VERSION = 3
S = C.STEPS
MLAB = {"seasonal_naive": "Seasonal naive", "mean_12m": "12-month mean", "mean_3m": "3-month mean",
        "ets": "ETS (damped trend)", "count_glm": "Count GLM (NB)", "lightgbm": "LightGBM (global)",
        "chronos_bolt_small": "Chronos-Bolt (small)", "chronos_2": "Chronos-2",
        "chronos_2_grouped": "Chronos-2 (grouped)", "chronos_2_cross": "Chronos-2 (cross-learning)",
        "ens_equal": "Ensemble (equal weights)", "ens_select": "Ensemble (selected)"}
ORDER = list(MLAB)
RLAB = {"base": "Base", "bottom_up": "Bottom-up", "ols": "OLS", "wls_structural": "WLS (structural)",
        "mint_shrink": "MinT-shrink"}
LLAB = {"national": "National", "type": "Type group", "department": "Department", "bottom": "Department × type"}
LEVELS = list(LLAB)


def mode_note() -> str:
    return " SMOKE RUN: verification only, not results." if C.MODE == "smoke" else ""


def entry(fig, name, caption, fq, data, role="main"):
    return {"fig": fig, "name": name, "caption": caption, "rq": fq, "data": data, "role": role}


def methods_in(df) -> list[str]:
    return [m for m in ORDER if m in set(df["method"])]


def fnum(kind: str, k: int) -> str:
    f = C.FSYS["figures"]
    return f"Fig{int(f['first_main']) + k:02d}" if kind == "main" else f"FigS{int(f['first_supplementary']) + k:02d}"


def origins_text() -> str:
    d = json.loads((S / "27_fs_evaluate/evaluation_design.json").read_text(encoding="utf-8"))
    o = d["origins"]
    return f"{len(o)} monthly origins ({o[0]} to {o[-1]})"


# ============================================================================ figures
def f_skill():
    a = pd.read_csv(S / "27_fs_evaluate/scores_by_level.csv")
    meths = methods_in(a)
    fig, axes = FS.subplots(1, 4, height=1.3 + 0.2 * len(meths), sharey=True)
    marks = {"base": ("o", FS.CAT[0]), "ols": ("s", FS.CAT[1]), "mint_shrink": ("D", FS.CAT[2])}
    y = np.arange(len(meths))[::-1]
    for ax, lv in zip(axes, LEVELS, strict=True):
        d = a[a["level"] == lv]
        for k, (rc, (mk, col)) in enumerate(marks.items()):
            v = d[d["reconciliation"] == rc].set_index("method").reindex(meths)["crps_skill_vs_ref"]
            ax.scatter(100 * v.to_numpy(), y + (k - 1) * 0.22, marker=mk, s=11, color=col, linewidths=0, zorder=3)
        ax.axvline(0, color=FS.MUTED, lw=0.7)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.margins(x=0.15)
        ax.grid(axis="y", visible=False)
        FS.title(ax, None, LLAB[lv])
    axes[0].set_yticks(y, [MLAB[m] for m in meths])
    axes[0].set_ylim(-0.7, len(meths) - 0.3)
    fig.supxlabel("CRPS skill vs seasonal naive without reconciliation (higher is better)", fontsize=7.0)
    handles = [Line2D([], [], marker=mk, color=col, lw=0, ms=4, label=RLAB[rc]) for rc, (mk, col) in marks.items()]
    fig.legend(handles=handles, loc="outside upper center", ncol=3)
    cap = (f"{fnum('main', 0)[:3]}. {fnum('main', 0)[3:]}. Probabilistic accuracy of every method by level of the "
           f"hierarchy: CRPS skill relative to the seasonal naive rule without reconciliation (0 = equal, 10 % = CRPS "
           f"10 % lower), over {origins_text()} and horizons 1-12, from residual-path predictive distributions of each "
           "method. Markers: base forecasts and two reconciliations (OLS, MinT-shrink). Evaluation targets 2024-2025 had "
           "been examined by earlier stages: the comparison is retrospective." + mode_note())
    return entry(fig, f"{fnum('main', 0)}_crps_skill", cap, "FQ1, FQ2", a)


def f_horizon():
    b = pd.read_csv(S / "27_fs_evaluate/scores_by_horizon.csv")
    b = b[b["reconciliation"] == "base"]
    meths = [m for m in C.FSYS["v7"]["figure_methods"] if m in set(b["method"])]
    fig, axes = FS.subplots(1, 2, height=2.9, sharey=True)
    for ax, lv in zip(axes, ["national", "bottom"], strict=True):
        d = b[b["level"] == lv]
        for i, m in enumerate(meths):
            v = d[d["method"] == m].sort_values("h")
            ax.plot(v["h"], 100 * v["crps_skill_vs_ref"], color=FS.CAT[i % len(FS.CAT)], lw=1.1,
                    marker="o", ms=2.2, label=MLAB[m])
        ax.axhline(0, color=FS.MUTED, lw=0.7)
        ax.set_xticks([1, 3, 6, 9, 12])
        ax.set_xlabel("Horizon (months)")
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        FS.title(ax, "a" if lv == "national" else "b", LLAB[lv])
    axes[0].set_ylabel("CRPS skill vs seasonal naive")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    cap = (f"{fnum('main', 1)[:3]}. {fnum('main', 1)[3:]}. CRPS skill by forecast horizon, base forecasts without "
           "reconciliation, (a) national series and (b) the 75 department × type-group cells; the methods listed "
           "in forecast_system.yaml (v7.figure_methods), fixed before the v7 run. At one month "
           "ahead the seasonal naive rule is a weak reference; the advantage of the other methods narrows as the "
           "horizon approaches 12 months." + mode_note())
    return entry(fig, f"{fnum('main', 1)}_skill_by_horizon", cap, "FQ1", b)


def f_coverage():
    a = pd.read_csv(S / "27_fs_evaluate/scores_by_level.csv")
    c = pd.read_csv(S / "27_fs_evaluate/scores_centred_paths.csv")
    t = pd.read_csv(S / "27_fs_evaluate/totals_12m_by_level.csv")
    a, c, t = (x[x["reconciliation"] == "base"] for x in (a, c, t))
    meths = methods_in(a)
    y = np.arange(len(meths))[::-1]
    fig = FS.figure(height=1.6 + 0.2 * len(meths))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1])
    axes = [fig.add_subplot(gs[0, k]) for k in range(3)]
    panels = [("national", "cov95", a, c.set_index(["method", "level"])["cov95"], "a", "Monthly, national"),
              ("bottom", "cov95", a, c.set_index(["method", "level"])["cov95"], "b", "Monthly, cells"),
              ("national", "cov95", t, c.set_index(["method", "level"])["total_cov95"], "c", "12-month total, national")]
    for ax, (lv, col, src, cen, letter, ttl) in zip(axes, panels, strict=True):
        raw = src[src["level"] == lv].set_index("method").reindex(meths)[col]
        cv = pd.Series([cen.get((m, lv), np.nan) for m in meths], index=meths)
        ax.scatter(100 * raw.to_numpy(), y + 0.14, color=FS.CAT[0], s=12, linewidths=0, zorder=3)
        ax.scatter(100 * cv.to_numpy(), y - 0.14, color=FS.CAT[1], s=12, marker="s", linewidths=0, zorder=3)
        ax.axvline(95, color=FS.INK, lw=0.8, ls=(0, (3, 2)))
        ax.set_xlim(-5, 105)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.7, len(meths) - 0.3)
        FS.title(ax, letter, ttl)
        if letter == "a":
            ax.set_yticks(y, [MLAB[m] for m in meths])
        else:
            ax.set_yticks(y, [])
    fig.supxlabel("Coverage of the 95 % predictive intervals (dashed: nominal)", fontsize=7.0)
    handles = [Line2D([], [], marker="o", color=FS.CAT[0], lw=0, ms=4, label="Residual paths (primary)"),
               Line2D([], [], marker="s", color=FS.CAT[1], lw=0, ms=4, label="Centred paths (amendment F1)")]
    fig.legend(handles=handles, loc="outside upper center", ncol=2)
    cap = (f"{fnum('main', 2)[:3]}. {fnum('main', 2)[3:]}. Coverage of 95 % predictive intervals, base forecasts: "
           "(a) monthly national values, (b) monthly values of the 75 cells, (c) the national total of the 12 months "
           "after each origin. Primary intervals add each method's residual paths from the 12 most recent fully "
           "observed origins; the centred variant (amendment F1, added after the first results) removes their mean. "
           "Errors of 2022-2023 transfer poorly to the declining registrations of 2024-2025." + mode_note())
    return entry(fig, f"{fnum('main', 2)}_coverage", cap, "FQ3", pd.concat([a.assign(kind="monthly"),
                                                                              t.assign(kind="12-month total")]))


def best_national_method() -> str:
    a = pd.read_csv(S / "27_fs_evaluate/scores_by_level.csv")
    d = a[(a["level"] == "national") & (a["reconciliation"] == "base")].sort_values("crps")
    return str(d.iloc[0]["method"])


def f_aci():
    p = pd.read_parquet(S / "28_fs_adaptive_calibration/aci_paths.parquet")
    s = pd.read_csv(S / "28_fs_adaptive_calibration/aci_coverage.csv")
    w0 = int(C.FSYS["aci"]["smoke"]["window"] if C.MODE == "smoke" else C.FSYS["aci"]["window"])
    g = float(C.FSYS["aci"]["gamma"])
    m = best_national_method()
    d = p[(p["series"] == "NATIONAL") & (p["method"] == m) & (p["window"] == w0) & p["evaluated"]]
    st = d[d["gamma"] == 0.0].set_index("target")
    ad = d[d["gamma"] == g].set_index("target")
    x = pd.to_datetime(st.index + "-01")
    fig = FS.figure(height=3.2)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.7, 1])
    a, b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    fin = np.isfinite(ad["upper"].to_numpy())
    vals = np.r_[st["upper"].to_numpy(), ad["upper"].to_numpy(), st["y"].to_numpy()]
    top = float(np.max(vals[np.isfinite(vals)]))
    a.fill_between(x, st["lower"], np.minimum(st["upper"], top), color=FS.CAT[0], alpha=0.18, lw=0,
                   label="Static split conformal")
    a.vlines(x[fin], ad["lower"][fin], ad["upper"][fin], color=FS.CAT[1], lw=1.2, label=f"ACI (γ = {g:g})")
    if (~fin).any():
        a.scatter(x[~fin], np.full((~fin).sum(), top * 1.02), marker="^", s=12, color=FS.CAT[1], linewidths=0,
                  label="ACI unbounded", zorder=4)
    a.scatter(x, st["y"], color=FS.INK, s=7, zorder=5, linewidths=0, label="Observed")
    a.set_ylim(bottom=0, top=top * 1.08)
    a.yaxis.set_major_formatter(FS.thousands)
    a.set_ylabel("Registered cases per month")
    a.yaxis.set_major_locator(MaxNLocator(4))
    a.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    a.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, columnspacing=1.0)
    FS.title(a, "a", f"National, one month ahead ({MLAB[m]})")
    lr = float(C.FSYS["v7"]["quantile_tracking"]["lr"])
    w = s[s["window"] == w0]
    rules = [("Static", w[w["gamma"] == 0.0], FS.CAT[0]), (f"ACI (\u03b3 = {g:g})", w[w["gamma"] == g], FS.CAT[1]),
             (f"Quantile tracking ({lr:g})", w[w["lr"] == lr], FS.CAT[2])]
    yy = np.arange(len(LEVELS))[::-1]
    for k, (_lab, d, col) in enumerate(rules):
        v = d.groupby("level")["mean_abs_coverage_gap"].mean().reindex(LEVELS)
        b.barh(yy + 0.26 * (1 - k), 100 * v.to_numpy(), height=0.24, color=col)
    b.set_yticks(yy, [LLAB[lv] for lv in LEVELS])
    b.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=col, label=lab) for lab, _, col in rules],
             loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1)
    b.set_xlabel("Mean |coverage − 90 %| (pp)")
    b.xaxis.set_major_locator(MaxNLocator(4))
    b.grid(axis="y", visible=False)
    FS.title(b, "b", "Coverage gap per series")
    cap = (f"{fnum('main', 3)[:3]}. {fnum('main', 3)[3:]}. One-month-ahead 90 % intervals issued every month, "
           f"radius from the absolute errors of the previous {w0} issues: static split conformal versus adaptive "
           f"conformal inference (ACI, step γ = {g:g}). (a) National series with the method of lowest national "
           "CRPS; triangles mark issues where ACI asked for more coverage than the past errors support (unbounded "
           "interval). (b) Mean absolute gap between each series' coverage and 90 %, averaged over methods, issues "
           "December 2023 to November 2025, including quantile tracking (amendment F6), whose intervals are always "
           "bounded." + mode_note())
    return entry(fig, f"{fnum('main', 3)}_adaptive_calibration", cap, "FQ4", s)


def s_recon():
    a = pd.read_csv(S / "27_fs_evaluate/scores_by_level.csv")
    meths = methods_in(a)
    rcs = [r for r in RLAB if r != "base"]
    fig, axes = FS.subplots(1, 2, height=2.9, sharey=True)
    vals = []
    for lv in ("department", "bottom"):
        d = a[a["level"] == lv].pivot(index="method", columns="reconciliation", values="crps").reindex(meths)
        vals.append(100 * (1 - d[rcs].div(d["base"], axis=0)))
    lim = float(np.nanmax(np.abs(np.concatenate([v.to_numpy().ravel() for v in vals])))) or 1.0
    for ax, lv, v in zip(axes, ("department", "bottom"), vals, strict=True):
        FS.heatmap(ax, v.to_numpy(), cmap=FS.DIV, vmin=-lim, vmax=lim)
        for (i, j), val in np.ndenumerate(v.to_numpy()):
            txt = "0.0" if abs(val) < 0.05 else f"{val:+.1f}".replace("-", "\u2212")
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.5, color=FS.INK)
        ax.set_xticks(range(len(rcs)), [{"wls_structural": "WLS"}.get(r, RLAB[r]) for r in rcs], rotation=40, ha="right",
                      rotation_mode="anchor")
        ax.set_yticks(range(len(meths)), [MLAB[m] for m in meths])
        FS.title(ax, "a" if lv == "department" else "b", LLAB[lv])
    cap = (f"Fig. {fnum('supp', 0)[3:]}. Change of CRPS (%) when each reconciliation replaces the base forecasts, "
           "(a) departments and (b) department × type cells; positive = lower CRPS after reconciliation (WLS = "
           "structural weights). Every "
           "reconciled draw is coherent and non-negative (negative cells set to 0 and the hierarchy re-summed)."
           + mode_note())
    return entry(fig, f"{fnum('supp', 0)}_reconciliation", cap, "FQ2", a, role="supplementary")


def s_fan():
    f = pd.read_csv(S / "27_fs_evaluate/fan_upper_levels.csv", parse_dates=["DATE"])
    m = best_national_method()
    os_ = sorted(f["origin"].unique())
    pick = [os_[0], os_[-1]] if len(os_) > 1 else os_
    hc = pd.read_parquet(S / "24_fs_hierarchy/hierarchy_counts.parquet")
    nat = hc[hc["series"] == "NATIONAL"]
    fig, axes = FS.subplots(1, len(pick), height=2.8, sharey=True)
    for k, (ax, o) in enumerate(zip(np.atleast_1d(axes), pick, strict=True)):
        d = f[(f["origin"] == o) & (f["method"] == m) & (f["reconciliation"] == "mint_shrink") & (f["series"] == "NATIONAL")]
        hist = nat[(nat["DATE"] <= pd.Timestamp(o + "-01")) & (nat["DATE"] > pd.Timestamp(o + "-01") - pd.DateOffset(months=24))]
        ax.plot(hist["DATE"], hist["count"], color=FS.INK, lw=0.9)
        ax.fill_between(d["DATE"], d["lo95"], d["hi95"], color=FS.CAT[0], alpha=0.15, lw=0)
        ax.fill_between(d["DATE"], d["lo80"], d["hi80"], color=FS.CAT[0], alpha=0.3, lw=0)
        ax.plot(d["DATE"], d["median"], color=FS.CAT[0], lw=1.1)
        ax.scatter(d["DATE"], d["y"], color=FS.INK, s=6, zorder=4, linewidths=0)
        ax.yaxis.set_major_formatter(FS.thousands)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        FS.title(ax, "ab"[k], f"Origin {pd.Timestamp(o + '-01'):%b %Y}")
    np.atleast_1d(axes)[0].set_ylabel("Registered cases per month")
    cap = (f"Fig. {fnum('supp', 1)[3:]}. National monthly registered cases (line: history; points: observed after "
           f"the origin) and the MinT-shrink reconciled forecast of {MLAB[m]} (median, 80 % and 95 % ranges) at the "
           "first and last evaluation origins." + mode_note())
    return entry(fig, f"{fnum('supp', 1)}_national_fan", cap, "FQ3", f, role="supplementary")


def s_dm():
    d = pd.read_csv(S / "27_fs_evaluate/dm_tests.csv")
    d = d[(d["family"] == "all series scaled") & (d["reconciliation"] == "base")]
    meths = methods_in(d)
    hs = sorted(d["h"].unique())
    fig, axes = FS.subplots(1, len(hs), height=2.6, sharey=True)
    y = np.arange(len(meths))[::-1]
    for ax, hh in zip(np.atleast_1d(axes), hs, strict=True):
        v = d[d["h"] == hh].set_index("method").reindex(meths)
        sig = v["p_holm"] < C.FSYS["evaluation"]["holm_alpha"]
        ax.scatter(100 * v["relative_change"][sig], y[sig.to_numpy()], color=FS.CAT[0], s=14, linewidths=0, zorder=3)
        ax.scatter(100 * v["relative_change"][~sig], y[~sig.to_numpy()], facecolors="none", edgecolors=FS.CAT[0],
                   s=14, linewidths=0.8, zorder=3)
        ax.axvline(0, color=FS.MUTED, lw=0.7)
        ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.margins(x=0.15)
        ax.grid(axis="y", visible=False)
        FS.title(ax, None, f"Horizon {hh}")
    np.atleast_1d(axes)[0].set_yticks(y, [MLAB[m] for m in meths])
    np.atleast_1d(axes)[0].set_ylim(-0.7, len(meths) - 0.3)
    fig.supxlabel("Change of scaled CRPS vs seasonal naive (negative = better)", fontsize=7.0)
    cap = (f"Fig. {fnum('supp', 2)[3:]}. Diebold-Mariano comparisons with the seasonal naive rule, CRPS of all series "
           "scaled by their 2021-2022 seasonal variation, base forecasts; filled = Holm-adjusted p < 0.05 within "
           f"the family, open = not detected. {origins_text()}; low power at these sample sizes." + mode_note())
    return entry(fig, f"{fnum('supp', 2)}_dm_tests", cap, "FQ5", d, role="supplementary")


def s_vs_rules():
    b = pd.read_csv(S / "27_fs_evaluate/beats_every_rule.csv")
    b = b[b["family"] == "all series scaled"]
    meths = methods_in(b)
    hs = sorted(b["h"].unique())
    fig, axes = FS.subplots(1, len(hs), height=1.3 + 0.2 * len(meths), sharey=True)
    y = np.arange(len(meths))[::-1]
    for ax, hh in zip(np.atleast_1d(axes), hs, strict=True):
        v = b[b["h"] == hh].set_index("method").reindex(meths)
        win = v["better_than_every_rule"].fillna(False).astype(bool).to_numpy()
        x = 100 * v["best_relative_change_vs_rules"].to_numpy()
        ax.scatter(x[win], y[win], color=FS.CAT[0], s=14, linewidths=0, zorder=3)
        ax.scatter(x[~win], y[~win], facecolors="none", edgecolors=FS.CAT[0], s=14, linewidths=0.8, zorder=3)
        ax.axvline(0, color=FS.MUTED, lw=0.7)
        ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.margins(x=0.15)
        ax.grid(axis="y", visible=False)
        FS.title(ax, None, f"Horizon {hh}")
    np.atleast_1d(axes)[0].set_yticks(y, [MLAB[m] for m in meths])
    np.atleast_1d(axes)[0].set_ylim(-0.7, len(meths) - 0.3)
    fig.supxlabel("Change of scaled CRPS vs the hardest simple rule (negative = better)", fontsize=7.0)
    cap = (f"Fig. {fnum('supp', 3)[3:]}. Amendment F3: each method against each of the three simple rules (seasonal "
           "naive, 12-month mean, 3-month mean), CRPS of all series scaled, base forecasts; the change shown is the one "
           "against the rule that was hardest to beat; filled = better than all three rules after Holm's correction, "
           f"open = not. {origins_text()}." + mode_note())
    return entry(fig, f"{fnum('supp', 3)}_vs_every_rule", cap, "FQ5", b, role="supplementary")


def s_prospective():
    fr = pd.read_csv(S / "29_fs_prospective/frozen_forecasts_summary.csv")
    fr = fr[(fr["series"] == "NATIONAL") & (fr["reconciliation"] == "base")]
    hc = pd.read_parquet(S / "24_fs_hierarchy/hierarchy_counts.parquet")
    nat = hc[hc["series"] == "NATIONAL"].sort_values("DATE")
    nat = nat[nat["DATE"] >= nat["DATE"].max() - pd.DateOffset(months=27)]
    fig, ax = FS.subplots(1, 1, height=2.8)
    ax.plot(nat["DATE"], nat["count"], color=FS.INK, lw=0.9, label="Registered (history)")
    for k, m in enumerate([x for x in ("ens_select", "mean_3m") if x in set(fr["method"])]):
        d = fr[fr["method"] == m]
        x = pd.to_datetime(d["target_month"] + "-01")
        col = FS.CAT[k]
        ax.fill_between(x, d["lo80"], d["hi80"], color=col, alpha=0.18 if k == 0 else 0.12, lw=0)
        ax.plot(x, d["median"], color=col, lw=1.2, label=f"{MLAB[m]}: median and 80 % range")
    ax.yaxis.set_major_formatter(FS.thousands)
    ax.set_ylabel("Registered cases per month")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    cap = (f"Fig. {fnum('supp', 4)[3:]}. Prospective forecasts frozen by stage 29 (amendment F8): national monthly "
           "registered cases, April 2026 - March 2027, issued from March 2026 by the selected ensemble and the 3-month "
           "mean (median and 80 % range, base). To be scored with tools/evaluate_prospective.py once published."
           + mode_note())
    return entry(fig, f"{fnum('supp', 4)}_prospective_national", cap, "FQ6", fr, role="supplementary")


FIGURES = [f_skill, f_horizon, f_coverage, f_aci, s_recon, s_fan, s_dm, s_vs_rules, s_prospective]


# ============================================================================ answers
def pct(x: float) -> str:
    return f"{100 * x:.1f} %"


def answers() -> tuple[dict, str]:
    fs = C.FSYS
    au = yaml.safe_load((S / "24_fs_hierarchy/audit.yaml").read_text(encoding="utf-8"))
    st = json.loads((S / "26_fs_foundation/foundation_status.json").read_text(encoding="utf-8"))
    a = pd.read_csv(S / "27_fs_evaluate/scores_by_level.csv")
    t = pd.read_csv(S / "27_fs_evaluate/totals_12m_by_level.csv")
    c = pd.read_csv(S / "27_fs_evaluate/scores_centred_paths.csv")
    dm = pd.read_csv(S / "27_fs_evaluate/dm_tests.csv")
    ac = pd.read_csv(S / "28_fs_adaptive_calibration/aci_coverage.csv")
    ed = json.loads((S / "27_fs_evaluate/evaluation_design.json").read_text(encoding="utf-8"))
    base = a[a["reconciliation"] == "base"]
    best = {lv: base[base["level"] == lv].sort_values("crps").iloc[0] for lv in LEVELS}
    best_any = {lv: a[a["level"] == lv].sort_values("crps").iloc[0] for lv in LEVELS}
    fq1 = [f"{LLAB[lv]}: best base method {MLAB[best[lv]['method']]} (CRPS skill {pct(best[lv]['crps_skill_vs_ref'])} vs "
           f"seasonal naive); best combination {MLAB[best_any[lv]['method']]} + {RLAB[best_any[lv]['reconciliation']]} "
           f"({pct(best_any[lv]['crps_skill_vs_ref'])})" for lv in LEVELS]
    rules = [m for m in ("seasonal_naive", "mean_12m", "mean_3m") if m in set(base["method"])]
    learners = [m for m in ORDER if m in set(base["method"]) and m not in rules]     # every model and combination
    beat = []
    for lv in LEVELS:
        d = base[base["level"] == lv].set_index("method")["crps"]
        bl = min(learners, key=lambda m: d[m])
        br = min(rules, key=lambda m: d[m])
        beat.append(f"{LLAB[lv]}: best model {MLAB[bl]} vs best rule {MLAB[br]}: CRPS ratio {d[bl] / d[br]:.3f}")
    rec = []
    for lv in LEVELS:
        d = a[a["level"] == lv].pivot(index="method", columns="reconciliation", values="crps")
        gain = (1 - d.drop(columns="base").div(d["base"], axis=0))
        rec.append(f"{LLAB[lv]}: median CRPS change from reconciliation over methods "
                   + ", ".join(f"{RLAB[r]} {100 * gain[r].median():+.1f} %" for r in gain.columns))
    cov = []
    for lv in LEVELS:
        d = base[base["level"] == lv]
        cov.append(f"{LLAB[lv]} monthly: 80 % intervals cover {pct(d['cov80'].min())}-{pct(d['cov80'].max())}, 95 % intervals "
                   f"{pct(d['cov95'].min())}-{pct(d['cov95'].max())} across methods")
    tn = t[(t["level"] == "national") & (t["reconciliation"] == "base")]
    cov.append(f"National 12-month totals: 95 % coverage {pct(tn['cov95'].min())}-{pct(tn['cov95'].max())} across methods "
               f"({len(ed['origins'])} overlapping origins); mean absolute percentage error of the median "
               f"{pct(tn['ape'].min())}-{pct(tn['ape'].max())}")
    cb = c[(c["reconciliation"] == "base") & (c["level"] == "national")]
    cov.append(f"Amendment F1 (centred residual paths, sensitivity): national monthly 95 % coverage "
               f"{pct(cb['cov95'].min())}-{pct(cb['cov95'].max())}, 12-month totals {pct(cb['total_cov95'].min())}-"
               f"{pct(cb['total_cov95'].max())}")
    w0 = int(fs["aci"]["smoke"]["window"] if C.MODE == "smoke" else fs["aci"]["window"])
    g = float(fs["aci"]["gamma"])
    aq = ac[ac["window"] == w0].groupby(["level", "gamma"])[["coverage", "mean_abs_coverage_gap",
                                                             "share_unbounded"]].mean()
    fq4 = [f"{LLAB[lv]}: static coverage {pct(aq.loc[(lv, 0.0), 'coverage'])} (gap {100 * aq.loc[(lv, 0.0), 'mean_abs_coverage_gap']:.1f} pp); "
           f"ACI coverage {pct(aq.loc[(lv, g), 'coverage'])} (gap {100 * aq.loc[(lv, g), 'mean_abs_coverage_gap']:.1f} pp, "
           f"{pct(aq.loc[(lv, g), 'share_unbounded'])} unbounded)" for lv in LEVELS]
    if (ac["window"] != w0).any():
        w1 = int(ac.loc[ac["window"] != w0, "window"].iloc[0])
        aq2 = ac[ac["window"] == w1].groupby(["level", "gamma"])[["mean_abs_coverage_gap", "share_unbounded"]].mean()
        fq4.append(f"Amendment F2 ({w1}-issue window): ACI gap " + ", ".join(
            f"{LLAB[lv]} {100 * aq2.loc[(lv, g), 'mean_abs_coverage_gap']:.1f} pp ({pct(aq2.loc[(lv, g), 'share_unbounded'])} unbounded)"
            for lv in LEVELS))
    fq5 = []
    for fam in dm["family"].unique():
        for hh in sorted(dm["h"].unique()):
            d = dm[(dm["family"] == fam) & (dm["h"] == hh)]
            fq5.append(f"{fam}, h = {hh}: {int((d['verdict'] == 'better than reference').sum())} of {len(d)} comparisons "
                       f"better than seasonal naive after Holm, {int((d['verdict'] == 'worse than reference').sum())} worse")
    b3 = pd.read_csv(S / "27_fs_evaluate/beats_every_rule.csv")
    f3 = []
    for fam in b3["family"].unique():
        for hh in sorted(b3["h"].unique()):
            w_ = b3[(b3["family"] == fam) & (b3["h"] == hh) & b3["better_than_every_rule"]]["method"]
            f3.append(f"F3 {fam}, h = {hh}: better than all three rules after Holm: "
                      + (", ".join(MLAB.get(m, m) for m in w_) or "none"))
    e = fs["v7"]["ensembles"]
    f4 = []
    for lv in LEVELS:
        d = base[base["level"] == lv].set_index("method")["crps"]
        rk = d.rank()
        f4.append(f"{LLAB[lv]}: " + ", ".join(f"{MLAB[k]} rank {int(rk[k])} of {len(d)} (CRPS skill "
                                             f"{pct(1 - d[k] / d['seasonal_naive'])})"
                                             for k in (e["equal_weight"], e["select_by_horizon"]) if k in d))
    ch = pd.read_csv(S / "27_fs_evaluate/ensemble_choices.csv")
    ch = ch[ch["origin"].isin(ed["origins"])]
    top = ch.groupby("method").size().sort_values(ascending=False)
    f4.append("ens_select choices at the evaluation origins: " + ", ".join(
        f"{MLAB.get(k, k)} {100 * v / top.sum():.0f} %" for k, v in top.head(5).items()))
    f5 = []
    for k in ("chronos_2", "chronos_2_grouped", "chronos_2_cross"):
        if k in set(base["method"]):
            f5.append(f"{MLAB[k]}: CRPS skill " + ", ".join(
                f"{LLAB[lv]} {pct(base[(base['level'] == lv) & (base['method'] == k)]['crps_skill_vs_ref'].iloc[0])}"
                for lv in LEVELS))
    if not f5:
        f5 = ["Chronos-2 not available in this run"]
    qt = ac[(ac["window"] == w0) & (ac["role"] == "primary (F6)")].groupby("level")[
        ["coverage", "mean_abs_coverage_gap", "share_unbounded", "median_width_cases"]].mean()
    f6 = [f"{LLAB[lv]}: coverage {pct(qt.loc[lv, 'coverage'])}, gap {100 * qt.loc[lv, 'mean_abs_coverage_gap']:.1f} pp, "
          f"unbounded {pct(qt.loc[lv, 'share_unbounded'])}" for lv in LEVELS]
    tc = pd.read_csv(S / "27_fs_evaluate/totals_conformal_by_level.csv")
    f7 = [f"{LLAB[lv]}: 80 % conformal totals cover {pct(tc[tc['level'] == lv]['coverage'].min())}-"
          f"{pct(tc[tc['level'] == lv]['coverage'].max())} across methods" for lv in LEVELS]
    fz = json.loads((S / "29_fs_prospective/protocol_freeze.json").read_text(encoding="utf-8"))
    fsum = pd.read_csv(S / "29_fs_prospective/frozen_forecasts_summary.csv")
    nat = fsum[(fsum["series"] == "NATIONAL") & (fsum["reconciliation"] == "base")]
    fq6 = [f"frozen {fz['frozen_at_utc']} ({'valid' if fz['valid_for_prospective_use'] else 'NOT valid: smoke run'}), "
           f"origin {fz['origin']}, targets {fz['targets'][0]} to {fz['targets'][-1]}, {len(fz['methods'])} methods",
           "national 12-month total (sum of monthly medians, base): " + ", ".join(
               f"{MLAB.get(m, m)} {nat[nat['method'] == m]['median'].sum():,.0f}"
               for m in ("ens_select", "ens_equal", "mean_3m", "chronos_bolt_small") if m in set(nat["method"]))
           + " (monthly medians do not add to the median of the total)",
           f"primary comparison once published: {fz['primary_comparison']}"]
    found = ("foundation models: " + ", ".join(MLAB[m] for m in st.get("methods", [])) if st.get("available") else
             f"foundation models not run here ({st.get('reason') or json.dumps(st.get('models'))[:200]}); "
             "run stage 26 on Colab to include them")
    A = {"extension": "forecasting system (stages 24-29)", "mode": C.MODE,
         "question_es": fs["question_es"].strip(), "question_en": fs["question_en"].strip(),
         "answers": {
             "FQ0": {"type": "descriptive", "answer": f"{au['series']} series (" + ", ".join(
                 f"{n} {LLAB[k].lower()}" for k, n in au["levels"].items()) + f"), {au['start']} to {au['end']}, "
                     f"{au['national_total_2020_2025']:,.0f} registered cases; coherent by construction (checks FS-01..05)"},
             "FQ1": {"type": "descriptive forecast comparison (retrospective)", "answer": fq1 + beat, "note": found},
             "FQ2": {"type": "descriptive forecast comparison (retrospective)", "answer": rec,
                     "base_incoherence_dept_vs_national": ed.get("base_incoherence_dept_vs_national")},
             "FQ3": {"type": "empirical coverage (no guarantee)", "answer": cov},
             "FQ4": {"type": "empirical coverage (no guarantee)", "answer": fq4},
             "FQ5": {"type": "Diebold-Mariano with Holm (low power)", "answer": fq5 + f3},
             "F4": {"type": "combinations (amendment F4)", "answer": f4},
             "F5": {"type": "Chronos-2 with the hierarchy (amendment F5)", "answer": f5},
             "F6": {"type": "bounded adaptive intervals (amendment F6)", "answer": f6},
             "F7": {"type": "conformal 12-month totals (amendment F7)", "answer": f7},
             "FQ6": {"type": "prospective forecasts, not yet scored (amendment F8)", "answer": fq6}},
         "limitations": [
             "retrospective: evaluation targets 2024-2025 had been examined by stages 03-23; no period is unseen",
             "13 rolling origins with overlapping 12-month windows; tests only at horizons 1 and 3",
             "registered cases measure reports to the police, not violence; no cause is attributed",
             "predictive distributions from each method's own residual paths: they assume the errors of 2022-2023 "
             "transfer to 2024-2025, which the coverage results contradict",
             "amendments F1 (centred paths) and F2 (24-issue ACI window) were added after the first results and are "
             "labelled as sensitivity; F3-F8 were declared after the v6 results and before running v7",
             "inferred zeros count as 0 (primary absence policy); 10-12 cells average fewer than 10 cases a month"],
         "pending": ["score the frozen forecasts of stage 29 with tools/evaluate_prospective.py once April-December "
                     "2026 are published (first unseen period; primary comparison fixed in the protocol)",
                     "foundation models on Colab if they did not run (stage 26)"]}
    md = [f"# Forecasting system: report ({C.MODE} run)", "", f"**Question.** {fs['question_en'].strip()}", ""]
    for k, v in A["answers"].items():
        md.append(f"## {k} ({v['type']})")
        ans = v["answer"] if isinstance(v["answer"], list) else [v["answer"]]
        md += [f"- {x}" for x in ans]
        if v.get("note"):
            md.append(f"- {v['note']}")
        md.append("")
    md += ["## Limitations", ""] + [f"- {x}" for x in A["limitations"]] + ["", "## Pending", ""] + \
          [f"- {x}" for x in A["pending"]]
    return A, "\n".join(md) + "\n"


def main(ctx) -> None:
    out = ctx.out / "figures"
    out.mkdir(parents=True, exist_ok=True)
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
                ctx.check(f"FIG-F{i:02d}", f"{e['name']} drawn with no overlapping or misplaced text", not issues,
                          "; ".join(issues) or "layout checked")
            except Exception as exc:  # noqa: BLE001 - one figure must not hide the others
                plt.close("all")
                ctx.log.error(traceback.format_exc())
                ctx.check(f"FIG-F{i:02d}", f"{fn.__name__} drawn", False, f"{type(exc).__name__}: {exc}")
    ctx.save_table(pd.DataFrame(rows), "figure_index.csv", "forecasting-system figures: role, caption, question, files")
    ctx.save_yaml({r["figure"]: r["caption"] for r in rows}, "captions.yaml", "captions of the forecasting-system figures")
    ctx.save_table(pd.DataFrame(texts), "figure_text.csv", "every string drawn in these figures (spelling review)")
    if sheet:
        ctx.register(FS.review_sheet(sheet, ctx.out / "figures_with_captions.pdf"),
                     "forecasting-system figures with captions, one A4 page each")
    with ctx.step("answers"):
        A, md = answers()
        ctx.save_yaml(A, "fsys_answers.yaml", "answers FQ0-FQ5 with type of evidence, limitations and pending work")
        p = ctx.out / "FORECAST_SYSTEM_REPORT.md"
        p.write_text(md, encoding="utf-8")
        ctx.register(p, "report of the forecasting-system extension")
        (C.RAG / "forecast_system").mkdir(parents=True, exist_ok=True)
        C.write_yaml(A, C.RAG / "forecast_system" / "fsys_answers.yaml")
        (C.RAG / "forecast_system" / "FORECAST_SYSTEM_REPORT.md").write_text(md, encoding="utf-8")
    ctx.result("figures", len(rows), "figures", "forecasting-system figures drawn", "steps/30_fs_report/figure_index.csv")
    ctx.result("run_mode", C.MODE, "", "smoke = verification only", "steps/30_fs_report/fsys_answers.yaml")


if __name__ == "__main__":
    raise SystemExit(run_stage("30_fs_report", main, RESULTS_VERSION))

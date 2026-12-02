# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 16 · Publication figures: 10 main + 14 supplementary, print size, checked layout.

Every figure is drawn from stage outputs only (never re-estimated here) with
the system of _figstyle.py: black text, colour only on data, the same two
hues for the high-load and rest groups everywhere, official department names
with their accents, SIDPOL types in English, no dual y-axes, no truncated
bars. Main figures (Fig01-Fig10) carry the answer to the research question;
supplementary figures (FigS01-FigS14) carry the diagnostics behind it.

Each figure is checked before it is saved: `FS.layout_issues` measures every
drawn text and fails the figure if two texts overlap, if a text runs into
another panel or if a label covers a data marker (check FIG-xx). Outputs per
figure: `<name>.png` (600 dpi), `<name>.pdf` (vector) and `<name>_data.csv`.
The stage also writes figure_index.csv (caption, role, research
sub-question, files), captions.yaml, figure_text.csv (every string drawn,
for the spelling review) and figures_with_captions.pdf (one page per figure
with its caption, for review). Captions are not drawn inside the images, as
journals require.

A figure that fails is recorded as a failed check (the others are still drawn).
"""

from __future__ import annotations

import traceback
from pathlib import Path

import _common as C
import _figstyle as FS
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _stage import run_stage
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter

RESULTS_VERSION = 6
S = C.STEPS
GEO_PATH = Path(__file__).resolve().parent / "assets" / "peru_departments.json"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
TYPES_ES = ("Spanish originals: violencia psicológica, violencia física, violencia física y psicológica, violencia "
            "económica o patrimonial, violencia sexual, amenaza grave, maltrato sin lesión and coacción grave.")
KFMT = FuncFormatter(FS.thousands)


class FigureNotApplicable(Exception):
    """Raised when the input of a figure is incomplete by design (e.g. rates without a denominator)."""


def basis() -> dict:
    return C.read_json(S / "04_features_split/basis.json")


def rates_on() -> bool:
    return basis()["primary"] == "rates"


def load_unit() -> str:
    return "registered cases per 100,000 inhabitants" if rates_on() else "registered cases"


def top_n() -> int:
    return int(C.CONFIG["validation"]["priority_top_n"])


def dept_year_rates() -> pd.DataFrame:
    """Annual registered cases per 100,000 inhabitants by department (stage 02 panel, summed over months and types)."""
    p = pd.read_parquet(S / "02_population_rates/panel_rates.parquet")
    end = int(C.CONFIG["split"]["test_year"])
    p = p[p["YEAR"] <= end]
    g = p.groupby(["REGION", "YEAR"]).agg(cases=("TOTAL_CASOS", "sum"), pop=("POP", "first")).reset_index()
    g["rate"] = g["cases"] / g["pop"] * float(C.CONFIG["population"]["per"])
    return g


def fig_entry(fig, name, caption, rq, data=None, role="main"):
    return {"fig": fig, "name": name, "caption": caption, "rq": rq, "data": data, "role": role}


# ============================================================================ main figures
def m01_overview():
    annual = pd.read_csv(S / "03_descriptives/annual_totals.csv")
    comp = pd.read_csv(S / "03_descriptives/type_distribution.csv")
    full = annual[annual["complete_year"]]
    fig, (a, b) = FS.subplots(1, 2, height=3.1, gridspec_kw={"width_ratios": [1.2, 1]})
    x = np.arange(len(annual))
    cols = [FS.CAT[0] if f else FS.NEUTRAL for f in annual["complete_year"]]
    a.bar(x, annual["cases"], color=cols, width=0.68)
    for xi, v, f in zip(x, annual["cases"], annual["complete_year"]):
        a.text(xi, v + annual["cases"].max() * 0.015, f"{v / 1000:.0f}k" + ("" if f else "\nJan-Mar"), ha="center",
               va="bottom", fontsize=6.3)
    a.set_xticks(x, annual["YEAR"].astype(str), fontsize=6.6)
    a.yaxis.set_major_formatter(KFMT)
    a.set_ylim(0, annual["cases"].max() * 1.12)
    a.set_ylabel("Registered cases")
    a.grid(axis="x", visible=False)
    FS.title(a, "a", "Registered cases per year")

    c = comp[comp["YEAR"].isin(full["YEAR"])].copy()
    main_types = ["VIOLENCIA PSICOLOGICA", "VIOLENCIA FISICA", "VIOLENCIA FISICA Y PSICOLOGICA",
                  "VIOLENCIA ECONOMICA O PATRIMONIAL"]
    c["group"] = np.where(c["MODALIDAD"].isin(main_types), c["MODALIDAD"].map(FS.mtype), "Sexual violence and other types")
    order = [FS.mtype(t) for t in main_types] + ["Sexual violence and other types"]
    piv = c.pivot_table(index="YEAR", columns="group", values="cases", aggfunc="sum").reindex(columns=order).fillna(0)
    share = 100 * piv.div(piv.sum(axis=1), axis=0)
    bottom = np.zeros(len(share))
    xb = np.arange(len(share))
    for j, g in enumerate(order):
        b.bar(xb, share[g], bottom=bottom, width=0.68, color=FS.CAT[j], edgecolor=FS.SURFACE, linewidth=0.6, label=g)
        bottom += share[g].to_numpy()
    b.set_xticks(xb, share.index.astype(str), fontsize=6.6)
    b.set_ylim(0, 100)
    b.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    b.set_ylabel("Share of the year's cases")
    b.grid(axis="x", visible=False)
    FS.title(b, "b", "Composition by type of violence")
    fig.legend(*b.get_legend_handles_labels(), loc="outside lower center", ncol=3, handlelength=1.0)
    ms = pd.read_csv(S / "02_population_rates/modality_states.csv")
    gone = ms[ms["discontinued_from"].notna()].sort_values("discontinued_from")
    gone_txt = "; ".join(f"'{FS.mtype(r.MODALIDAD).lower()}' from {pd.Timestamp(r.discontinued_from + '-01'):%B %Y}"
                         for r in gone.itertuples())
    cap = ("Fig. 1. Registered cases of violence against women and family-group members in Peru (SIDPOL, MININTER). "
           "(a) Cases per year; 2026 covers January-March only (grey). A case is a registered report, not a person or a "
           "victim. (b) Share of each type of violence per year; types no longer recorded: "
           f"{gone_txt or 'none'} (see Fig. 2). " + TYPES_ES)
    return fig_entry(fig, "Fig01_overview", cap, "RQ0", share.reset_index())


def m02_recording_changes():
    mon = pd.read_csv(S / "03_descriptives/type_monthly_national.csv", parse_dates=["DATE"])
    ms = pd.read_csv(S / "02_population_rates/modality_states.csv").set_index("MODALIDAD")
    order = list(mon.groupby("MODALIDAD")["TOTAL_CASOS"].sum().sort_values(ascending=False).index)
    fig, axes = FS.subplots(2, 4, height=3.9, sharex=True)
    start, end = mon["DATE"].min(), mon["DATE"].max()
    for ax, m in zip(axes.ravel(), order):
        d = mon[mon["MODALIDAD"] == m].set_index("DATE")["TOTAL_CASOS"].reindex(pd.date_range(start, end, freq="MS"))
        disc = ms.loc[m, "discontinued_from"] if m in ms.index else np.nan
        if isinstance(disc, str) and disc:
            t0 = pd.Timestamp(disc)
            ax.axvspan(t0, end + pd.offsets.MonthBegin(1), color="#f1f0ed", lw=0, zorder=0)
            ax.text(0.97, 0.93, f"Not recorded\nfrom {t0:%b %Y}", transform=ax.transAxes, ha="right", va="top", fontsize=6.3)
        ax.axvline(pd.Timestamp("2019-11-01"), color=FS.MUTED, lw=0.6, ls=(0, (2, 2)))
        ax.fill_between(d.index, 0, d.fillna(0).to_numpy(), color=FS.CAT[0], alpha=0.12, lw=0)
        ax.plot(d.index, d.to_numpy(), color=FS.CAT[0], lw=1.0)
        ax.set_ylim(0, max(float(np.nanmax(d.to_numpy())), 1) * 1.18)
        ax.yaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax.yaxis.set_major_formatter(KFMT)
        ax.set_title(FS.wrap(FS.mtype(m), 24), loc="left", fontsize=7.3)
        ax.grid(axis="x", visible=False)
        ax.set_xticks(pd.to_datetime(["2018-01-01", "2020-01-01", "2022-01-01", "2024-01-01", "2026-01-01"]),
                      ["2018", "2020", "2022", "2024", "2026"])
    for ax in axes[:, 0]:
        ax.set_ylabel("Cases per month")
    cap = ("Fig. 2. National monthly registered cases by type of violence, January 2018 to March 2026 (each panel has its own "
           "scale). Shaded: months after a type stops being recorded (national monthly count below 5 % of the median of the "
           "previous 12 months); its cells are treated as not recorded, never as zero. Dotted line: November 2019, when "
           "'physical and psychological violence' falls to single digits while 'physical violence' rises about fivefold, "
           "a change of registration rather than of incidence. " + TYPES_ES)
    return fig_entry(fig, "Fig02_recording_changes", cap, "RQ3", mon)


def m03_maps():
    if not rates_on():
        raise FigureNotApplicable("rates unavailable (no population denominator): the maps show rates only")
    geo = FS.load_geo(GEO_PATH)
    r = dept_year_rates()
    end = int(C.CONFIG["split"]["test_year"])
    last = r[r["YEAR"] == end].set_index("REGION")["rate"]
    pr = pd.read_csv(S / "07_temporal_stability/priority_by_year.csv")
    years_in = pr.groupby("REGION")["in_top_n"].sum()
    top_last = set(pr[(pr["year"] == end) & pr["in_top_n"]]["REGION"])
    loc = pd.read_csv(S / "10_spatial/local_indicators.csv").set_index("REGION")
    fig = FS.figure(height=3.9)
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.08])
    axes = [fig.add_subplot(gs[0, j]) for j in range(3)]
    leg_axes = [fig.add_subplot(gs[1, j]) for j in range(3)]

    q = np.quantile(last.to_numpy(), [0, 0.2, 0.4, 0.6, 0.8, 1])
    step = 50 if q[-1] > 500 else 10
    edges = np.unique(np.r_[np.floor(q[0] / step) * step, np.round(q[1:-1] / step) * step, np.ceil(q[-1] / step) * step])
    colors, cmap, norm = FS.classed(last.to_dict(), edges)
    FS.draw_map(axes[0], geo, colors, outline=top_last)
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=leg_axes[0], orientation="horizontal",
                      spacing="uniform", ticks=edges)
    cb.ax.set_xticklabels([f"{e:,.0f}" for e in edges], fontsize=6.3)
    cb.outline.set_visible(False)
    cb.set_label(f"Cases per 100,000 inhabitants, {end}", fontsize=6.8)
    FS.title(axes[0], "a", f"Registered case rate, {end}")

    yedges = [-0.5, 0.5, 2.5, 4.5, 6.5, 8.5]
    ycol, ycmap, ynorm = FS.classed({k: float(v) for k, v in years_in.items()}, yedges)
    FS.draw_map(axes[1], geo, ycol, outline={k for k, v in years_in.items() if v >= 5})
    cb2 = fig.colorbar(ScalarMappable(norm=ynorm, cmap=ycmap), cax=leg_axes[1], orientation="horizontal",
                       spacing="uniform", ticks=[0, 1.5, 3.5, 5.5, 7.5])
    cb2.ax.set_xticklabels(["0", "1-2", "3-4", "5-6", "7-8"], fontsize=6.3)
    cb2.ax.tick_params(length=0)
    cb2.outline.set_visible(False)
    cb2.set_label(f"Years in the top-{top_n()} list, 2018-{end}", fontsize=6.8)
    FS.title(axes[1], "b", "Persistence in the priority list")

    quad_col = {"HH": FS.CAT[1], "LL": FS.CAT[0], "HL": "#f5b393", "LH": "#a9c7ee"}
    lcol = {k: quad_col.get(row["quadrant"], FS.NODATA) for k, row in loc.iterrows() if bool(row["lisa_significant"])}
    FS.draw_map(axes[2], geo, lcol)
    leg_axes[2].set_axis_off()
    handles = [Patch(color=quad_col[q_], label=lab) for q_, lab in
               (("HH", "High-high"), ("LL", "Low-low"), ("HL", "High-low"), ("LH", "Low-high"))]
    handles.append(Patch(color=FS.NODATA, label="Not significant"))
    leg_axes[2].legend(handles=handles, loc="center", ncol=3, fontsize=6.3, handlelength=1.0, columnspacing=0.8)
    k = C.CONFIG["spatial"]["main_k"]
    FS.title(axes[2], "c", "Local spatial association")

    FS.freeze(fig)
    for ax_, regs in ((axes[0], sorted(top_last)), (axes[1], sorted(g for g, v in years_in.items() if v >= 5)),
                      (axes[2], sorted(lcol))):
        if regs:
            fits = [FS.map_label_fits(ax_, geo[g], FS.dept(g), 6.2) for g in regs]
            FS.place_labels(ax_, *zip(*[FS.centroid(geo[g]) for g in regs]), [FS.dept(g) for g in regs], fontsize=6.2,
                            with_halo=True, prefer_center=fits, max_dist_pt=26,
                            min_dist_pt=11)
    mg = pd.read_csv(S / "10_spatial/moran_global.csv")
    rr = mg[(mg["period"] == "2018-2023") & (mg["k"] == k)].iloc[0]
    cap = (f"Fig. 3. Territorial pattern of registered cases (total population as denominator, INEI projection at 30 June). "
           f"(a) Annual rate of registered cases per 100,000 inhabitants in {end} (quintile classes); outlined: the {end} "
           f"top-{top_n()} priority list. (b) Number of years 2018-{end} in which each department is in the top-{top_n()} "
           f"list (share of its cells in the high-load group); outlined and named: five years or more. (c) Local indicators "
           f"of spatial association of the 2018-2023 mean load with {k}-nearest-neighbour weights (p < 0.05; global "
           f"Moran's I = {rr['moran_I']:.3f}, p = {rr['p_value']:.3f}). Rates are not a percentage of victims.")
    data = pd.DataFrame({"REGION": sorted(geo)})
    data[f"rate_{end}"] = data["REGION"].map(last)
    data["years_in_list"] = data["REGION"].map(years_in)
    data["lisa_quadrant"] = data["REGION"].map(loc["quadrant"])
    data["lisa_significant"] = data["REGION"].map(loc["lisa_significant"])
    return fig_entry(fig, "Fig03_maps", cap, "RQ1", data)


def m04_rate_heatmap():
    if not rates_on():
        raise FigureNotApplicable("rates unavailable (no population denominator)")
    r = dept_year_rates()
    piv = r.pivot(index="REGION", columns="YEAR", values="rate")
    piv = piv.loc[piv.mean(axis=1).sort_values(ascending=False).index]
    pr = pd.read_csv(S / "07_temporal_stability/priority_by_year.csv")
    top = pr.pivot(index="REGION", columns="year", values="in_top_n").reindex(index=piv.index, columns=piv.columns)
    fig, ax = FS.subplots(width=6.2, height=6.4)
    m = FS.heatmap(ax, piv.to_numpy(), vmin=0, vmax=float(np.nanpercentile(piv.to_numpy(), 98)))
    FS.annotate_cells(ax, piv.to_numpy(), "{:,.0f}", 6.2)
    for i in range(top.shape[0]):
        for j in range(top.shape[1]):
            if bool(top.iat[i, j]) if pd.notna(top.iat[i, j]) else False:
                ax.add_patch(plt.Rectangle((j - 0.47, i - 0.45), 0.94, 0.9, fill=False, edgecolor=FS.INK, lw=1.0))
    ax.set_xticks(range(piv.shape[1]), piv.columns.astype(str))
    ax.set_yticks(range(piv.shape[0]), [FS.dept(g) for g in piv.index])
    ax.xaxis.tick_top()
    cb = fig.colorbar(m, ax=ax, fraction=0.035, pad=0.02, extend="max")
    cb.outline.set_visible(False)
    cb.set_label("Registered cases per 100,000 inhabitants")
    cap = (f"Fig. 4. Annual rate of registered cases per 100,000 inhabitants by department, 2018-{piv.columns.max()}, "
           f"ordered by the mean rate. Framed cells: the department is in that year's top-{top_n()} priority list (share of "
           "its cells in the high-load group). 2024-2025 use the labels predicted by the model fitted on 2018-2023. "
           "Rates count registered cases, not victims or unique persons.")
    return fig_entry(fig, "Fig04_rate_heatmap", cap, "RQ1", piv.reset_index())


def m05_counts_vs_rates():
    pc = pd.read_csv(S / "08_recording_intensity/population_comparison.csv")
    if (pc["status"] == "incomplete").any():
        raise FigureNotApplicable(str(pc["reason"].iloc[0]))
    years = sorted(pc["year"].dropna().unique().astype(int))
    code = {"counts_only": 1, "rates_only": 2, "both": 3}
    rank = pc.assign(r=pc["status"].map({"both": 2, "rates_only": 1.5, "counts_only": 1})).groupby("REGION")["r"].sum()
    regs = list(rank.sort_values(ascending=False).index)
    mat = np.full((len(regs), len(years)), np.nan)
    for row in pc.itertuples():
        mat[regs.index(row.REGION), years.index(int(row.year))] = code[row.status]
    from matplotlib.colors import BoundaryNorm, ListedColormap
    fig, ax = FS.subplots(width=4.6, height=4.7)
    cmap = ListedColormap([FS.CAT[0], FS.CAT[1], FS.CAT[2]])
    bg = np.where(np.isnan(mat), 0.0, np.nan)
    FS.heatmap(ax, bg, cmap=ListedColormap([FS.NODATA]), vmin=0, vmax=1)
    FS.heatmap(ax, mat, cmap=cmap, norm=BoundaryNorm([0.5, 1.5, 2.5, 3.5], 3))
    ax.set_xticks(range(len(years)), [str(y) for y in years])
    ax.set_yticks(range(len(regs)), [FS.dept(g) for g in regs])
    jac = pc.groupby("year")["jaccard_year"].first()
    ax.legend(handles=[Patch(color=FS.CAT[0], label="Counts only"), Patch(color=FS.CAT[1], label="Rates only"),
                       Patch(color=FS.CAT[2], label="Both lists")], loc="upper center", bbox_to_anchor=(0.5, -0.06),
              ncol=3, handlelength=1.0)
    cap = (f"Fig. 5. Departments in each year's top-{top_n()} priority list when the same clustering is run on counts of "
           "registered cases and on registered cases per 100,000 inhabitants. Grey: in neither list. Mean Jaccard overlap "
           f"of the two lists: {jac.mean():.2f} (range {jac.min():.2f}-{jac.max():.2f}). Population size, not only "
           "the load of cases, decides which departments are prioritised.")
    return fig_entry(fig, "Fig05_counts_vs_rates", cap, "RQ1", pc)


def m06_cluster_validation():
    comp = pd.read_csv(S / "05_cluster_competition/comparison.csv")
    boot = pd.read_csv(S / "06_partition_validation/bootstrap_silhouette.csv").set_index("algorithm")
    s = pd.read_csv(S / "05_cluster_competition/search.csv")
    nulls = pd.read_csv(S / "06_partition_validation/null_tests.csv").set_index("test")
    col = np.load(S / "06_partition_validation/column_null.npy")
    mat = pd.read_csv(S / "06_partition_validation/ari_matrix.csv").set_index("algorithm")
    k_sel = int(C.read_json(S / "05_cluster_competition/selection.json")["chosen"]["kmeans"]["k"])
    fig, axes = FS.subplots(2, 2, height=5.6)
    a, b, c, d = axes.ravel()

    algs = list(dict.fromkeys(comp["algorithm"]))[::-1]
    splits = (("train", FS.CAT[0], 0.22, "2018-2023 (fit)"), ("validation", FS.CAT[1], 0.0, "2024 (validation)"),
              ("test", FS.CAT[2], -0.22, "2025 (test)"))
    for split_name, colr, dy, lab in splits:
        sub = comp[comp["split"] == split_name].set_index("algorithm").reindex(algs)
        a.scatter(sub["silhouette"], np.arange(len(algs)) + dy, color=colr, s=16, label=lab, zorder=3, linewidths=0)
    for i, al in enumerate(algs):
        if al in boot.index:
            a.plot([boot.loc[al, "ci_low"], boot.loc[al, "ci_high"]], [i + 0.22] * 2, color=FS.INK, lw=0.9, zorder=2)
    a.set_yticks(range(len(algs)), [FS.method(x) for x in algs])
    a.set_xlabel("Silhouette (higher is better)")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, handletextpad=0.2, columnspacing=0.8)
    FS.title(a, "a", "Partition quality by algorithm")

    km = s[s["algorithm"] == "kmeans"]
    b.plot(km["k"], km["train_silhouette"], color=FS.CAT[0], marker="o", ms=3.5)
    chosen = km[km["k"] == k_sel]
    b.scatter(chosen["k"], chosen["train_silhouette"], s=50, facecolor="none", edgecolor=FS.INK, lw=1.0, zorder=4)
    b.set_xticks(km["k"])
    b.set_xlabel("Number of clusters k")
    b.set_ylabel("Silhouette (fit rows)")
    FS.title(b, "b", f"K-Means: k = {k_sel} selected")

    lab_null = np.load(S / "06_partition_validation/label_null.npy")
    obs = float(nulls.loc["column_permutation_refit", "observed"])
    rows_ = (("Label permutation\n(weak null)", lab_null, "label_permutation"),
             ("Feature permutation\nand refit (strong null)", col, "column_permutation_refit"))
    for i, (name_, null, key) in enumerate(rows_[::-1]):
        lo_, hi_ = np.percentile(null, [2.5, 97.5])
        c.hlines(i, null.min(), null.max(), color=FS.GRID, lw=5, zorder=1)
        c.hlines(i, lo_, hi_, color=FS.CAT[0], lw=5, zorder=2)
        c.text(null.max() + 0.008, i, f"p = {nulls.loc[key, 'p_value']:.3f}", va="center", fontsize=6.5)
    c.axvline(obs, color=FS.INK, lw=1.1)
    c.text(obs - 0.004, 1.48, f"Observed {obs:.3f}", ha="right", va="center", fontsize=6.5)
    c.set_yticks([0, 1], [r_[0] for r_ in rows_[::-1]])
    c.set_ylim(-0.6, 1.75)
    c.set_xlim(min(lab_null.min(), 0) - 0.02, obs + 0.03)
    c.set_xlabel("Silhouette")
    c.grid(axis="y", visible=False)
    FS.title(c, "c", "Observed against null models")

    mm = mat.to_numpy(float)
    low = np.where(np.tril(np.ones_like(mm, dtype=bool)), mm, np.nan)
    hm = FS.heatmap(d, low, vmin=0, vmax=1)
    FS.annotate_cells(d, low, "{:.2f}", 6.3)
    d.set_xticks(range(len(mat)), [FS.method(x) for x in mat.index], rotation=90)
    d.set_yticks(range(len(mat)), [FS.method(x) for x in mat.index])
    cb = fig.colorbar(hm, ax=d, fraction=0.05, pad=0.02, shrink=0.9)
    cb.outline.set_visible(False)
    cb.set_label("Adjusted Rand index")
    FS.title(d, "d", "Agreement between algorithms")
    cap = ("Fig. 6. Validation of the territorial partition (clustering features scaled on 2018-2023). (a) Silhouette of "
           "each algorithm and of the transparent quantile classification in the fit, validation and test years; black "
           "segment: 95 % bootstrap interval of the fit silhouette. (b) K-Means silhouette by number of clusters; circled: "
           "the selected k. (c) Observed silhouette against two null distributions: labels shuffled on fixed points (weak "
           "null) and each feature permuted independently before refitting K-Means (strong null, keeps every marginal "
           "distribution); grey: full range, blue: central 95 % of the replicates. (d) Adjusted Rand index between "
           "partitions on the fit rows (0 = chance agreement, 1 = identical).")
    return fig_entry(fig, "Fig06_cluster_validation", cap, "RQ2", comp)


def m07_stability():
    st = pd.read_csv(S / "07_temporal_stability/stress_tests.csv")
    ab = pd.read_csv(S / "08_recording_intensity/ablation.csv")
    ann = pd.read_csv(S / "07_temporal_stability/annual_models.csv")
    comp = pd.read_csv(S / "07_temporal_stability/composition_drift.csv")
    vc = C.CONFIG["validation"]
    stress_names = {"T1_bootstrap": "Bootstrap resample",
                    "T2_uniform_30pct": f"Add {100 * vc['stress_contamination']:.0f} % uniform points",
                    "T3_noise_0.3sd": f"Gaussian noise ({vc['stress_noise_sd']} SD)",
                    "T4_drop5_median": f"{100 * vc['stress_drop']:.0f} % of values set to median"}
    fig, (a, b, c) = FS.subplots(1, 3, height=3.0, gridspec_kw={"width_ratios": [1.3, 1, 1.05]})
    g = st.groupby("test")["ari_real_rows"].agg(m="mean", lo=lambda v: np.percentile(v, 2.5),
                                                hi=lambda v: np.percentile(v, 97.5))
    ab2 = ab[ab["configuration"] != "baseline"].sort_values("ari_test_vs_primary")
    gg = g.iloc[::-1]
    na, ns = len(ab2), len(gg)
    y_ab = np.arange(na)
    y_st = np.arange(na + 1, na + 1 + ns)
    a.hlines(y_ab, 0, ab2["ari_test_vs_primary"], color=FS.GRID, lw=1.6)
    a.scatter(ab2["ari_test_vs_primary"], y_ab, color=FS.CAT[0], s=16, zorder=3, linewidths=0)
    a.hlines(y_st, gg["lo"], gg["hi"], color=FS.INK, lw=0.9)
    a.scatter(gg["m"], y_st, color=FS.CAT[1], s=16, zorder=3, linewidths=0)
    ticks = list(y_ab) + [na] + list(y_st) + [na + 1 + ns]
    labels = ([FS.feature(x) for x in ab2["configuration"]] + ["Feature removed (2025 rows)"]
              + [stress_names.get(t, t) for t in gg.index] + ["Perturbation of the fit rows"])
    a.set_yticks(ticks, labels)
    for t_ in (a.get_yticklabels()[na], a.get_yticklabels()[-1]):
        t_.set_fontweight("bold")
    a.set_xlim(0, 1.02)
    a.set_ylim(-0.6, na + ns + 1.5)
    a.set_xlabel("ARI with the primary partition")
    a.grid(axis="y", visible=False)
    FS.title(a, "a", "Robustness")

    b.plot(ann["year"], ann["ari_vs_primary"], color=FS.CAT[0], marker="o", ms=3.5)
    b.set_ylim(0, 1.05)
    b.set_xticks([y_ for y_ in ann["year"] if y_ % 2 == 0])
    b.set_xlim(ann["year"].min() - 0.5, ann["year"].max() + 0.5)     # keep the first year label off the y labels
    b.set_ylabel("ARI with the primary partition")
    b.set_xlabel("Year fitted alone")
    FS.title(b, "b", "Annual refits")

    c.plot(comp["year"], comp["high_share_pct"], color=FS.CAT[1], marker="o", ms=3.5, label="All types")
    c.plot(comp["year"], comp["high_share_pct_fixed_types"], color=FS.CAT[0], marker="s", ms=3.2,
           label="Stable types")
    c.set_xticks([y_ for y_ in comp["year"] if y_ % 2 == 0])
    c.set_xlim(comp["year"].min() - 0.5, comp["year"].max() + 0.5)
    c.set_ylim(0, max(comp["high_share_pct"].max(), comp["high_share_pct_fixed_types"].max()) * 1.25)
    c.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    c.set_ylabel("Cells in the high-load group")
    c.set_xlabel("Year")
    c.legend(loc="lower right", handlelength=1.4)
    FS.title(c, "c", "Retired types")
    cap = ("Fig. 7. Stability of the primary K-Means partition. (a) Adjusted Rand index (ARI) with the primary labels after "
           "removing one feature (2025 rows) and under four perturbations of the fit rows (mean and 95 % range over "
           "replicates). (b) ARI between K-Means fitted on each year alone and the primary partition. (c) Share of cells "
           "in the high-load group with all types and with only the types recorded every year (stable types); the gap before 2020 is the "
           "effect of the retired categories, not a change in violence.")
    return fig_entry(fig, "Fig07_stability", cap, "RQ3", ab)


def m08_forecast_national():
    mon = pd.read_csv(S / "03_descriptives/type_monthly_national.csv", parse_dates=["DATE"])
    nat = mon.groupby("DATE")["TOTAL_CASOS"].sum()
    q = pd.read_parquet(S / "12_forecast_models/predictions.parquet")
    h = q[(q["protocol"] == "H1") & q["scored"]]
    agg = h.groupby(["DATE", "method"])["y_pred"].sum().unstack()
    met = pd.read_csv(S / "12_forecast_models/metrics.csv")
    test_year = str(C.CONFIG["split"]["test_year"])
    t = met[(met["protocol"] == "H1") & (met["period"].astype(str) == test_year)].set_index("method")["mae"]
    learners = [m for m in ("ridge", "lasso", "random_forest", "xgboost", "lightgbm") if m in t.index]
    base = [m for m in t.index if m not in learners]
    best_l, best_b = t[learners].idxmin(), t[base].idxmin()
    now = pd.read_csv(S / "13_forecast_uncertainty/nowcast_check.csv", parse_dates=["DATE"])
    sel = now[now["selected"]].sort_values("DATE")
    f26 = pd.read_csv(S / "13_forecast_uncertainty/forecast_2026.csv", parse_dates=["DATE"])
    ai = C.read_json(S / "13_forecast_uncertainty/annual_interval.json")

    fig, ax = FS.subplots(height=3.0)
    lo = pd.Timestamp(f"{int(test_year) - 4}-01-01")
    nat = nat[nat.index >= lo]
    v0, v1 = pd.Timestamp(f"{int(test_year) - 1}-01-01"), pd.Timestamp(f"{test_year}-01-01")
    n0, n1 = pd.Timestamp(f"{int(test_year) + 1}-01-01"), pd.Timestamp(f"{int(test_year) + 1}-12-31")
    for x0, x1, lab in ((v0, v1, "Validation"), (v1, n0, "Test"), (n0, n1, "Issued forecasts")):
        ax.axvspan(x0, x1, color="#f4f3f0" if lab != "Test" else "#ebeae6", lw=0, zorder=0)
        ax.text(x0 + (x1 - x0) / 2, 1.0, f"{lab} ({x0.year})", transform=ax.get_xaxis_transform(), ha="center",
                va="bottom", fontsize=6.5)
    ax.plot(nat.index, nat.to_numpy(), color=FS.INK, lw=1.3, label="Observed")
    ax.plot(agg.index, agg[best_l], color=FS.CAT[0], lw=1.1, label=f"{FS.method(best_l)}, one month ahead")
    ax.plot(agg.index, agg[best_b], color=FS.CAT[1], lw=1.1, ls=(0, (3, 1.5)), label=f"{FS.method(best_b)}, one month ahead")
    ax.fill_between(sel["DATE"], sel["low_same_horizon"], sel["high_same_horizon"], color=FS.CAT[2], alpha=0.25, lw=0,
                    label="95 % interval, issued Dec 2025")
    ax.plot(sel["DATE"], sel["forecast"], color=FS.CAT[2], lw=1.2, marker="o", ms=2.5,
            label=f"{FS.method(sel['method'].iloc[0])}, issued Dec 2025")
    ax.plot(f26["DATE"], f26["forecast"], color=FS.CAT[2], lw=1.2, ls=(0, (3, 1.5)),
            label=f"{FS.method(f26['method'].iloc[0])}, issued {pd.Timestamp(str(f26['issued'].iloc[0]) + '-01'):%b %Y}")
    ax.yaxis.set_major_formatter(KFMT)
    ax.set_ylim(0, nat.max() * 1.15)
    ax.set_xlim(lo, n1)
    ax.set_ylabel("Registered cases per month")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    cap = (f"Fig. 8. National monthly registered cases and forecasts. Observed series (black); one-month-ahead forecasts "
           f"in the validation ({int(test_year) - 1}) and test ({test_year}) years of the learner and of the reference rule "
           f"with the lowest test MAE per cell, summed over cells; forecasts issued in December {test_year} for "
           f"January-March {int(test_year) + 1} with 95 % intervals and the forecast issued in "
           f"{pd.Timestamp(str(f26['issued'].iloc[0]) + '-01'):%B %Y} for "
           f"the rest of the year. Annual total {int(test_year) + 1}: {ai['bias_corrected']:,.0f} "
           f"(95 % interval {ai['block_interval'][0]:,.0f}-{ai['block_interval'][1]:,.0f}); the total depends on the "
           f"method by {ai['method_dependence_pct']:.1f} %.")
    data = agg[[best_l, best_b]].reset_index().merge(nat.rename("observed").reset_index(), on="DATE", how="outer")
    return fig_entry(fig, "Fig08_forecast_national", cap, "RQ6", data)


def m09_forecast_matrix():
    ft = pd.read_csv(S / "14_statistical_inference/forecast_tests.csv")
    learners = list(dict.fromkeys(ft["learner"]))
    bases = list(dict.fromkeys(ft["baseline"]))
    lim = float(np.nanmax(np.abs(ft["relative_pct"]))) if len(ft) else 1.0
    lim = np.ceil(lim / 10) * 10
    fig, axes = FS.subplots(1, 2, height=2.75)
    hm = None
    for ax, proto, ttl, letter in zip(axes, ("H1", "MS"), ("One month ahead, 2025", "Up to 12 months ahead"), "ab"):
        d = ft[ft["protocol"] == proto]
        val = d.pivot(index="learner", columns="baseline", values="relative_pct").reindex(index=learners, columns=bases)
        dec = d.pivot(index="learner", columns="baseline", values="decision").reindex(index=learners, columns=bases)
        hm = FS.heatmap(ax, val.to_numpy(), cmap=FS.DIV, vmin=-lim, vmax=lim)
        for i in range(val.shape[0]):
            for j in range(val.shape[1]):
                v = val.iat[i, j]
                if pd.notna(v):
                    mark = {"supported": "*", "contradicted": "†"}.get(dec.iat[i, j], "")
                    ax.text(j, i, f"{FS.signed(v)} %{mark}", ha="center", va="center", fontsize=6.5)
        ax.set_xticks(range(len(bases)), [FS.wrap(FS.method(b), 10) for b in bases])
        ax.set_yticks(range(len(learners)), [FS.method(x) for x in learners] if letter == "a" else [""] * len(learners))
        FS.title(ax, letter, ttl)
    cb = fig.colorbar(hm, ax=axes, fraction=0.03, pad=0.015)
    cb.outline.set_visible(False)
    cb.set_label("MAE change of the learner (%)")
    cap = ("Fig. 9. Machine-learning learners against simple reference rules on identical cells and months. Each cell: "
           "relative change in mean absolute error of the learner (row) against the rule (column); negative (blue) = the "
           "learner is better. * learner better and † learner worse after Holm correction of a month-block bootstrap "
           "test; no mark: no difference detected. (a) One-month-ahead forecasts in the test year 2025. (b) Forecasts up "
           "to 12 months ahead from the rolling December origins 2021-2024.")
    return fig_entry(fig, "Fig09_forecast_matrix", cap, "RQ6", ft)


def m10_uncertainty():
    conf = pd.read_csv(S / "13_forecast_uncertainty/conformal_cells.csv")
    ann = pd.read_csv(S / "03_descriptives/annual_totals.csv")
    cov = pd.read_csv(S / "13_forecast_uncertainty/annual_coverage.csv")
    ai = C.read_json(S / "13_forecast_uncertainty/annual_interval.json")
    fig, (a, b) = FS.subplots(1, 2, height=2.9, gridspec_kw={"width_ratios": [1, 1.35]})
    groups = [("small", "Small cells"), ("medium", "Medium cells"), ("large", "Large cells"), ("all", "All cells")]
    y = np.arange(len(groups))[::-1]
    for j, (score, name, mk) in enumerate((("absolute", "Constant width", "o"), ("scaled", "Width scaled by cell size", "s"))):
        v = conf[conf["score"] == score].set_index("group").reindex([g for g, _ in groups])["coverage_pct"]
        a.scatter(v, y + (0.12 if j == 0 else -0.12), color=FS.CAT[j], marker=mk, s=18, label=name, zorder=3, linewidths=0)
    nominal = float(conf["nominal_pct"].iloc[0])
    a.axvline(nominal, color=FS.INK, lw=0.8, ls=(0, (3, 2)))
    a.text(nominal, len(groups) - 0.45, f" Nominal {nominal:.0f} %", fontsize=6.3, ha="left", va="bottom")
    a.set_yticks(y, [n for _, n in groups])
    lo = min(75.0, float(conf["coverage_pct"].min()) - 3)
    a.set_xlim(lo, 101.5)
    a.set_ylim(-0.6, len(groups) - 0.1)
    a.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    a.set_xlabel("Empirical coverage in 2025")
    a.grid(axis="y", visible=False)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    FS.title(a, "a", "Cell intervals")

    full = ann[ann["complete_year"]]
    b.plot(cov["target_year"], cov["observed"], color=FS.INK, marker="o", ms=3, lw=1.2, label="Observed eligible subtotal")
    for j, r in enumerate(cov.itertuples()):
        b.vlines(r.target_year - 0.1, r.block_low, r.block_high, color=FS.CAT[2], lw=3.2,
                 label="Block 95 % range" if j == 0 else None)
        b.vlines(r.target_year + 0.1, r.independent_low, r.independent_high, color=FS.CAT[1], lw=3.2,
                 label="Independent-cell 95 % range" if j == 0 else None)
        b.scatter([r.target_year], [r.bias_corrected], marker="D", color=FS.INK, s=12, zorder=4, linewidths=0,
                  label="Bias-adjusted forecast subtotal" if j == 0 else None)
    yr = int(C.CONFIG["split"]["nowcast_year"])
    b.vlines(yr - 0.1, *ai["block_interval"], color=FS.CAT[2], lw=3.2)
    b.vlines(yr + 0.1, *ai["independent_interval"], color=FS.CAT[1], lw=3.2)
    b.scatter([yr], [ai["bias_corrected"]], marker="D", color=FS.INK, s=12, zorder=4, linewidths=0)
    b.yaxis.set_major_formatter(KFMT)
    b.set_xticks(list(cov["target_year"]) + [yr], [str(v) for v in cov["target_year"]] + [f"{yr}*"])
    b.set_ylabel("Cases in the stated forecast universe")
    b.grid(axis="x", visible=False)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    FS.title(b, "b", "Annual forecast subtotals")
    n_in = int(cov["observed_in_block"].sum())
    cap = (f"Fig. 10. Uncertainty of the forecasts. (a) Empirical coverage in 2025 of 95 % split-conformal intervals per cell "
           "calibrated on 2024, by tercile of cell size, with a constant width and with a width scaled by cell size. "
           f"The method was selected in 2023, before calibration. (b) Observed eligible annual subtotals and, for 2023-2025, "
           f"the corresponding subtotal forecast in the previous December with nominal 95 % ranges "
           f"calibrated only on earlier years: month-block bootstrap of national errors (green) and independent cell errors "
           f"(orange, the original manuscript's approach); {n_in} of {len(cov)} observed totals fall inside the block "
           f"interval. *{yr}: all observed January-March plus eligible-pair forecasts issued in March for April-December; "
           "unpredicted future pairs are excluded. These ranges do not establish operational coverage.")
    return fig_entry(fig, "Fig10_uncertainty", cap, "RQ7", cov)


# ============================================================================ supplementary figures
def s01_seasonality():
    seas = pd.read_csv(S / "03_descriptives/seasonality.csv")
    piv = seas.pivot(index="MONTH", columns="YEAR", values="share_of_year") * 100
    fig, ax = FS.subplots(width=5.4, height=3.9)
    m = FS.heatmap(ax, piv.to_numpy(), vmin=float(np.floor(piv.min().min())), vmax=float(np.ceil(piv.max().max())))
    FS.annotate_cells(ax, piv.to_numpy(), "{:.1f}", 6.3)
    ax.set_xticks(range(piv.shape[1]), piv.columns.astype(str))
    ax.set_yticks(range(12), MONTHS)
    ax.xaxis.tick_top()
    cb = fig.colorbar(m, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("Share of the year's cases (%)")
    cap = ("Fig. S1. Seasonality: percentage of each year's registered cases that falls in each month. Shares remove the "
           "change in level between years; April-June 2020 reflect the national COVID-19 lockdown.")
    return fig_entry(fig, "FigS01_seasonality", cap, "RQ0", seas, "supplementary")


def s02_load_distribution():
    feats = pd.read_parquet(S / "04_features_split/features.parquet")
    nulls = pd.read_csv(S / "06_partition_validation/null_tests.csv").set_index("test")
    tr = feats[feats["SPLIT"] == "train"]
    x = np.log10(tr["LOAD"].clip(lower=1e-3))
    fig, ax = FS.subplots(width=FS.HALF + 1.2, height=2.6)
    ax.hist(x, bins=50, color=FS.CAT[0], lw=0)
    ax.set_xlabel(f"Monthly cell load, log10 ({load_unit()})")
    ax.set_ylabel("Cells (2018-2023)")
    ax.grid(axis="x", visible=False)
    row = nulls.loc["gmm_1_vs_2_log_rate"]
    FS.title(ax, None, f"BIC(1 component) \u2212 BIC(2 components) = {row['observed']:,.0f}")
    cap = ("Fig. S2. Distribution of the monthly cell load in the fit years (log scale). A large BIC difference favours two "
           "Gaussian components on the log load, but the distribution shows no clearly separated regimes.")
    return fig_entry(fig, "FigS02_load_distribution", cap, "RQ2", pd.DataFrame({"log10_load": x}), "supplementary")


def s03_pca():
    var = pd.read_csv(S / "04_features_split/pca_variance.csv")
    load = pd.read_csv(S / "04_features_split/pca_loadings.csv")
    fig, (a, b) = FS.subplots(1, 2, height=2.7)
    xs = np.arange(len(var))
    a.bar(xs, var["explained_pct"], color=FS.CAT[0], width=0.6, label="Component")
    a.plot(xs, var["cumulative_pct"], color=FS.INK, lw=1.0, marker="o", ms=3, label="Cumulative")
    a.set_xticks(xs, var["component"])
    a.set_ylim(0, 108)
    a.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    a.set_ylabel("Explained variance")
    a.grid(axis="x", visible=False)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    FS.title(a, "a", "Explained variance")
    y = np.arange(len(load))[::-1]
    b.barh(y + 0.19, load["PC1"], height=0.36, color=FS.CAT[0], label="PC1")
    b.barh(y - 0.19, load["PC2"], height=0.36, color=FS.CAT[1], label="PC2")
    b.set_yticks(y, [FS.feature(f) for f in load["feature"]])
    b.axvline(0, color=FS.MUTED, lw=0.6)
    b.set_xlabel("Loading")
    b.grid(axis="y", visible=False)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    FS.title(b, "b", "Loadings")
    cap = ("Fig. S3. Principal components of the standardised clustering features, fitted on 2018-2023 only. (a) Variance "
           "explained by each component and cumulative. (b) Loadings of the first two components.")
    return fig_entry(fig, "FigS03_pca", cap, "RQ0", load, "supplementary")


def s04_algorithm_metrics():
    comp = pd.read_csv(S / "05_cluster_competition/comparison.csv")
    algs = list(dict.fromkeys(comp["algorithm"]))[::-1]
    fig, axes = FS.subplots(1, 3, height=2.7, sharey=True)
    splits = (("train", FS.CAT[0], 0.22, "2018-2023 (fit)"), ("validation", FS.CAT[1], 0.0, "2024 (validation)"),
              ("test", FS.CAT[2], -0.22, "2025 (test)"))
    for ax, metric, ttl, letter in zip(axes, ("silhouette", "dbi", "ch"),
                                       ("Silhouette", "Davies-Bouldin", "Calinski-Harabasz"), "abc"):
        ax.set_xlabel("Lower is better" if metric == "dbi" else "Higher is better")
        for split_name, colr, dy, lab in splits:
            sub = comp[comp["split"] == split_name].set_index("algorithm").reindex(algs)
            ax.scatter(sub[metric], np.arange(len(algs)) + dy, color=colr, s=14, label=lab, zorder=3, linewidths=0)
        ax.set_yticks(range(len(algs)), [FS.method(a) for a in algs])
        ax.grid(axis="y", visible=False)
        FS.title(ax, letter, ttl)
    axes[2].xaxis.set_major_formatter(KFMT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3)
    cap = ("Fig. S4. Internal metrics of the five clustering families and of the quantile classification in the fit, "
           "validation and test years. DBSCAN metrics exclude noise points. Calinski-Harabasz grows with the number of "
           "rows, so it is comparable only within a period.")
    return fig_entry(fig, "FigS04_algorithm_metrics", cap, "RQ2", comp, "supplementary")


def s05_k_selection():
    s = pd.read_csv(S / "05_cluster_competition/search.csv")
    km = s[s["algorithm"] == "kmeans"]
    k = int(C.read_json(S / "05_cluster_competition/selection.json")["chosen"]["kmeans"]["k"])
    fig, axes = FS.subplots(1, 3, height=2.3)
    for ax, col, t, letter in zip(axes, ("train_silhouette", "train_dbi", "train_ch"),
                                  ("Silhouette (higher is better)", "Davies-Bouldin (lower is better)",
                                   "Calinski-Harabasz (higher is better)"), "abc"):
        t = t.replace(" (", "\n(")
        ax.plot(km["k"], km[col], marker="o", ms=3, color=FS.CAT[0])
        ax.axvline(k, color=FS.MUTED, ls=(0, (3, 2)), lw=0.8)
        ax.set_xticks(km["k"])
        ax.set_xlabel("Number of clusters k")
        ax.grid(axis="x", visible=False)
        FS.title(ax, letter, t)
    axes[2].yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
    axes[2].yaxis.set_major_formatter(KFMT)
    ch = C.read_json(S / "05_cluster_competition/selection.json")["chosen"]["kmeans"]
    best = {"silhouette": int(km.loc[km["train_silhouette"].idxmax(), "k"]), "Davies-Bouldin": int(ch.get("k_by_dbi", k)),
            "Calinski-Harabasz": int(ch.get("k_by_ch", k))}
    agree = [n for n, v in best.items() if v == k]
    other = [f"{n} prefers k = {v}" for n, v in best.items() if v != k]
    cap = (f"Fig. S5. K-Means internal criteria by number of clusters on the fit rows. Dashed line: selected k = {k}, "
           f"the best value by {' and '.join(agree) if agree else 'no criterion'}"
           + (f"; {', '.join(other)}" if other else "") + f" (grid {int(km['k'].min())}-{int(km['k'].max())}).")
    return fig_entry(fig, "FigS05_k_selection", cap, "RQ2", km, "supplementary")


def s06_partition():
    sc = pd.read_parquet(S / "04_features_split/pca_scores.parquet")
    lab = pd.read_parquet(S / "05_cluster_competition/labels.parquet")
    df = sc.merge(lab[["ROW", "HIGH"]], on="ROW")
    fig, axes = FS.subplots(1, 2, height=2.9, sharex=True, sharey=True)
    for ax, (split_name, ttl), letter in zip(axes, (("train", "2018-2023 (fit)"), ("test", "2025 (test, unseen)")), "ab"):
        d = df[df["SPLIT"] == split_name]
        for h, colr, name in ((0, FS.LOW, "Rest"), (1, FS.HIGH, "High load")):
            m = d["HIGH"] == h
            ax.scatter(d.loc[m, "PC1"], d.loc[m, "PC2"], s=1.5, alpha=0.35, color=colr, linewidths=0, rasterized=True,
                       label=f"{name} ({100 * m.mean():.1f} %)")
        ax.set_xlabel("PC1")
        leg = ax.legend(loc="lower right", markerscale=5, handletextpad=0.2)
        for hnd in leg.legend_handles:
            hnd.set_alpha(1)
        FS.title(ax, letter, ttl)
    axes[0].set_ylabel("PC2")
    cap = (f"Fig. S6. Primary K-Means partition ({load_unit()}) on the first two principal components, fitted on 2018-2023 "
           "and applied unchanged to 2025. Percentages: share of cells in each group.")
    return fig_entry(fig, "FigS06_partition", cap, "RQ2", df.sample(min(len(df), 5000), random_state=C.SEED),
                     "supplementary")


def s07_null_models():
    nulls = pd.read_csv(S / "06_partition_validation/null_tests.csv").set_index("test")
    col = np.load(S / "06_partition_validation/column_null.npy")
    lab = np.load(S / "06_partition_validation/label_null.npy")
    obs = float(nulls.loc["column_permutation_refit", "observed"])
    fig, axes = FS.subplots(1, 2, height=2.5)
    for ax, null, ttl, key, letter in ((axes[0], lab, "Label permutation (weak null)", "label_permutation", "a"),
                                       (axes[1], col, "Feature permutation and refit (strong null)",
                                        "column_permutation_refit", "b")):
        ax.hist(null, bins=30, color=FS.CAT[0], lw=0)
        span = float(np.ptp(null)) or 0.01
        ax.set_xlim(null.min() - 0.25 * span, null.max() + 0.25 * span)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
        ax.annotate(f"Observed {obs:.3f}\n(off scale)\np = {nulls.loc[key, 'p_value']:.3f}", xy=(1.0, 0.92),
                    xycoords="axes fraction", xytext=(-4, 0), textcoords="offset points", ha="right", va="top",
                    fontsize=6.5)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_xlabel("Silhouette under the null")
        ax.set_ylabel("Replicates")
        ax.grid(axis="x", visible=False)
        FS.title(ax, letter, ttl)
    cap = ("Fig. S7. Null distributions of the silhouette, zoomed on the replicates; the observed value lies far to the right "
           "of every replicate. (a) Shuffling labels on fixed points: "
           "any non-trivial partition beats it. (b) Permuting each feature independently and refitting K-Means: keeps "
           "every marginal distribution, so it tests whether the partition reflects joint structure.")
    data = pd.DataFrame({"null": np.r_[["label"] * len(lab), ["column"] * len(col)], "silhouette": np.r_[lab, col]})
    return fig_entry(fig, "FigS07_null_models", cap, "RQ2", data, "supplementary")


def s08_high_share():
    pr = pd.read_csv(S / "07_temporal_stability/priority_by_year.csv")
    piv = pr.pivot(index="REGION", columns="year", values="high_share") * 100
    piv = piv.loc[piv.mean(axis=1).sort_values(ascending=False).index]
    top = pr.pivot(index="REGION", columns="year", values="in_top_n").loc[piv.index]
    fig, ax = FS.subplots(width=6.0, height=6.4)
    m = FS.heatmap(ax, piv.to_numpy(float), vmin=0, vmax=100)
    FS.annotate_cells(ax, piv.to_numpy(float), "{:.0f}", 6.2)
    for i in range(top.shape[0]):
        for j in range(top.shape[1]):
            if bool(top.iat[i, j]):
                ax.add_patch(plt.Rectangle((j - 0.47, i - 0.45), 0.94, 0.9, fill=False, edgecolor=FS.INK, lw=1.0))
    ax.set_xticks(range(piv.shape[1]), piv.columns.astype(str))
    ax.set_yticks(range(piv.shape[0]), [FS.dept(r) for r in piv.index])
    ax.xaxis.tick_top()
    cb = fig.colorbar(m, ax=ax, fraction=0.035, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("Cells in the high-load group (%)")
    cap = (f"Fig. S8. Percentage of each department's cells (type x month) assigned to the high-load group per year; framed "
           f"cells form the year's top-{top_n()} priority list. 2024-2025 use the labels predicted by the 2018-2023 model.")
    return fig_entry(fig, "FigS08_high_share", cap, "RQ3", pr, "supplementary")


def s09_explainability():
    cons = pd.read_csv(S / "09_explainability/importance_consensus.csv").sort_values("consensus")
    fid = C.read_json(S / "09_explainability/surrogate_fidelity.json")
    fig, ax = FS.subplots(width=FS.HALF + 1.4, height=3.0)
    y = np.arange(len(cons))
    for j, (col, name) in enumerate((("shap", "SHAP"), ("permutation", "Permutation"), ("impurity", "Impurity"))):
        ax.barh(y + (1 - j) * 0.26, cons[col], height=0.25, color=FS.CAT[j], label=name)
    ax.set_yticks(y, [FS.feature(f) for f in cons["feature"]])
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Normalised importance (maximum = 1)")
    ax.grid(axis="y", visible=False)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="lower right")
    cap = (f"Fig. S9. What drives membership of the high-load group: attribution of a surrogate random forest that "
           f"reproduces the K-Means labels (fidelity {fid['fidelity_train_pct']:.2f} % in-sample, "
           f"{fid['fidelity_val_pct']:.2f} % on 2025). Department and type codes test whether identity adds to the load.")
    return fig_entry(fig, "FigS09_explainability", cap, "RQ4", cons, "supplementary")


def s10_moran():
    loc = pd.read_csv(S / "10_spatial/local_indicators.csv")
    mg = pd.read_csv(S / "10_spatial/moran_global.csv")
    k = C.CONFIG["spatial"]["main_k"]
    r = mg[(mg["period"] == "2018-2023") & (mg["k"] == k)].iloc[0]
    fig, ax = FS.subplots(width=5.2, height=4.0)
    sig = loc["lisa_significant"].astype(bool)
    ax.scatter(loc.loc[~sig, "z"], loc.loc[~sig, "spatial_lag"], color=FS.CAT[0], s=18, zorder=3, linewidths=0,
               label="Not significant")
    ax.scatter(loc.loc[sig, "z"], loc.loc[sig, "spatial_lag"], color=FS.CAT[1], s=22, zorder=3, linewidths=0,
               label="Local indicator p < 0.05")
    ax.axhline(0, color=FS.MUTED, lw=0.6)
    ax.axvline(0, color=FS.MUTED, lw=0.6)
    xs = np.linspace(loc["z"].min(), loc["z"].max(), 10)
    ax.plot(xs, float(r["moran_I"]) * xs, color=FS.INK, lw=0.8, ls=(0, (3, 2)))
    ax.set_xlabel("Standardised 2018-2023 mean load")
    ax.set_ylabel("Spatial lag of the load")
    ax.margins(x=0.12, y=0.12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    FS.freeze(fig)
    FS.place_labels(ax, loc["z"].to_numpy(), loc["spatial_lag"].to_numpy(), [FS.dept(g) for g in loc["REGION"]],
                    fontsize=6.0, with_halo=True)
    cap = (f"Fig. S10. Moran scatter plot of the 2018-2023 mean load ({load_unit()}) with {k}-nearest-neighbour weights "
           f"between departmental capitals; dashed slope: global Moran's I = {r['moran_I']:.3f} (p = {r['p_value']:.3f}; "
           f"expected value under no autocorrelation {FS.signed(-1 / (len(loc) - 1), '{:.3f}')} for {len(loc)} units).")
    return fig_entry(fig, "FigS10_moran", cap, "RQ5", loc, "supplementary")


def s11_equity():
    al = pd.read_csv(S / "11_equity/alignment.csv")
    eq = pd.read_csv(S / "11_equity/equity_tests.csv").set_index("variable")
    fig, (a, b) = FS.subplots(1, 2, height=4.2, gridspec_kw={"width_ratios": [1, 1]})
    d = al[al["variable"] == "REGION"].sort_values("high_share")
    a.barh(np.arange(len(d)), 100 * d["high_share"], color=FS.HIGH, height=0.66)
    for i, v in enumerate(100 * d["high_share"]):
        a.text(v + 1, i, f"{v:.0f}", va="center", fontsize=6.0)
    a.set_yticks(np.arange(len(d)), [FS.dept(g) for g in d["group"]])
    a.set_xlim(0, 100)
    a.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    a.set_xlabel("2025 cells in the high-load group")
    a.grid(axis="y", visible=False)
    FS.title(a, "a", "By department")
    t = al[al["variable"] == "MODALIDAD"].sort_values("high_share")
    b.barh(np.arange(len(t)), 100 * t["high_share"], color=FS.HIGH, height=0.55)
    for i, v in enumerate(100 * t["high_share"]):
        b.text(v + 1, i, f"{v:.0f}", va="center", fontsize=6.0)
    b.set_yticks(np.arange(len(t)), [FS.wrap(FS.mtype(g), 22) for g in t["group"]])
    b.set_xlim(0, 100)
    b.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    b.set_xlabel("2025 cells in the high-load group")
    b.grid(axis="y", visible=False)
    FS.title(b, "b", "By type of violence")
    cap = (f"Fig. S11. Assignment to the high-load group in 2025. Cramér's V: department "
           f"{eq.loc['REGION', 'cramers_v']:.2f} (conditional on load quintile "
           f"{eq.loc['REGION', 'cramers_v_conditional_on_rate_quintile']:.2f}); type {eq.loc['MODALIDAD', 'cramers_v']:.2f} "
           f"({eq.loc['MODALIDAD', 'cramers_v_conditional_on_rate_quintile']:.2f}). Types with no cell in 2025 are not shown.")
    return fig_entry(fig, "FigS11_equity", cap, "RQ5", al, "supplementary")


def s12_forecast_tests():
    ft = pd.read_csv(S / "14_statistical_inference/forecast_tests.csv")
    fig, axes = FS.subplots(1, 2, height=5.4, sharey=False)
    for ax, proto, ttl, letter in zip(axes, ("H1", "MS"), ("1 month ahead", "Up to 12 months"), "ab"):
        d = ft[ft["protocol"] == proto].copy()
        d["label"] = d["learner"].map(FS.method) + " vs " + d["baseline"].map(FS.method)
        d = d.sort_values("mae_difference", ascending=False)
        y = np.arange(len(d))
        cols = [FS.CAT[2] if s_ == "supported" else (FS.CAT[1] if s_ == "contradicted" else FS.NEUTRAL)
                for s_ in d["decision"]]
        ax.hlines(y, d["ci_low"], d["ci_high"], color=FS.INK, lw=0.7)
        ax.scatter(d["mae_difference"], y, color=cols, s=14, zorder=3, linewidths=0)
        ax.axvline(0, color=FS.MUTED, lw=0.6)
        ax.set_yticks(y, d["label"], fontsize=6.2)
        ax.set_ylim(-0.7, len(d) - 0.3)
        ax.set_xlabel("MAE difference (cases)")
        ax.grid(axis="y", visible=False)
        FS.title(ax, letter, ttl)
    handles = [Line2D([], [], marker="o", ls="", color=c_, ms=4, label=lab) for c_, lab in
               ((FS.CAT[2], "Learner better (Holm)"), (FS.CAT[1], "Learner worse (Holm)"), (FS.NEUTRAL, "Not detected"))]
    fig.legend(handles=handles, loc="outside lower center", ncol=3)
    cap = ("Fig. S12. Difference in mean absolute error (learner minus rule) between each learner and each reference rule "
           "on identical cells, "
           "with 95 % month-block bootstrap intervals; the colour gives the decision after Holm correction. (a) One month "
           "ahead in 2025. (b) Up to 12 months ahead from the rolling December origins.")
    return fig_entry(fig, "FigS12_forecast_tests", cap, "RQ6", ft, "supplementary")


def s13_errors_by_department():
    bg = pd.read_csv(S / "12_forecast_models/metrics_by_group.csv")
    d = bg[(bg["protocol"] == "H1") & (bg["group_type"] == "REGION")]
    best = d.sort_values("mae").groupby(["group", "kind"]).first().reset_index()
    piv = best.pivot(index="group", columns="kind", values="mae").sort_values("baseline")
    meth = best.pivot(index="group", columns="kind", values="method").loc[piv.index]
    fig, ax = FS.subplots(width=5.0, height=5.0)
    y = np.arange(len(piv))
    ax.hlines(y, piv[["model", "baseline"]].min(axis=1), piv[["model", "baseline"]].max(axis=1), color=FS.GRID, lw=2)
    ax.scatter(piv["baseline"], y, color=FS.CAT[0], s=16, label="Best reference rule", zorder=3, linewidths=0)
    ax.scatter(piv["model"], y, color=FS.CAT[1], s=16, label="Best learner", zorder=4, linewidths=0)
    ax.set_yticks(y, [FS.dept(g) for g in piv.index])
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    ax.set_xlabel("MAE per cell in 2025, one month ahead (cases, log scale)")
    ax.set_ylim(-0.7, len(piv) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    cap = ("Fig. S13. Lowest mean absolute error of a learner and of a reference rule in each department (2025, one month "
           "ahead, same cells). Where the orange point lies left of the blue one, a learner helps in that department.")
    data = piv.reset_index().merge(meth.reset_index(), on="group", suffixes=("_mae", "_method"))
    return fig_entry(fig, "FigS13_errors_by_department", cap, "RQ6", data, "supplementary")


def s14_legacy_protocol():
    leg = pd.read_csv(S / "12_forecast_models/legacy_protocol_metrics.csv").sort_values("mae", ascending=False)
    fig, ax = FS.subplots(width=FS.HALF + 1.0, height=2.5)
    y = np.arange(len(leg))
    nohist = leg["information"].astype(str).str.contains("no history")
    ax.barh(y, leg["mae"], color=[FS.CAT[1] if n else FS.CAT[0] for n in nohist], height=0.6)
    for i, v in enumerate(leg["mae"]):
        ax.text(v + leg["mae"].max() * 0.01, i, f"{v:.1f}", va="center", fontsize=6.3)
    ax.set_yticks(y, [FS.method(m) for m in leg["method"]])
    ax.set_xlim(0, leg["mae"].max() * 1.15)
    ax.set_xlabel("MAE (cases per cell)")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=FS.CAT[1], label="No history (year, month, codes)"),
                       Patch(color=FS.CAT[0], label="Uses past months")], loc="upper center", bbox_to_anchor=(0.5, -0.2),
              ncol=2, handlelength=1.0)
    cap = ("Fig. S14. The original manuscript's forecasting protocol: the learners saw no history (orange) while the "
           "reference rules used past months (blue), so its ranking reflects unequal information, not model quality.")
    return fig_entry(fig, "FigS14_legacy_protocol", cap, "RQ6", leg, "supplementary")


FIGURES = [m01_overview, m02_recording_changes, m03_maps, m04_rate_heatmap, m05_counts_vs_rates, m06_cluster_validation,
           m07_stability, m08_forecast_national, m09_forecast_matrix, m10_uncertainty,
           s01_seasonality, s02_load_distribution, s03_pca, s04_algorithm_metrics, s05_k_selection, s06_partition,
           s07_null_models, s08_high_share, s09_explainability, s10_moran, s11_equity, s12_forecast_tests,
           s13_errors_by_department, s14_legacy_protocol]


def main(ctx) -> None:
    out = ctx.out / "figures"
    for old in out.glob("Fig*"):           # figures of an earlier numbering must not linger
        old.unlink()
    rows, texts, sheet = [], [], []
    for i, fn in enumerate(FIGURES, 1):
        with ctx.step(fn.__name__):
            try:
                e = fn()
                fig = e["fig"]
                if fig.get_layout_engine() is not None and fig.get_layout_engine().__class__.__name__ != \
                        "PlaceHolderLayoutEngine":
                    FS.freeze(fig)
                FS.typeset_figure(fig)
                e["caption"] = FS.typeset(e["caption"])
                issues = FS.layout_issues(fig)
                texts += [{"figure": e["name"], "text": t} for t in FS.figure_texts(fig)]
                paths = FS.save(fig, out, e["name"], e["data"])
                for p in paths:
                    ctx.register(p, f"{e['name']}: {p.suffix[1:]}")
                rows.append({"figure": e["name"], "role": e["role"], "rq": e["rq"], "caption": e["caption"],
                             "layout_issues": "; ".join(issues),
                             "files": ";".join(str(p.relative_to(C.OUTPUTS)).replace("\\", "/") for p in paths)})
                sheet.append({"png": paths[0], "caption": e["caption"]})
                ctx.check(f"FIG-{i:02d}", f"{e['name']} drawn with no overlapping or misplaced text", not issues,
                          "; ".join(issues) or "layout checked")
            except FigureNotApplicable as why:
                plt.close("all")
                ctx.skip(f"FIG-{i:02d}", f"{fn.__name__} drawn", str(why))
                rows.append({"figure": fn.__name__, "role": "", "rq": "", "caption": f"not drawn: {why}",
                             "layout_issues": "", "files": ""})
            except Exception as exc:  # noqa: BLE001 - one figure must not hide the others
                plt.close("all")
                ctx.log.error(traceback.format_exc())
                ctx.check(f"FIG-{i:02d}", f"{fn.__name__} drawn", False, f"{type(exc).__name__}: {exc}")
    idx = pd.DataFrame(rows)
    ctx.save_table(idx, "figure_index.csv", "every figure with role, caption, research sub-question, layout check and files")
    ctx.save_yaml({r["figure"]: r["caption"] for r in rows}, "captions.yaml", "figure captions")
    ctx.save_table(pd.DataFrame(texts), "figure_text.csv", "every string drawn in every figure (spelling review)")
    if sheet:
        p = FS.review_sheet(sheet, ctx.out / "figures_with_captions.pdf")
        ctx.register(p, "all figures with their captions, one A4 page each (review)")
    drawn = idx[idx["files"] != ""]
    ctx.result("figures", len(drawn), "figures", "figures drawn (main + supplementary)",
               "steps/16_figures/figure_index.csv")
    ctx.result("figures_main", int((drawn["role"] == "main").sum()), "figures", "main figures",
               "steps/16_figures/figure_index.csv")


if __name__ == "__main__":
    raise SystemExit(run_stage("16_figures", main, RESULTS_VERSION))

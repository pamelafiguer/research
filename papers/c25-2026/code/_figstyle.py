# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""One figure system for every c25-2026 figure (journal print size).

Answers the two correction objectives received with the manuscript
(legacy/CORRECTION_OBJECTIVES.md):

1. **All text is black.** Titles, axis labels, tick labels, legends, value
   annotations and map labels use one ink (#0b0b0b). Colour only ever marks
   data (bars, points, lines, cells, regions) and is never used for text.
2. **Better figures.** Every figure is drawn at its print size (full width
   7.0 in = 178 mm, or 3.4 in for one column), so 7-8 pt text stays 7-8 pt in
   the journal; one colour-blind-checked categorical palette in a fixed order;
   single-hue sequential and two-hue diverging ramps whose darkest step still
   carries black text (contrast >= 4.5:1); thin marks; recessive grid; no
   dual y-axes; truncated axes only for dots and lines, never for bars.

Layout quality is checked, not assumed: `layout_issues()` measures every
drawn text box (titles, tick labels, legends, annotations, colour bars) and
reports any two that overlap, any text that runs into another panel and any
annotation that covers a data marker. Stage 16 fails a figure that has one.
`place_labels()` puts point labels where they collide with nothing, with a
leader line when the label has to move away from its point.

Figures are saved clean (no caption inside the image, as journals require):
PNG at 600 dpi + vector PDF + `<name>_data.csv`. Captions live in
captions.yaml / figure_index.csv and in the review sheet
figures_with_captions.pdf.
"""

from __future__ import annotations

import json
import textwrap
from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import (
    BoundaryNorm,
    LinearSegmentedColormap,
    ListedColormap,
)
from matplotlib.patches import Polygon
from matplotlib.text import Text

# --------------------------------------------------------------------------- ink, palette, ramps
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"
SURFACE = "#ffffff"
NODATA = "#ecebe8"
# Categorical slots, fixed order (validated: adjacent CVD dE >= 8, normal-vision dE >= 15).
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
NEUTRAL = "#9a9893"
HIGH, LOW = CAT[1], CAT[0]           # high-load / rest groups: same hues in every figure
# Sequential (one hue, light -> dark). The darkest step keeps black text at >= 5:1.
SEQ_STEPS = ["#f4f8fd", "#d6e5f7", "#b2cff0", "#8ab5e7", "#5f99de", "#3f86d9"]
SEQ = LinearSegmentedColormap.from_list("c25_seq", SEQ_STEPS)
# Diverging (two hues + grey midpoint): blue = better / lower, orange = worse / higher.
DIV = LinearSegmentedColormap.from_list("c25_div", ["#4a8ddc", "#a9c7ee", "#efeeea", "#f5b393", "#e8743f"])

FULL, HALF = 7.0, 3.4                 # inches: double-column and single-column widths
DPI_PNG = 600

RC = {
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 5, "axes.labelsize": 7.5, "axes.labelpad": 3,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.title_fontsize": 7,
    "legend.handlelength": 1.6, "legend.handletextpad": 0.5, "legend.columnspacing": 1.2,
    "legend.borderaxespad": 0.3, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
    "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK,
    "ytick.labelcolor": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "axes.titlecolor": INK,
    "legend.labelcolor": INK, "legend.frameon": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.4, "lines.markersize": 4, "patch.linewidth": 0, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.prop_cycle": matplotlib.cycler(color=CAT),
    "pdf.fonttype": 42, "ps.fonttype": 42, "figure.constrained_layout.h_pad": 0.04,
    "figure.constrained_layout.w_pad": 0.04, "figure.constrained_layout.hspace": 0.06,
    "figure.constrained_layout.wspace": 0.06, "axes.formatter.use_mathtext": True,
}
plt.rcParams.update(RC)

# --------------------------------------------------------------------------- labels
# Official department names with their Spanish spelling (accents restored).
DEPT = {
    "AMAZONAS": "Amazonas", "ANCASH": "Áncash", "APURIMAC": "Apurímac", "AREQUIPA": "Arequipa",
    "AYACUCHO": "Ayacucho", "CAJAMARCA": "Cajamarca", "CALLAO": "Callao", "CUSCO": "Cusco",
    "HUANCAVELICA": "Huancavelica", "HUANUCO": "Huánuco", "ICA": "Ica", "JUNIN": "Junín",
    "LA LIBERTAD": "La Libertad", "LAMBAYEQUE": "Lambayeque", "LIMA": "Lima", "LORETO": "Loreto",
    "MADRE DE DIOS": "Madre de Dios", "MOQUEGUA": "Moquegua", "PASCO": "Pasco", "PIURA": "Piura",
    "PUNO": "Puno", "SAN MARTIN": "San Martín", "TACNA": "Tacna", "TUMBES": "Tumbes", "UCAYALI": "Ucayali",
}
# SIDPOL types (MODALIDAD) in English; the Spanish originals are given in the captions.
TYPE = {
    "VIOLENCIA PSICOLOGICA": "Psychological violence", "VIOLENCIA FISICA": "Physical violence",
    "VIOLENCIA FISICA Y PSICOLOGICA": "Physical and psychological violence",
    "VIOLENCIA ECONOMICA O PATRIMONIAL": "Economic or patrimonial violence",
    "VIOLENCIA SEXUAL": "Sexual violence", "AMENAZA GRAVE": "Serious threat",
    "MALTRATO SIN LESION": "Ill-treatment without injury", "COACCION GRAVE": "Serious coercion",
}
FEATURE = {
    "TASA_100K": "Cell rate per 100,000", "TASA_MAX": "Historical maximum rate", "NUM_REGISTROS": "District records",
    "MES_SIN": "Month (sine)", "MES_COS": "Month (cosine)", "YEAR": "Year", "LOG_CASOS": "Cell cases (log)",
    "LOG_CASOS_MAX": "Historical maximum (log)", "MODALIDAD_CODE": "Type code", "REGION_CODE": "Department code",
}
METHOD = {
    "kmeans": "K-Means", "gmm": "GMM", "ward": "Ward", "dbscan": "DBSCAN", "kprototypes": "K-Prototypes",
    "quantile": "Quantile (reference)", "ridge": "Ridge", "lasso": "Lasso", "random_forest": "Random forest",
    "xgboost": "XGBoost", "lightgbm": "LightGBM", "linear_regression": "Linear regression",
    "seasonal_naive": "Seasonal naive", "moving_average_3": "3-month mean",
    "seasonal_moving_average_3": "Seasonal 3-year mean", "historical_mean_12m": "12-month mean",
    "last_observed": "Last observed",
}


def _norm(s: str) -> str:
    import unicodedata
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return " ".join(s.upper().split())


def dept(name: str) -> str:
    return DEPT.get(_norm(name), str(name).title())


def mtype(name: str) -> str:
    return TYPE.get(_norm(name), str(name).capitalize())


def feature(name: str) -> str:
    s = str(name)
    if s.startswith("without "):
        rest = s[8:]
        return "Without " + ("temporal block" if rest == "temporal block" else FEATURE.get(rest, rest).lower())
    return FEATURE.get(s, s)


def method(name: str) -> str:
    return METHOD.get(str(name), str(name))


def thousands(x, _pos=None) -> str:
    """Tick formatter: 250000 -> 250k, 2250 -> 2.25k, 800 -> 800 (never rounds a tick to a wrong value)."""
    if abs(x) >= 1000:
        v = f"{x / 1000:.3f}".rstrip("0").rstrip(".")
        return f"{v}k".replace("-", "\u2212")
    return f"{x:g}".replace("-", "\u2212")


def signed(v: float, fmt: str = "{:+.0f}") -> str:
    """Signed number with a true minus sign (U+2212), as in the tick labels."""
    return fmt.format(v).replace("-", "\u2212")



def halo(width: float = 2.2):
    """White outline that keeps black text legible on maps and dense plots (the text itself stays black)."""
    from matplotlib import patheffects
    return [patheffects.withStroke(linewidth=width, foreground=SURFACE)]


# --------------------------------------------------------------------------- figure helpers
def figure(width: float = FULL, height: float = 3.0, **kw):
    """A figure at print size with constrained layout."""
    return plt.figure(figsize=(width, height), layout="constrained", **kw)


def subplots(nrows=1, ncols=1, width: float = FULL, height: float = 3.0, **kw):
    return plt.subplots(nrows, ncols, figsize=(width, height), layout="constrained", **kw)


def title(ax, letter: str | None, text: str) -> None:
    """Left-aligned panel title, prefixed by the panel letter."""
    ax.set_title(f"({letter}) {text}" if letter else text, loc="left")


def wrap(text: str, width: int) -> str:
    return "\n".join(textwrap.wrap(text, width=width))


def freeze(fig) -> None:
    """Run the constrained layout once and fix it, so label placement and saving cannot move axes."""
    fig.canvas.draw()
    fig.set_layout_engine("none")


def annotate_cells(ax, values, fmt: str = "{:.2f}", fontsize: float = 6.5) -> None:
    """Write every finite cell value of a heatmap in black (the ramps keep cells light enough)."""
    arr = np.asarray(values, dtype=float)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            if np.isfinite(arr[i, j]):
                ax.text(j, i, fmt.format(arr[i, j]), ha="center", va="center", fontsize=fontsize, color=INK)


def heatmap(ax, mat, cmap=SEQ, vmin=None, vmax=None, norm=None):
    """Cells separated by thin white gaps (pcolormesh), row 0 at the top."""
    mat = np.asarray(mat, dtype=float)
    kw = {"norm": norm} if norm is not None else {"vmin": vmin, "vmax": vmax}
    m = ax.pcolormesh(np.arange(mat.shape[1] + 1) - 0.5, np.arange(mat.shape[0] + 1) - 0.5, np.ma.masked_invalid(mat),
                      cmap=cmap, edgecolors=SURFACE, linewidth=0.8, **kw)
    ax.set_xlim(-0.5, mat.shape[1] - 0.5)
    ax.set_ylim(mat.shape[0] - 0.5, -0.5)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    return m


# --------------------------------------------------------------------------- maps
_GEO_CACHE: dict = {}


def load_geo(path: Path) -> dict:
    """{REGION (normalised upper case): [outer rings as (lon, lat) arrays]} from the vendored GeoJSON."""
    path = Path(path)
    if path not in _GEO_CACHE:
        g = json.loads(path.read_text(encoding="utf-8"))
        out: dict = {}
        for f in g["features"]:
            geom = f["geometry"]
            polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
            out[_norm(f["properties"]["NOMBDEP"])] = [np.asarray(p[0], dtype=float) for p in polys]
        _GEO_CACHE[path] = out
    return _GEO_CACHE[path]


def centroid(rings) -> tuple[float, float]:
    """Area-weighted centroid of the largest ring (label anchor)."""
    r = max(rings, key=len)
    x, y = r[:, 0], r[:, 1]
    a = x * np.roll(y, -1) - np.roll(x, -1) * y
    area = a.sum() / 2
    if abs(area) < 1e-12:
        return float(x.mean()), float(y.mean())
    return float(((x + np.roll(x, -1)) * a).sum() / (6 * area)), float(((y + np.roll(y, -1)) * a).sum() / (6 * area))


def draw_map(ax, geo: dict, colors: dict, edge: str = SURFACE, lw: float = 0.45, outline=None) -> None:
    """Fill each region with colors[REGION] (NODATA when absent); `outline` regions get a black border."""
    for reg, rings in geo.items():
        for ring in rings:
            ax.add_patch(Polygon(ring, closed=True, facecolor=colors.get(reg, NODATA), edgecolor=edge, linewidth=lw))
    for reg in outline or ():
        for ring in geo.get(reg, []):
            ax.add_patch(Polygon(ring, closed=True, facecolor="none", edgecolor=INK, linewidth=0.9, zorder=3))
    allp = np.vstack([r for rings in geo.values() for r in rings])
    ax.set_xlim(allp[:, 0].min() - 0.6, allp[:, 0].max() + 1.4)    # room for labels of the eastern departments
    ax.set_ylim(allp[:, 1].min() - 0.3, allp[:, 1].max() + 0.3)
    ax.set_aspect(1 / np.cos(np.deg2rad(allp[:, 1].mean())))
    ax.set_axis_off()


def map_label_fits(ax, rings, label: str, fontsize: float) -> bool:
    """True when `label` fits inside the bounding box of the region (so it can sit on its centroid)."""
    r = _renderer(ax.figure)
    ring = max(rings, key=len)
    pts = ax.transData.transform(ring)
    t = ax.text(0, 0, label, fontsize=fontsize)
    bb = t.get_window_extent(r)
    t.remove()
    return bb.width <= 1.0 * np.ptp(pts[:, 0]) and bb.height <= 0.9 * np.ptp(pts[:, 1])


def classed(values: dict, edges, steps=None):
    """Map values to discrete ramp colours: returns (colours by key, cmap, norm)."""
    steps = steps or SEQ_STEPS[1:]
    n = len(edges) - 1
    idx = np.linspace(0, len(steps) - 1, n).round().astype(int)
    cmap = ListedColormap([steps[i] for i in idx])
    norm = BoundaryNorm(edges, n)
    out = {k: cmap(norm(v)) for k, v in values.items() if v is not None and np.isfinite(v)}
    return out, cmap, norm


# --------------------------------------------------------------------------- label placement
def _renderer(fig):
    fig.canvas.draw()
    return fig.canvas.get_renderer()


def _marker_boxes(ax, max_points: int = 400):
    """Display-space boxes of the scatter markers of `ax` (dense clouds are skipped)."""
    from matplotlib.collections import PathCollection
    from matplotlib.transforms import Bbox
    boxes = []
    for col in ax.collections:
        if not isinstance(col, PathCollection) or not col.get_visible():
            continue
        offs = np.asarray(col.get_offsets())
        if len(offs) == 0 or len(offs) > max_points:
            continue
        pts = col.get_offset_transform().transform(offs)
        sz = np.asarray(col.get_sizes(), dtype=float)
        sizes = np.full(len(pts), 36.0) if sz.size == 0 else np.resize(sz, len(pts))
        rad = np.sqrt(sizes) / 2 * ax.figure.dpi / 72
        for (px, py), rr in zip(pts, rad):
            if np.isfinite(px) and np.isfinite(py):
                boxes.append(Bbox([[px - rr, py - rr], [px + rr, py + rr]]))
    return boxes


def _line_boxes(ax, step_px: float = 3.0):
    """Small display-space boxes along the data lines of `ax` (reference lines spanning the axes excluded)."""
    from matplotlib.transforms import Bbox
    boxes = []
    for ln in ax.get_lines():
        if not ln.get_visible() or ln.get_transform() != ax.transData:
            continue
        xy = ax.transData.transform(np.column_stack([np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)]))
        xy = xy[np.isfinite(xy).all(axis=1)]
        for (x0, y0), (x1, y1) in pairwise(xy):
            n = max(int(np.hypot(x1 - x0, y1 - y0) / step_px), 1)
            for t in np.linspace(0, 1, n + 1):
                px_, py_ = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
                boxes.append(Bbox([[px_ - 1, py_ - 1], [px_ + 1, py_ + 1]]))
    return boxes


def text_box(t, r):
    """Display box of the text alone (an Annotation's own extent also contains its leader line)."""
    if hasattr(t, "update_positions"):          # an Annotation places its text only when asked
        t.update_positions(r)
    return Text.get_window_extent(t, r)


def _segment_points(p0, bb, n: int = 24) -> np.ndarray:
    """Points along a leader line from the anchor p0 to the nearest point of the label box bb."""
    q = np.array([min(max(p0[0], bb.x0), bb.x1), min(max(p0[1], bb.y0), bb.y1)])
    t = np.linspace(0.0, 1.0, n)[:, None]
    return np.asarray(p0)[None, :] * (1 - t) + q[None, :] * t


def leader_points(ann, r) -> np.ndarray:
    """Sampled points of an annotation's leader line (empty when it has none)."""
    if getattr(ann, "arrowprops", None) is None or ann.axes is None:
        return np.empty((0, 2))
    p0 = ann.axes.transData.transform(ann.xy)
    return _segment_points(p0, text_box(ann, r))[2:]     # skip the end at the anchor point


def _hits(points: np.ndarray, boxes) -> int:
    n = 0
    for b in boxes:
        if len(points) and np.any((points[:, 0] >= b.x0) & (points[:, 0] <= b.x1)
                                  & (points[:, 1] >= b.y0) & (points[:, 1] <= b.y1)):
            n += 1
    return n


def place_labels(ax, xs, ys, labels, fontsize: float = 6.5, max_dist_pt: float = 30, gap_pt: float = 1.2,
                 extra_obstacles=None, avoid_lines: bool = True, with_halo: bool = False,
                 prefer_center=False, min_dist_pt: float = 0.0) -> list:
    """Label points without collisions: 8 directions at growing distances, leader line beyond 7 pt.

    Obstacles are the markers of `ax`, labels already placed and any display-space boxes in
    `extra_obstacles`; labels stay inside the axes. Call `freeze(fig)` first.
    """
    fig = ax.figure
    r = _renderer(fig)
    markers = _marker_boxes(ax) + list(extra_obstacles or [])
    lines = _line_boxes(ax) if avoid_lines else []
    ax_box = ax.get_window_extent(r)
    px = fig.dpi / 72
    dirs = [(1, 0, "left", "center"), (-1, 0, "right", "center"), (0, 1, "center", "bottom"), (0, -1, "center", "top"),
            (1, 1, "left", "bottom"), (-1, 1, "right", "bottom"), (1, -1, "left", "top"), (-1, -1, "right", "top"),
            (1, 0.45, "left", "bottom"), (-1, 0.45, "right", "bottom"), (1, -0.45, "left", "top"),
            (-1, -0.45, "right", "top"), (0.3, 1, "left", "bottom"), (-0.3, 1, "right", "bottom"),
            (0.3, -1, "left", "top"), (-0.3, -1, "right", "top")]
    centers = list(prefer_center) if isinstance(prefer_center, (list, tuple)) else [bool(prefer_center)] * len(labels)
    pts = [ax.transData.transform((x, y)) for x, y in zip(xs, ys)]
    dists = tuple(v for v in (3.5, 7, 11, 16, 22, max_dist_pt, 1.4 * max_dist_pt, 2.0 * max_dist_pt) if v >= min_dist_pt)
    gap = gap_pt * px

    def measure(i, dx, dy, ha, va):
        t = ax.annotate(labels[i], (xs[i], ys[i]), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                        fontsize=fontsize, color=INK, annotation_clip=False)
        bb = text_box(t, r)
        t.remove()
        return bb

    def cost_of(bb, lead, others):
        """others: (box, leader points) of the labels already placed."""
        inside = bb.x0 >= ax_box.x0 and bb.x1 <= ax_box.x1 and bb.y0 >= ax_box.y0 and bb.y1 <= ax_box.y1
        pb = bb.padded(gap)
        # weights: another label or a leader across a label (never acceptable) >> outside the axes > a marker
        # > a line (a label may cross a line: it carries a white halo when with_halo is set)
        return (100 * sum(1 for o, _ in others if pb.overlaps(o))
                + 100 * _hits(lead, [o.padded(gap) for o, _ in others])
                + 100 * sum(1 for _, L in others if _hits(L, [pb]))
                + (50 if not inside else 0)
                + 10 * sum(1 for o in markers if pb.overlaps(o)) + sum(1 for o in lines if pb.overlaps(o)))

    def best_for(i, others):
        best, best_cost = None, None
        for d in ((0.0,) if centers[i] else ()) + dists:
            for ux, uy, ha, va in ([(0, 0, "center", "center")] if d == 0 else dirs):
                n_ = np.hypot(ux, uy) or 1.0
                dx, dy = d * ux / n_, d * uy / n_
                bb = measure(i, dx, dy, ha, va)
                lead = _segment_points(pts[i], bb)[2:] if d > 7 else np.empty((0, 2))
                c = cost_of(bb, lead, others)
                if best_cost is None or c < best_cost:
                    best, best_cost = ((dx, dy, ha, va, d), bb, lead), c
                if c == 0:
                    return best, 0
        return best, best_cost

    # crowded points first: they have the fewest free positions
    reach = 2.0 * max_dist_pt * px
    crowd = [sum(1 for q in pts if 0 < np.hypot(*(np.asarray(q) - p)) < reach) for p in pts]
    order = sorted(range(len(labels)), key=lambda i: -crowd[i])
    chosen = {}
    for i in order:
        chosen[i] = best_for(i, [(c[1], c[2]) for c in (v[0] for v in chosen.values())])
    # repair: re-place any label still in conflict, the others held fixed
    for _ in range(4):
        bad = [i for i in order if chosen[i][1] >= 100 or
               cost_of(chosen[i][0][1], chosen[i][0][2],
                       [(v[0][1], v[0][2]) for j, v in chosen.items() if j != i]) >= 100]
        if not bad:
            break
        for i in bad:
            others = [(v[0][1], v[0][2]) for j, v in chosen.items() if j != i]
            chosen[i] = best_for(i, others)
    arts = []
    for i in range(len(labels)):
        dx, dy, ha, va, d = chosen[i][0][0]
        arrow = {"arrowstyle": "-", "lw": 0.4, "color": MUTED, "shrinkA": 0.5, "shrinkB": 2.5} if d > 7 else None
        t = ax.annotate(labels[i], (xs[i], ys[i]), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                        fontsize=fontsize, color=INK, arrowprops=arrow, annotation_clip=False)
        t.set_in_layout(False)
        t.set_gid("placed-label")
        if with_halo:
            t.set_path_effects(halo())
        arts.append(t)
    return arts


# --------------------------------------------------------------------------- layout check
def _tick_texts(ax) -> list:
    out = []
    if not ax.axison:
        return out
    for axis in (ax.xaxis, ax.yaxis):
        if not axis.get_visible():
            continue
        for tick in axis._update_ticks():          # only the ticks that are drawn
            for lab in (tick.label1, tick.label2):
                if lab.get_visible() and lab.get_text().strip():
                    out.append(lab)
    return out


def _bar_boxes(ax):
    """Display boxes of bars (Rectangles drawn as data, not background spans)."""
    from matplotlib.patches import Rectangle
    r = ax.get_window_extent()
    out = []
    for p in ax.patches:
        if not isinstance(p, Rectangle) or not p.get_visible() or p.get_gid() == "background":
            continue
        bb = p.get_window_extent()
        if bb.width <= 0 or bb.height <= 0 or (bb.width >= 0.95 * r.width or bb.height >= 0.95 * r.height):
            continue
        out.append(bb)
    return out


def layout_issues(fig, clearance_px: float = 0.75) -> list[str]:
    """Overlapping texts, texts in another panel, labels on markers, legends on data, content outside the figure."""
    r = _renderer(fig)
    axes = [a for a in fig.axes if a.get_visible()]
    owner, texts = {}, []
    for a in axes:
        for t in _tick_texts(a):
            owner[id(t)] = (a, "tick")
            texts.append(t)
    every_tick = {id(lb) for a in axes for axis in (a.xaxis, a.yaxis)
                  for tk in axis.get_major_ticks() + axis.get_minor_ticks() for lb in (tk.label1, tk.label2)}
    for t in fig.findobj(Text):
        if id(t) in every_tick or id(t) in owner or not t.get_visible() or not t.get_text().strip():
            continue
        owner[id(t)] = (t.axes, "text")
        texts.append(t)
    boxes = []
    for t in texts:
        bb = text_box(t, r)
        if bb.width > 0 and bb.height > 0:
            boxes.append((t, bb.padded(clearance_px)))

    def name(t):
        s = " ".join(t.get_text().split())
        return (s[:38] + "...") if len(s) > 40 else s

    issues = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i][1].overlaps(boxes[j][1]):
                issues.append(f"text overlap: '{name(boxes[i][0])}' x '{name(boxes[j][0])}'")
    for t, _bb in boxes:
        pts = leader_points(t, r)
        if len(pts):
            others = [b for u, b in boxes if u is not t]
            if _hits(pts, [b.padded(-clearance_px) for b in others]):
                issues.append(f"leader line crosses a text: '{name(t)}'")
    panels = [(a, a.get_window_extent(r)) for a in axes if a.axison]
    for t, bb in boxes:
        own = owner[id(t)][0]
        if own is None:
            continue
        for a, abb in panels:
            if a is own:
                continue
            if bb.overlaps(abb.padded(-1.5)):
                issues.append(f"text in another panel: '{name(t)}'")
                break
    for a in axes:
        mk = _marker_boxes(a)
        if not mk:
            continue
        for t, bb in boxes:
            if owner[id(t)] != (a, "text") or t.get_gid() == "on-marker-ok":
                continue
            if any(bb.padded(-clearance_px - 0.5).overlaps(m) for m in mk):
                issues.append(f"label covers a marker: '{name(t)}'")
    for a in axes:
        lg = a.get_legend()
        if lg is None or not lg.get_visible():
            continue
        lb = lg.get_window_extent(r).padded(-1)
        ab = a.get_window_extent(r)
        if not lb.overlaps(ab):
            continue
        # a legend placed inside its axes must fit in them (wider legends spill over the spine and ticks)
        if a.axison and lg.get_bbox_to_anchor().bounds == a.bbox.bounds and not (
                lb.x0 >= ab.x0 and lb.x1 <= ab.x1 and lb.y0 >= ab.y0 and lb.y1 <= ab.y1):
            issues.append(f"legend wider or taller than its panel: '{name(lg.get_texts()[0])}'")
        if any(lb.overlaps(b_) for b_ in _bar_boxes(a)) or any(lb.overlaps(m) for m in _marker_boxes(a)) or \
                any(lb.overlaps(q) for q in _line_boxes(a)):
            issues.append(f"legend covers data: '{name(lg.get_texts()[0])}'")
    tb = fig.get_tightbbox(r)
    w, h = fig.get_size_inches()
    if tb.x0 < -0.03 or tb.y0 < -0.03 or tb.x1 > w + 0.03 or tb.y1 > h + 0.03:
        issues.append(f"content outside the figure area ({tb.width:.2f} x {tb.height:.2f} in for a "
                      f"{w:.2f} x {h:.2f} in figure)")
    return sorted(set(issues))


def figure_texts(fig) -> list[str]:
    """Every visible string of a figure (for the spelling review table)."""
    fig.canvas.draw()
    axes = [a for a in fig.axes if a.get_visible()]
    ticks_all = {id(lb) for a in axes for axis in (a.xaxis, a.yaxis)
                 for tk in axis.get_major_ticks() + axis.get_minor_ticks() for lb in (tk.label1, tk.label2)}
    drawn_ticks = {id(t) for a in axes for t in _tick_texts(a)}
    out = set()
    for t in fig.findobj(Text):
        s = t.get_text().strip()
        if not s or not t.get_visible() or (id(t) in ticks_all and id(t) not in drawn_ticks):
            continue
        out.add(" ".join(s.replace("$\\mathdefault{", "").replace("}$", "").split()))
    return sorted(out)


_MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
_MON3 = "Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec"


def typeset(text: str) -> str:
    """En dash in numeric and month ranges (2018-2023 -> 2018\u20132023, Jan-Mar -> Jan\u2013Mar, 1-2 -> 1\u20132)."""
    import re
    t = re.sub(r"(?<![\d.])(\d{4})-(\d{4})(?![\d-])", "\\1\u2013\\2", str(text))
    t = re.sub(rf"\b({_MONTHS})-({_MONTHS})\b", "\\1\u2013\\2", t)
    t = re.sub(rf"\b({_MON3})-({_MON3})\b", "\\1\u2013\\2", t)
    t = re.sub(r"(?<![\d.\w-])(\d{1,2})-(\d{1,2})(?![\d\w-])", "\\1\u2013\\2", t)
    return t


def typeset_figure(fig) -> None:
    for t in fig.findobj(Text):
        s = t.get_text()
        if s and "$" not in s:
            new = typeset(s)
            if new != s:
                t.set_text(new)


def save(fig, out_dir: Path, name: str, data=None) -> list[Path]:
    """PNG (600 dpi) + PDF + data CSV; no caption inside the image."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext, kw in (("png", {"dpi": DPI_PNG}), ("pdf", {})):
        p = out_dir / f"{name}.{ext}"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.04, **kw)
        paths.append(p)
    if data is not None:
        p = out_dir / f"{name}_data.csv"
        data.to_csv(p, index=False)
        paths.append(p)
    plt.close(fig)
    return paths


def review_sheet(entries: list[dict], path: Path) -> Path:
    """One A4 PDF page per figure (as saved) with its caption below, for review before submission."""
    from matplotlib.backends.backend_pdf import PdfPages
    path = Path(path)
    page_w, page_h = 8.27, 11.69
    with PdfPages(path) as pdf:
        for e in entries:
            from PIL import Image
            im = Image.open(e["png"])
            w, h = im.size
            if w > 2400:
                im = im.resize((2400, int(h * 2400 / w)), Image.LANCZOS)
            img = np.asarray(im.convert("RGB"))
            fig_w_in = min(7.0, w / DPI_PNG)          # the printed size of the figure
            fig_h_in = fig_w_in * h / w
            if fig_h_in > 8.6:
                fig_h_in, fig_w_in = 8.6, 8.6 * w / h
            page = plt.figure(figsize=(page_w, page_h))
            left = (page_w - fig_w_in) / 2 / page_w
            top = 1 - 0.7 / page_h
            ax = page.add_axes((left, top - fig_h_in / page_h, fig_w_in / page_w, fig_h_in / page_h))
            ax.imshow(img, interpolation="lanczos")
            ax.set_axis_off()
            page.text(0.6 / page_w, top - fig_h_in / page_h - 0.15 / page_h, wrap(e["caption"], 125),
                      ha="left", va="top", fontsize=8, color=INK)
            pdf.savefig(page)
            plt.close(page)
    return path

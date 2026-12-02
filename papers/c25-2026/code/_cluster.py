# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Clustering primitives shared by stages 05-11.

Every function is deterministic given its seed. Labels are always re-ordered
by the mean rate of each cluster (0 = lowest rate), so "high severity" means
the same thing in every stage, refit and perturbation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)
from sklearn.neighbors import NearestNeighbors

import _common as C


def metrics(X: np.ndarray, labels: np.ndarray, cap: int | None = None, seed: int = C.SEED) -> dict:
    """Silhouette, Davies-Bouldin, Calinski-Harabasz and noise share (DBSCAN noise = -1 excluded)."""
    labels = np.asarray(labels)
    keep = labels != -1
    Xv, Lv = X[keep], labels[keep]
    k = len(np.unique(Lv))
    out = {"k": int(k), "noise_pct": float(100 * (~keep).mean()), "n": int(len(labels))}
    if k < 2 or len(Xv) <= k:
        return {**out, "silhouette": np.nan, "dbi": np.nan, "ch": np.nan}
    kw = {}
    if cap and len(Xv) > cap:
        kw = {"sample_size": cap, "random_state": seed}
    return {**out, "silhouette": float(silhouette_score(Xv, Lv, **kw)),
            "dbi": float(davies_bouldin_score(Xv, Lv)), "ch": float(calinski_harabasz_score(Xv, Lv))}


def order_by_rate(labels: np.ndarray, rate: np.ndarray) -> np.ndarray:
    """Relabel so cluster 0 has the lowest mean rate and k-1 the highest (noise stays -1)."""
    labels = np.asarray(labels)
    uniq = [u for u in np.unique(labels) if u != -1]
    means = sorted(uniq, key=lambda u: float(np.mean(rate[labels == u])))
    remap = {old: new for new, old in enumerate(means)}
    return np.array([remap.get(v, -1) for v in labels])


def kmeans(X: np.ndarray, k: int, seed: int = C.SEED, n_init: int | None = None) -> KMeans:
    return KMeans(n_clusters=k, init="k-means++", n_init=n_init or C.CONFIG["clustering"]["n_init"],
                  random_state=seed).fit(X)


def fit_predict_kmeans(X_tr: np.ndarray, X_other: np.ndarray | None, k: int, rate_tr: np.ndarray,
                       seed: int = C.SEED) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit on training rows, label both sets, order labels by the training mean rate."""
    model = kmeans(X_tr, k, seed)
    raw_tr = model.labels_
    ordered = order_by_rate(raw_tr, rate_tr)
    remap = {int(a): int(b) for a, b in zip(raw_tr, ordered)}
    other = None if X_other is None else np.array([remap[int(v)] for v in model.predict(X_other)])
    return ordered, other


def ari(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(adjusted_rand_score(a, b))


def dbscan_predict(X_fit: np.ndarray, labels_fit: np.ndarray, X_new: np.ndarray, eps: float) -> np.ndarray:
    """Assign new points to the label of their nearest fitted point if it lies within eps, else noise."""
    nn = NearestNeighbors(n_neighbors=1).fit(X_fit)
    d, idx = nn.kneighbors(X_new)
    lab = labels_fit[idx[:, 0]]
    lab[d[:, 0] > eps] = -1
    return lab


def high_flag(labels: np.ndarray) -> np.ndarray:
    """1 for the highest-rate cluster (labels already ordered by rate)."""
    labels = np.asarray(labels)
    top = labels[labels != -1].max()
    return (labels == top).astype(int)


def priority_list(df: pd.DataFrame, high: np.ndarray, top_n: int, load: str = "LOAD") -> list[str]:
    """Departments ranked by the share of their cells in the high cluster (ties: mean load)."""
    tab = (df.assign(_h=np.asarray(high)).groupby("REGION")
             .agg(share=("_h", "mean"), rate=(load, "mean"))
             .sort_values(["share", "rate"], ascending=False))
    return list(tab.index[:top_n])


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return float(len(a & b) / len(a | b)) if a | b else 1.0


def knee(xs, ys) -> int:
    """Kneedle-style elbow: point of maximum distance to the chord of a decreasing curve."""
    x = np.asarray(xs, float)
    y = np.asarray(ys, float)
    xn = (x - x.min()) / (np.ptp(x) or 1)
    yn = (y - y.min()) / (np.ptp(y) or 1)
    d = np.abs((yn[-1] - yn[0]) * xn - (xn[-1] - xn[0]) * yn + xn[-1] * yn[0] - yn[-1] * xn[0])
    return int(xs[int(np.argmax(d))])

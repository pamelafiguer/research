# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 10 · Global Moran's I, LISA and Getis-Ord Gi* under k-nearest-neighbour weights.

Answers RQ5. The variable is each department's mean monthly load (rate, or count when
rates are incomplete) over the
training years (and, for the yearly series, over each year). Weights are the
k nearest departmental capitals by great-circle distance (k = 3, 4, 5),
row-standardised. With n = 25 the expectation of I under randomness is
-1/24 = -0.0417, so a negative I is not by itself evidence of dispersion;
inference is by permutation (p = (k+1)/(B+1), two-sided).

Capital coordinates are approximate (config.yaml spatial.coords); department
contiguity would be the natural alternative and is left as a sensitivity
check for the authors (a shapefile is not part of the inputs).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import _common as C
import _data as D
from _stage import run_stage

RESULTS_VERSION = 4


def knn_weights(regions: list[str], k: int) -> np.ndarray:
    coords = np.radians(np.array([C.CONFIG["spatial"]["coords"][r] for r in regions], float))
    lat, lon = coords[:, 0][:, None], coords[:, 1][:, None]
    d = 2 * np.arcsin(np.sqrt(np.sin((lat - lat.T) / 2) ** 2 + np.cos(lat) * np.cos(lat.T) * np.sin((lon - lon.T) / 2) ** 2))
    np.fill_diagonal(d, np.inf)
    W = np.zeros_like(d)
    for i in range(len(regions)):
        W[i, np.argsort(d[i])[:k]] = 1
    return W / W.sum(axis=1, keepdims=True)


def moran(y: np.ndarray, W: np.ndarray) -> float:
    z = y - y.mean()
    return float(len(y) / W.sum() * (z @ W @ z) / (z @ z))


def main(ctx) -> None:
    sc = C.CONFIG["spatial"]
    B = C.budget(sc["permutations"])
    rng = np.random.default_rng(C.SEED)
    tr, va, te = D.split(D.load_features())
    dept = tr.groupby("REGION")["LOAD"].mean()
    regions = sorted(dept.index)
    y = dept.loc[regions].to_numpy()
    n = len(y)
    src = "steps/10_spatial/"

    with ctx.step("global moran"):
        rows = []
        series = [("2018-2023", y)]
        allc = pd.concat([tr, va, te])
        for yr, g in allc.groupby("YEAR"):
            s = g.groupby("REGION")["LOAD"].mean().reindex(regions)
            if s.notna().all():
                series.append((str(int(yr)), s.to_numpy()))
        for k in sc["knn"]:
            W = knn_weights(regions, k)
            for label, vals in series:
                if label != "2018-2023" and k != sc["main_k"]:
                    continue
                I = moran(vals, W)
                null = np.array([moran(rng.permutation(vals), W) for _ in range(B)])
                ei = -1 / (n - 1)
                p = float((np.sum(np.abs(null - ei) >= abs(I - ei)) + 1) / (B + 1))
                rows.append({"period": label, "k": k, "moran_I": I, "expected_I": ei, "null_sd": float(null.std()),
                             "z_perm": float((I - null.mean()) / null.std()), "p_value": p, "permutations": B})
        mg = pd.DataFrame(rows)
        ctx.save_table(mg, "moran_global.csv", "global Moran's I by k and period with permutation p-values")
        main_row = mg[(mg["period"] == "2018-2023") & (mg["k"] == sc["main_k"])].iloc[0]
        ctx.result("moran_I", float(main_row["moran_I"]), "", f"global Moran's I, 2018-2023 mean load, k={sc['main_k']}",
                   src + "moran_global.csv", p=float(main_row["p_value"]))
        ctx.result("moran_p", float(main_row["p_value"]), "", "permutation p-value of Moran's I", src + "moran_global.csv")
        ctx.result("moran_significant_any_k", bool((mg[mg["period"] == "2018-2023"]["p_value"] < 0.05).any()), "",
                   "significant for any k (2018-2023)", src + "moran_global.csv")

    with ctx.step("local indicators"):
        W = knn_weights(regions, sc["main_k"])
        z = (y - y.mean()) / y.std()
        lag = W @ z
        local = z * lag
        p_loc = []
        for i in range(n):
            others = np.delete(z, i)
            nb = np.flatnonzero(W[i] > 0)
            null = np.array([z[i] * np.mean(rng.choice(others, size=len(nb), replace=False)) for _ in range(B)])
            p_loc.append(float((np.sum(np.abs(null) >= abs(local[i])) + 1) / (B + 1)))
        Wb = (W > 0).astype(float) + np.eye(n)
        xbar, s = y.mean(), y.std()
        wi = Wb.sum(axis=1)
        gi = (Wb @ y - xbar * wi) / (s * np.sqrt((n * (Wb ** 2).sum(axis=1) - wi ** 2) / (n - 1)))
        quad = np.where(z >= 0, np.where(lag >= 0, "HH", "HL"), np.where(lag >= 0, "LH", "LL"))
        loc = pd.DataFrame({"REGION": regions, "load_mean": y, "z": z, "spatial_lag": lag, "local_I": local,
                            "p_local": p_loc, "quadrant": quad, "gi_star_z": gi,
                            "lat": [sc["coords"][r][0] for r in regions], "lon": [sc["coords"][r][1] for r in regions]})
        loc["lisa_significant"] = loc["p_local"] < 0.05
        ctx.save_table(loc, "local_indicators.csv", "LISA (conditional permutation) and Getis-Ord Gi* per department")
        ctx.result("lisa_hh_significant", loc.loc[loc["lisa_significant"] & (loc["quadrant"] == "HH"), "REGION"].tolist(), "",
                   "departments with a significant high-high LISA", src + "local_indicators.csv")
        ctx.result("gi_hotspots", loc.loc[loc["gi_star_z"] > 1.96, "REGION"].tolist(), "", "Gi* z > 1.96",
                   src + "local_indicators.csv")


if __name__ == "__main__":
    raise SystemExit(run_stage("10_spatial", main, RESULTS_VERSION))

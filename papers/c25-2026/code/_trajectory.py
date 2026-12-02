# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Core of the trajectory-divergence extension (stages 18-23).

Pure functions, unit-tested in tests/test_trajectory.py:

* `build_series`      departmental monthly series from the stage-02 panel (rates or
                      counts, inferred zeros kept or imputed from the past, retired
                      types excluded or kept, all types or psychological + physical);
* `pair_distances`    D (RMS gap), L (mean gap) and S (sd of the gap) for all pairs,
                      with D^2 = L^2 + S^2 exactly;
* `select_pairs`      lowest-fraction or nearest-neighbour selection from a window;
* `origin_table`      similarity in W, distance in P and the selection for one origin;
* `reference`         "no structural change" simulation (R1 stable levels, R2
                      continued trends) with joint block-resampled residuals and the
                      selection repeated in every replicate;
* `direct_rows`       leakage-free features for direct multi-horizon forecasts;
* `pair_rms`          separation of two forecast paths.

Conventions: Y is a (months x departments) array of y = log(1 + value); pairs are
the upper triangle (i < j) in department order; dates are month starts.
"""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

PSYCH_PHYS = ("VIOLENCIA PSICOLOGICA", "VIOLENCIA FISICA")


# --------------------------------------------------------------------------- series
def build_series(states: pd.DataFrame, value: str = "rate", missing: str = "zero",
                 include_residual: bool = False, types: str = "all_recorded",
                 per: float = 100000.0) -> pd.DataFrame:
    """Department x month series from the stage-02 panel (one row per REGION, DATE).

    states: REGION, MODALIDAD, DATE, STATE, TOTAL_CASOS, POP.
    * not_recorded cells never count; residual cells count only when include_residual;
    * missing="impute_past": an inferred zero (STATE zero) is replaced by the mean of the
      same department and type over the previous 12 months (observed or zero cells,
      at least 3 of them; only months before the cell), otherwise kept at 0;
    * types="psych_phys": only psychological and physical violence.
    Returns REGION, DATE, cases, pop, rate, value, y (= log1p(value)).
    """
    df = states.copy()
    df["DATE"] = pd.to_datetime(df["DATE"])
    keep = df["STATE"].isin(["observed", "zero"] + (["residual"] if include_residual else []))
    df = df[keep]
    if types == "psych_phys":
        df = df[df["MODALIDAD"].isin(PSYCH_PHYS)]
    df = df.sort_values(["REGION", "MODALIDAD", "DATE"])
    cases = df["TOTAL_CASOS"].astype(float)
    if missing == "impute_past":
        past = (df.groupby(["REGION", "MODALIDAD"])["TOTAL_CASOS"]
                .transform(lambda s: s.astype(float).shift(1).rolling(12, min_periods=3).mean()))
        cases = np.where((df["STATE"] == "zero") & past.notna(), past, cases)
    df = df.assign(cases=cases)
    out = df.groupby(["REGION", "DATE"]).agg(cases=("cases", "sum"), pop=("POP", "first")).reset_index()
    out["rate"] = out["cases"] / out["pop"] * per
    out["value"] = out["rate"] if value == "rate" else out["cases"]
    out["y"] = np.log1p(out["value"])
    return out.sort_values(["DATE", "REGION"]).reset_index(drop=True)


def wide(series: pd.DataFrame, col: str = "y") -> pd.DataFrame:
    return series.pivot(index="DATE", columns="REGION", values=col).sort_index()


def aggregate(series: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Sum cases over quarters ('Q') or years ('Y'); population of the period = mean of its months."""
    s = series.copy()
    s["P"] = s["DATE"].dt.to_period("Q" if freq == "Q" else "Y").dt.start_time
    g = s.groupby(["REGION", "P"]).agg(cases=("cases", "sum"), pop=("pop", "mean"), months=("DATE", "nunique"))
    g = g.reset_index().rename(columns={"P": "DATE"})
    return g


# --------------------------------------------------------------------------- distances
def pair_index(n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.triu_indices(n, k=1)


def pair_distances(Y: np.ndarray) -> dict:
    """D, L, S over the rows of Y (months x departments) for every pair i < j.

    Y may be 3-D (replicates x months x departments): the statistics are then
    computed per replicate (shape replicates x pairs).
    """
    Y = np.asarray(Y, dtype=float)
    n = Y.shape[-1]
    i, j = pair_index(n)
    gap = Y[..., i] - Y[..., j]                       # (..., months, pairs)
    L = gap.mean(axis=-2)
    S = gap.std(axis=-2, ddof=0)
    D = np.sqrt((gap ** 2).mean(axis=-2))
    return {"D": D, "L": L, "S": S}


def select_pairs(D: np.ndarray, rule: str = "decile", fraction: float = 0.10, n_dep: int | None = None) -> np.ndarray:
    """Boolean mask over pairs (last axis) chosen from window distances D only.

    decile / quintile / lowest: the ceil(fraction * n_pairs) smallest D (stable order on ties);
    nearest: every department's nearest neighbour (unique pairs).
    """
    D = np.asarray(D, dtype=float)
    n_pairs = D.shape[-1]
    if rule in ("decile", "quintile", "lowest"):
        k = int(np.ceil(fraction * n_pairs))
        order = np.argsort(D, axis=-1, kind="stable")
        mask = np.zeros(D.shape, dtype=bool)
        np.put_along_axis(mask, order[..., :k], True, axis=-1)
        return mask
    if rule == "nearest":
        n = n_dep or int((1 + np.sqrt(1 + 8 * n_pairs)) / 2)
        i, j = pair_index(n)
        flat = D.reshape(-1, n_pairs)
        out = np.zeros_like(flat, dtype=bool)
        for r in range(flat.shape[0]):
            M = np.full((n, n), np.inf)
            M[i, j] = flat[r]
            M[j, i] = flat[r]
            nn = M.argmin(axis=1)
            chosen = {(min(a, b), max(a, b)) for a, b in enumerate(nn)}
            pos = {(a, b): k for k, (a, b) in enumerate(zip(i, j))}
            for pr in chosen:
                out[r, pos[pr]] = True
        return out.reshape(D.shape)
    raise ValueError(rule)


def windows(dates: pd.DatetimeIndex, origin: str, w: int, p: int) -> tuple[np.ndarray, np.ndarray]:
    """Boolean row masks of the window W (the w periods ending at the origin) and of P (the p periods after).

    Periods are the rows of `dates` (months, or quarters/years for aggregated series): the
    origin period is the last row whose date is <= the origin month.
    """
    T = pd.Timestamp(origin + "-01") if len(origin) == 7 else pd.Timestamp(origin)
    dates = pd.DatetimeIndex(dates)
    pos = np.flatnonzero(dates <= T)
    if len(pos) == 0:
        return np.zeros(len(dates), bool), np.zeros(len(dates), bool)
    k = int(pos[-1])
    idx = np.arange(len(dates))
    return (idx > k - w) & (idx <= k), (idx > k) & (idx <= k + p)


def origin_table(Yw: pd.DataFrame, origin: str, w: int = 24, p: int = 12, rule: str = "decile",
                 fraction: float = 0.10, similarity: str = "D") -> tuple[pd.DataFrame, dict]:
    """All pairs for one origin: distances in W and P, divergence, selection (from W only)."""
    mw, mp = windows(Yw.index, origin, w, p)
    if mw.sum() != w or mp.sum() != p:
        raise ValueError(f"origin {origin}: {int(mw.sum())} window and {int(mp.sum())} post months available, "
                         f"{w} and {p} needed")
    regs = list(Yw.columns)
    i, j = pair_index(len(regs))
    dw = pair_distances(Yw.to_numpy()[mw])
    dp = pair_distances(Yw.to_numpy()[mp])
    crit = dw["D"] if similarity == "D" else dw["S"]
    sel = select_pairs(crit, rule, fraction, len(regs))
    tab = pd.DataFrame({"origin": origin, "a": [regs[k] for k in i], "b": [regs[k] for k in j],
                        "D_W": dw["D"], "L_W": dw["L"], "S_W": dw["S"], "D_P": dp["D"], "L_P": dp["L"],
                        "S_P": dp["S"]})
    tab["dD"] = tab["D_P"] - tab["D_W"]
    tab["dabsL"] = tab["L_P"].abs() - tab["L_W"].abs()
    tab["dS"] = tab["S_P"] - tab["S_W"]
    tab["rank_W"] = pd.Series(crit).rank(method="first").astype(int).to_numpy()
    tab["selected"] = sel
    info = {"origin": origin, "window": [str(Yw.index[mw][0].date()), str(Yw.index[mw][-1].date())],
            "post": [str(Yw.index[mp][0].date()), str(Yw.index[mp][-1].date())],
            "threshold": float(np.sort(crit)[sel.sum() - 1]) if rule != "nearest" else None}
    return tab, info


# --------------------------------------------------------------------------- reference
def fit_reference(Yw: np.ndarray, months: np.ndarray, variant: str) -> dict:
    """No-structural-change model on the window only.

    y = mu_d (+ beta_d * t for R2) + s_m + e. The seasonal profile s_m is common to all
    departments and estimated from the window after removing department means (and trends);
    calendar months seen once are filled with 0 (centred profile).
    """
    Yw = np.asarray(Yw, dtype=float)
    t = np.arange(Yw.shape[0], dtype=float)
    tc = t - t.mean()
    mu = Yw.mean(axis=0)
    beta = np.zeros(Yw.shape[1])
    if variant.startswith("R2"):
        beta = (tc[:, None] * (Yw - mu)).sum(axis=0) / (tc ** 2).sum()
    base = mu[None, :] + tc[:, None] * beta[None, :]
    dev = (Yw - base).mean(axis=1)                    # common deviation per month
    s = np.zeros(12)
    present = np.zeros(12, dtype=bool)
    for m in range(1, 13):
        sel = months == m
        if sel.any():
            s[m - 1] = dev[sel].mean()
            present[m - 1] = True
    s[present] -= s[present].mean()                   # centred over the calendar positions observed
    fitted = base + s[months - 1][:, None]
    return {"mu": mu, "beta": beta, "s": s, "t_mean": t.mean(), "resid": Yw - fitted, "variant": variant}


def _blocks(n_rows: int, length: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Row indices of a moving-block bootstrap path of `length` rows."""
    starts = rng.integers(0, max(n_rows - block + 1, 1), size=int(np.ceil(length / block)))
    idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:length]
    return np.minimum(idx, n_rows - 1)


def simulate(model: dict, months_w: np.ndarray, months_p: np.ndarray, B: int, block: int,
             rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """B joint paths (W*, P*): fitted values + residual rows resampled in blocks, all departments together."""
    E = model["resid"]
    nw, npost = len(months_w), len(months_p)
    t = np.arange(nw + npost, dtype=float) - model["t_mean"]
    base = model["mu"][None, :] + t[:, None] * model["beta"][None, :]
    seas = model["s"][np.r_[months_w, months_p] - 1][:, None]
    mean = base + seas
    W = np.empty((B, nw, E.shape[1]))
    P = np.empty((B, npost, E.shape[1]))
    for b in range(B):
        idx = _blocks(E.shape[0], nw + npost, block, rng)
        path = mean + E[idx]
        W[b], P[b] = path[:nw], path[nw:]
    return W, P


def reference(Yw: np.ndarray, months_w: np.ndarray, months_p: np.ndarray, variant: str, B: int, block: int,
              rule: str, fraction: float, rng: np.random.Generator, similarity: str = "D") -> dict:
    """Selection-aware reference distribution of the mean divergence of the selected pairs."""
    model = fit_reference(Yw, months_w, variant)
    W, P = simulate(model, months_w, months_p, B, block, rng)
    dw, dp = pair_distances(W), pair_distances(P)
    crit = dw["D"] if similarity == "D" else dw["S"]
    sel = select_pairs(crit, rule, fraction, Yw.shape[1])           # repeated in every replicate
    dD = dp["D"] - dw["D"]
    mean_sel = np.array([dD[b, sel[b]].mean() for b in range(B)])
    pooled_sel = dD[sel]
    distinct = len({tuple(np.flatnonzero(r)) for r in sel})
    return {"mean_dD_selected": mean_sel, "pooled_dD_selected": pooled_sel,
            "pair_mean_DP": dp["D"].mean(axis=0), "pair_mean_dD": dD.mean(axis=0),
            "distinct_selections": distinct, "model": model}


def seed_for(seed: int, *parts) -> int:
    """Deterministic, distinct random seed for every (origin, variant, scenario...) combination."""
    return (int(seed) * 1_000_003 + zlib.crc32("|".join(map(str, parts)).encode())) % (2 ** 32)


def summarise(obs: float, draws: np.ndarray) -> dict:
    """Observed mean dD of the selected pairs against the reference draws of the same statistic."""
    draws = np.asarray(draws, dtype=float)
    return {"observed_mean_dD": float(obs), "reference_mean": float(draws.mean()),
            "reference_q025": float(np.quantile(draws, 0.025)), "reference_q975": float(np.quantile(draws, 0.975)),
            "share_ge_observed": float((draws >= obs).mean()), "share_le_observed": float((draws <= obs).mean()),
            "excess": float(obs - draws.mean())}


def verdict(row: dict, alpha: float = 0.05) -> str:
    """Wording of a model-based comparison (not a test decision)."""
    if row["share_ge_observed"] < alpha:
        return "above reference"
    if row["share_le_observed"] < alpha:
        return "below reference"
    return "within reference"


# --------------------------------------------------------------------------- forecasting
FEATURES = ["lag0_rel", "lag1_rel", "lag2_rel", "mean3_rel", "slope12", "seas_rel", "msin", "mcos", "h"]


def direct_rows(Y: np.ndarray, dates: pd.DatetimeIndex, s_idx: np.ndarray, horizons, target: bool = True) -> pd.DataFrame:
    """Features at forecast origin s for targets s + h (all from rows <= s).

    Y: (months x departments). Each row: department d, origin s, horizon h. The model
    target is y(s+h) - mean12(s); `base` = mean12(s) is added back to the prediction.
    """
    Y = np.asarray(Y, dtype=float)
    n_dep = Y.shape[1]
    rows = []
    tt = np.arange(12, dtype=float) - 5.5
    for s in s_idx:
        if s < 11:
            continue
        hist = Y[s - 11:s + 1]                         # the 12 months up to s
        m12 = hist.mean(axis=0)
        m3 = hist[-3:].mean(axis=0)
        slope = (tt[:, None] * (hist - m12)).sum(axis=0) / (tt ** 2).sum()
        for h in horizons:
            tgt = s + h
            seas_i = tgt - 12                          # <= s for h <= 12
            if seas_i > s or seas_i < 0:
                continue
            mo = dates[s].month + h
            mo = (mo - 1) % 12 + 1
            r = {"s": np.full(n_dep, s), "h": np.full(n_dep, h), "dep": np.arange(n_dep),
                 "lag0_rel": Y[s] - m12, "lag1_rel": Y[s - 1] - m12, "lag2_rel": Y[s - 2] - m12,
                 "mean3_rel": m3 - m12, "slope12": slope, "seas_rel": Y[seas_i] - m12,
                 "msin": np.full(n_dep, np.sin(2 * np.pi * mo / 12)), "mcos": np.full(n_dep, np.cos(2 * np.pi * mo / 12)),
                 "base": m12, "last": Y[s], "seas": Y[seas_i]}
            if target:
                r["y"] = Y[tgt] if tgt < Y.shape[0] else np.full(n_dep, np.nan)
            rows.append(pd.DataFrame(r))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def baseline_pred(rows: pd.DataFrame, name: str) -> np.ndarray:
    if name == "seasonal_naive":
        return rows["seas"].to_numpy()
    if name == "last_12m_mean":
        return rows["base"].to_numpy()
    if name == "last_value":
        return rows["last"].to_numpy()
    raise ValueError(name)


def pair_rms(paths: np.ndarray) -> np.ndarray:
    """Separation (RMS gap over the rows) for all pairs of a (months x departments) path or a stack of them."""
    return pair_distances(paths)["D"]

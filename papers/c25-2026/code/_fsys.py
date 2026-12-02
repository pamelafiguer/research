# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Core of the forecasting-system extension (stages 24-28).

Pure functions, unit-tested in tests/test_fsys.py:

* `build_hierarchy`   monthly counts of department x type-group cells and the summing
                      matrix S of the grouped hierarchy (national, types, departments, bottom);
* `rule_forecast`     seasonal naive, 12-month mean and 3-month mean on log1p counts;
* `ets_path`          damped additive-trend, additive-seasonal exponential smoothing;
* `CountGLM`          pooled Poisson GLM with a 12-month-mean exposure and a negative-binomial
                      dispersion estimated by moments (direct, one fit per horizon);
* `draw_paths`        predictive paths from a method's own past residual paths, resampled in
                      moving blocks of horizons, all series together (keeps cross-series and
                      cross-horizon dependence);
* `reconciler`        projection matrices (bottom-up, OLS, structural WLS, MinT-shrink);
* `reconcile_samples` coherent and non-negative reconciled sample paths;
* `crps_samples`, `wis_samples`, `coverage_samples`   proper scores and interval coverage;
* `dm_test`           Diebold-Mariano with Newey-West variance and the Harvey-Leybourne-Newbold
                      small-sample correction; `holm` adjustment;
* `aci`               adaptive conformal inference (Gibbs and Candes, 2021) on a score sequence;
                      gamma = 0 is the static split-conformal rule on the same trailing window;
* `quantile_tracking` bounded adaptive radius (P-control of conformal PID; amendment F6);
* `ensemble_paths`    equal-weight and horizon/level-selected combinations (amendment F4).

Conventions: arrays of series are (..., n) with the column order of `Hierarchy.names`; the
first column is the national total; bottom series are the last m columns.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


# --------------------------------------------------------------------------- hierarchy
@dataclass
class Hierarchy:
    dates: pd.DatetimeIndex
    names: list[str]          # all series, national first, bottom last
    level: list[str]          # national | type | department | bottom
    S: np.ndarray             # (n x m) summing matrix
    bottom: np.ndarray        # (months x m) counts of the bottom series
    regions: list[str]
    groups: list[str]

    @property
    def counts(self) -> np.ndarray:
        """(months x n) counts of every series."""
        return self.bottom @ self.S.T

    @property
    def m(self) -> int:
        return self.S.shape[1]

    @property
    def n(self) -> int:
        return self.S.shape[0]


def build_hierarchy(states: pd.DataFrame, groups: dict[str, list[str]], start: str, end: str,
                    keep_states: tuple[str, ...] = ("observed", "zero")) -> Hierarchy:
    """Grouped hierarchy from the stage-02 panel (REGION, MODALIDAD, DATE, STATE, TOTAL_CASOS).

    Bottom = department x type group (every department crossed with every group, zeros kept);
    aggregates = national, one series per type group, one per department.
    """
    df = states.copy()
    df["DATE"] = pd.to_datetime(df["DATE"])
    df = df[(df["DATE"] >= pd.Timestamp(start + "-01")) & (df["DATE"] <= pd.Timestamp(end + "-01"))]
    df = df[df["STATE"].isin(keep_states)]
    to_group = {t: g for g, ts in groups.items() for t in ts}
    unknown = sorted(set(df["MODALIDAD"]) - set(to_group))
    if unknown:
        raise ValueError(f"types without a group: {unknown}")
    df["GROUP"] = df["MODALIDAD"].map(to_group)
    dates = pd.date_range(start + "-01", end + "-01", freq="MS")
    regions = sorted(df["REGION"].unique())
    gnames = list(groups)
    cols = pd.MultiIndex.from_product([regions, gnames], names=["REGION", "GROUP"])
    wide = (df.groupby(["DATE", "REGION", "GROUP"])["TOTAL_CASOS"].sum()
            .unstack(["REGION", "GROUP"]).reindex(index=dates, columns=cols).fillna(0.0))
    m = len(cols)
    rows, names, level = [], [], []
    rows.append(np.ones(m)); names.append("NATIONAL"); level.append("national")
    for g in gnames:
        rows.append(np.array([c[1] == g for c in cols], float)); names.append(f"TYPE|{g}"); level.append("type")
    for r in regions:
        rows.append(np.array([c[0] == r for c in cols], float)); names.append(f"DEPT|{r}"); level.append("department")
    for c in cols:
        rows.append(np.array([c == k for k in cols], float)); names.append(f"CELL|{c[0]}|{c[1]}"); level.append("bottom")
    S = np.vstack(rows)
    return Hierarchy(dates=dates, names=names, level=level, S=S, bottom=wide.to_numpy(float),
                     regions=regions, groups=gnames)


# --------------------------------------------------------------------------- base forecasts
def rule_forecast(Ylog: np.ndarray, s: int, H: int, name: str) -> np.ndarray:
    """(H x n) path on log1p counts from history rows <= s."""
    if name == "seasonal_naive":
        if s - 11 < 0 or H > 12:
            raise ValueError("seasonal naive needs 12 months of history and H <= 12")
        return Ylog[s - 12 + 1:s - 12 + H + 1].copy()          # same month one year earlier
    if name == "mean_12m":
        return np.repeat(Ylog[s - 11:s + 1].mean(axis=0, keepdims=True), H, axis=0)
    if name == "mean_3m":
        return np.repeat(Ylog[s - 2:s + 1].mean(axis=0, keepdims=True), H, axis=0)
    raise ValueError(name)


def ets_path(y: np.ndarray, H: int, trend: str = "add", damped: bool = True, seasonal: str = "add",
             min_obs_seasonal: int = 24) -> np.ndarray:
    """Exponential smoothing forecast of one log1p series (falls back to the 12-month mean on failure)."""
    import warnings

    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    y = np.asarray(y, float)
    if np.allclose(y, y[0]):
        return np.full(H, y[-1])
    seas = seasonal if len(y) >= min_obs_seasonal else None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = ExponentialSmoothing(y, trend=trend, damped_trend=damped, seasonal=seas,
                                       seasonal_periods=12 if seas else None,
                                       initialization_method="estimated").fit(optimized=True)
            out = np.asarray(fit.forecast(H), float)
        if not np.all(np.isfinite(out)):
            raise FloatingPointError
        return out
    except Exception:  # noqa: BLE001 - recorded by the caller as a fallback count
        return np.full(H, np.nan)


class CountGLM:
    """Pooled Poisson GLM on counts with exposure = 12-month mean count (+0.5); NB dispersion by moments."""

    def __init__(self, l2: float = 1e-4):
        self.l2 = l2

    def fit(self, X: np.ndarray, y: np.ndarray, exposure: np.ndarray) -> CountGLM:
        from sklearn.linear_model import PoissonRegressor
        self.mu_x = X.mean(axis=0)
        self.sd_x = X.std(axis=0) + 1e-12
        Z = (X - self.mu_x) / self.sd_x
        self.model = PoissonRegressor(alpha=self.l2, max_iter=1000).fit(Z, y / exposure, sample_weight=exposure)
        mu = self.predict_mean(X, exposure)
        self.alpha = float(max(np.mean(((y - mu) ** 2 - mu) / np.maximum(mu, 1e-9) ** 2), 1e-8))
        return self

    def predict_mean(self, X: np.ndarray, exposure: np.ndarray) -> np.ndarray:
        return exposure * self.model.predict((X - self.mu_x) / self.sd_x)

    def quantiles(self, mu: np.ndarray, q: np.ndarray) -> np.ndarray:
        """NB2 quantiles, shape (len(q),) + mu.shape."""
        n = 1.0 / self.alpha
        p = n / (n + np.maximum(mu, 1e-12))
        return stats.nbinom.ppf(np.asarray(q)[(...,) + (None,) * mu.ndim], n, p)


# --------------------------------------------------------------------------- predictive paths
def draw_paths(point: np.ndarray, pool: np.ndarray, draws: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Sample paths (draws x H x n) = point (H x n) + residual blocks of the pool (P x H x n).

    Every block of `block` consecutive horizons comes from one randomly chosen past path, with
    horizons aligned (horizon-specific spread) and all series together (cross-series dependence).
    """
    P, H, n = pool.shape
    if point.shape != (H, n):
        raise ValueError("point and pool shapes differ")
    starts = np.arange(0, H, block)
    pick = rng.integers(0, P, size=(draws, len(starts)))
    out = np.empty((draws, H, n))
    for k, s0 in enumerate(starts):
        sl = slice(s0, min(s0 + block, H))
        out[:, sl, :] = pool[pick[:, k]][:, sl, :]
    return point[None] + out


# --------------------------------------------------------------------------- reconciliation
def shrink_cov(R: np.ndarray) -> tuple[np.ndarray, float]:
    """Schafer-Strimmer shrinkage of the residual covariance towards its diagonal (MinT-shrink)."""
    R = np.asarray(R, float)
    T = R.shape[0]
    Rc = R - R.mean(axis=0)
    W = Rc.T @ Rc / T
    sd = np.sqrt(np.diag(W))
    sd = np.where(sd > 0, sd, 1.0)
    Z = Rc / sd
    corr = Z.T @ Z / T
    v = ((Z ** 2).T @ (Z ** 2)) / T - corr ** 2
    v = v * T / (T - 1) ** 2 if T > 1 else v
    off = ~np.eye(len(sd), dtype=bool)
    denom = float((corr[off] ** 2).sum())
    lam = float(np.clip(v[off].sum() / denom, 0.0, 1.0)) if denom > 0 else 1.0
    shrunk = lam * np.diag(np.diag(W)) + (1 - lam) * W
    return shrunk + np.eye(len(sd)) * 1e-9 * max(float(np.mean(np.diag(W))), 1e-12), lam


def reconciler(S: np.ndarray, method: str, resid: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """(m x n) matrix G of the projection P = S G; info holds the shrinkage intensity if any."""
    n, m = S.shape
    if method == "bottom_up":
        G = np.hstack([np.zeros((m, n - m)), np.eye(m)])
        return G, {}
    if method == "ols":
        Winv = np.eye(n)
    elif method == "wls_structural":
        Winv = np.diag(1.0 / S.sum(axis=1))
    elif method == "mint_shrink":
        if resid is None:
            raise ValueError("MinT needs residuals")
        W, lam = shrink_cov(resid)
        Winv = np.linalg.pinv(W)
        StW = S.T @ Winv
        return np.linalg.solve(StW @ S, StW), {"lambda": lam}
    else:
        raise ValueError(method)
    StW = S.T @ Winv
    return np.linalg.solve(StW @ S, StW), {}


def reconcile_samples(samples: np.ndarray, S: np.ndarray, G: np.ndarray | None) -> tuple[np.ndarray, float]:
    """Coherent, non-negative samples (..., n): project, clip the bottom level at 0, re-aggregate.

    G None = base forecasts (returned unchanged). Returns the samples and the share of negative
    bottom values that were set to 0.
    """
    if G is None:
        return samples, 0.0
    b = samples @ G.T
    neg = float((b < 0).mean())
    return np.maximum(b, 0.0) @ S.T, neg


# --------------------------------------------------------------------------- scores
def crps_samples(samples: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Sample CRPS, samples (draws, ...) and y (...): E|X-y| - 0.5 E|X-X'| (exact for the empirical law)."""
    X = np.sort(np.asarray(samples, float), axis=0)
    D = X.shape[0]
    t1 = np.abs(X - y[None]).mean(axis=0)
    w = (2 * np.arange(1, D + 1) - D - 1).reshape((D,) + (1,) * (X.ndim - 1))
    t2 = (w * X).sum(axis=0) / D ** 2           # = 0.5 * E|X - X'|
    return t1 - t2


def wis_samples(samples: np.ndarray, y: np.ndarray, alphas) -> np.ndarray:
    """Weighted interval score (Bracher et al., 2021) from sample quantiles: median + K central intervals."""
    alphas = np.asarray(alphas, float)
    med = np.quantile(samples, 0.5, axis=0)
    total = 0.5 * np.abs(y - med)
    for a in alphas:
        lo, hi = np.quantile(samples, [a / 2, 1 - a / 2], axis=0)
        iscore = (hi - lo) + 2 / a * np.maximum(lo - y, 0) + 2 / a * np.maximum(y - hi, 0)
        total = total + a / 2 * iscore
    return total / (len(alphas) + 0.5)


def interval_samples(samples: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    return tuple(np.quantile(samples, [(1 - level) / 2, 1 - (1 - level) / 2], axis=0))


def coverage_samples(samples: np.ndarray, y: np.ndarray, level: float) -> np.ndarray:
    lo, hi = interval_samples(samples, level)
    return (y >= lo) & (y <= hi)


# --------------------------------------------------------------------------- tests
def dm_test(d: np.ndarray, lag: int) -> dict:
    """Diebold-Mariano on loss differentials d (method - reference), Newey-West variance with `lag`,
    Harvey-Leybourne-Newbold correction, Student t with T-1 df; two-sided p-value."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    T = len(d)
    if T < 3 or np.allclose(d, d[0]):
        return {"T": T, "mean_diff": float(d.mean()) if T else float("nan"), "stat": float("nan"), "p": float("nan")}
    dc = d - d.mean()
    gamma0 = dc @ dc / T
    v = gamma0
    for k in range(1, min(lag, T - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / T
    if v <= 0:
        return {"T": T, "mean_diff": float(d.mean()), "stat": float("nan"), "p": float("nan")}
    stat = d.mean() / np.sqrt(v / T)
    h = lag + 1
    corr = np.sqrt(max((T + 1 - 2 * h + h * (h - 1) / T) / T, 1e-12))
    stat *= corr
    p = 2 * stats.t.sf(abs(stat), df=T - 1)
    return {"T": T, "mean_diff": float(d.mean()), "stat": float(stat), "p": float(p)}


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(p[ok])]
    k = len(order)
    running = 0.0
    for r, i in enumerate(order):
        running = max(running, min(1.0, (k - r) * p[i]))
        out[i] = running
    return out


# --------------------------------------------------------------------------- adaptive conformal
def conformal_radius(past: np.ndarray, alpha: float) -> float:
    """Split-conformal radius from past scores: the ceil((k+1)(1-alpha))-th smallest (inf if beyond k)."""
    k = len(past)
    if alpha <= 0:
        return float("inf")
    if alpha >= 1:
        return 0.0
    r = int(np.ceil((k + 1) * (1 - alpha)))
    if r > k:
        return float("inf")
    return float(np.sort(past)[r - 1])


def aci(scores: np.ndarray, window: int, target: float, gamma: float) -> dict:
    """Adaptive conformal inference on a score sequence (|error| of a point forecast).

    At step t the radius is the conformal quantile of the previous `window` scores at level
    1 - alpha_t; after observing score t, alpha_{t+1} = alpha_t + gamma (alpha - err_t).
    gamma = 0 gives the static split-conformal rule on the same trailing window.
    Steps before `window` scores exist are not issued (nan).
    """
    s = np.asarray(scores, float)
    alpha = 1 - target
    a_t = alpha
    T = len(s)
    radius = np.full(T, np.nan)
    covered = np.full(T, np.nan)
    alphas = np.full(T, np.nan)
    for t in range(T):
        if t < window:
            continue
        alphas[t] = a_t
        r = conformal_radius(s[t - window:t], a_t)
        radius[t] = r
        err = float(s[t] > r)
        covered[t] = 1.0 - err
        a_t = a_t + gamma * (alpha - err)
    return {"radius": radius, "covered": covered, "alpha_t": alphas}


# --------------------------------------------------------------------------- design
def month_index(dates: pd.DatetimeIndex, ym: str) -> int:
    hit = np.flatnonzero(dates == pd.Timestamp(ym + "-01"))
    if len(hit) != 1:
        raise ValueError(f"{ym} not in the series dates")
    return int(hit[0])


def plan_origins(dates: pd.DatetimeIndex, rolling: dict, aci_cfg: dict, smoke: bool) -> dict:
    """Origins (row indexes) of the design.

    eval: evaluation origins (every `smoke_origin_step`-th one in smoke mode);
    pools[s]: the `pool_paths` most recent origins s' with s' + H <= s (all 12 targets observed at s);
    aci: consecutive one-month-ahead origins of the adaptive-calibration study;
    needed: every origin for which base forecasts are required.
    """
    H = int(rolling["horizons"])
    P = int(rolling["pool_paths"]["smoke" if smoke else "full"]) if isinstance(rolling["pool_paths"], dict) \
        else int(rolling["pool_paths"])
    first = month_index(dates, rolling["first_forecast_origin"])
    ev = list(range(month_index(dates, rolling["first_evaluation_origin"]),
                    month_index(dates, rolling["last_evaluation_origin"]) + 1))
    if smoke:
        ev = ev[::int(rolling["smoke_origin_step"])]
    if ev[-1] + H > len(dates) - 1:
        raise ValueError("the last evaluation origin needs all its horizons observed")
    pools = {s: list(range(s - H - P + 1, s - H + 1)) for s in ev}
    if min(min(v) for v in pools.values()) < first:
        raise ValueError("residual pools reach before the first forecast origin")
    prospective = []
    pro = rolling.get("prospective_origin")
    if pro:
        p_ = month_index(dates, pro)
        prospective = [p_]
        pools[p_] = list(range(p_ - H - P + 1, p_ - H + 1))
    a = dict(aci_cfg, **(aci_cfg.get("smoke") or {})) if smoke else aci_cfg
    aci_idx = list(range(month_index(dates, a["first_origin"]), month_index(dates, aci_cfg["last_origin"]) + 1))
    if aci_idx[-1] + 1 > len(dates) - 1:
        raise ValueError("ACI origins need their next month observed")
    needed = sorted(set(ev) | {x for v in pools.values() for x in v} | set(aci_idx) | set(prospective))
    return {"eval": ev, "pools": pools, "aci": aci_idx, "aci_window": int(a["window"]), "prospective": prospective,
            "aci_evaluate_from": month_index(dates, a["evaluate_from"]), "needed": needed, "first": first,
            "H": H, "P": P}


def quantile_tracking(scores: np.ndarray, window: int, target: float, lr: float) -> dict:
    """Bounded adaptive radius (amendment F6): the P part of conformal PID control.

    The radius starts at the static split-conformal radius of the first `window` scores and after
    each outcome moves by eta_t (miss_t - alpha), eta_t = lr x the largest score of the trailing
    window, never below 0. Unlike ACI on a finite window it never becomes unbounded.
    """
    s = np.asarray(scores, float)
    alpha = 1 - target
    T = len(s)
    radius = np.full(T, np.nan)
    covered = np.full(T, np.nan)
    q = None
    for t in range(T):
        if t < window:
            continue
        if q is None:
            q = conformal_radius(s[t - window:t], alpha)
            if not np.isfinite(q):
                q = float(np.max(s[t - window:t]))
        radius[t] = q
        miss = float(s[t] > q)
        covered[t] = 1.0 - miss
        eta = lr * float(np.max(s[t - window + 1:t + 1]))
        q = max(0.0, q + eta * (miss - alpha))
    return {"radius": radius, "covered": covered}


def ensemble_paths(pred: dict[str, np.ndarray], origins: list[int], Ylog: np.ndarray, levels: np.ndarray,
                   window: int = 12, min_origins: int = 6) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Equal-weight and horizon/level-selected combinations of point paths (amendment F4).

    pred: method -> (origins x H x n) log1p paths. At origin s and horizon h the selected path of a
    level is that of the method with the lowest mean |log error| over the last `window` origins p
    with p + h <= s (target observed at s); with fewer than `min_origins` such origins, equal weight.
    Returns (equal, selected, choices).
    """
    names = list(pred)
    stack = np.stack([pred[m] for m in names])                 # methods x origins x H x n
    equal = stack.mean(axis=0)
    selected = equal.copy()
    O, H, n = equal.shape
    pos = {s: k for k, s in enumerate(origins)}
    lv_names = list(dict.fromkeys(levels.tolist()))
    choices = []
    for k, s in enumerate(origins):
        for h in range(1, H + 1):
            past = [p for p in origins if p + h <= s][-window:]
            for lv in lv_names:
                cols = levels == lv
                if len(past) < min_origins:
                    choices.append({"origin": s, "h": h, "level": lv, "method": "equal weight", "n_past": len(past)})
                    continue
                pk = [pos[p] for p in past]
                obs = np.stack([Ylog[p + h, cols] for p in past])           # past x cols
                err = np.abs(stack[:, pk, h - 1][:, :, cols] - obs[None]).mean(axis=(1, 2))
                j = int(np.argmin(err))
                selected[k, h - 1, cols] = stack[j, k, h - 1, cols]
                choices.append({"origin": s, "h": h, "level": lv, "method": names[j], "n_past": len(past)})
    return equal, selected, pd.DataFrame(choices)

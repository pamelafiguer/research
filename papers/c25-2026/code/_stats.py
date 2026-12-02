# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Small inference helpers shared by stages 13, 14 and 17."""

from __future__ import annotations

import numpy as np


def holm(pvalues) -> np.ndarray:
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    idx = np.flatnonzero(ok)
    if not len(idx):
        return out
    order = idx[np.argsort(p[idx])]
    m = len(order)
    running = 0.0
    for r, i in enumerate(order):
        running = max(running, min(1.0, (m - r) * p[i]))
        out[i] = running
    return out


def block_indices(n: int, block: int, rng: np.random.Generator, length: int | None = None) -> np.ndarray:
    """Moving-block bootstrap indices of `length` (default n) from a series of n consecutive periods."""
    length = length or n
    block = max(1, min(block, n))
    starts = rng.integers(0, n - block + 1, size=int(np.ceil(length / block)))
    idx = np.concatenate([np.arange(s, s + block) for s in starts])
    return idx[:length]


def p_two_sided(boot: np.ndarray, null_value: float = 0.0) -> float:
    """Bootstrap two-sided p-value 2 * min(k_low + 1, k_high + 1) / (B + 1), capped at 1."""
    boot = np.asarray(boot, float)
    B = len(boot)
    lo = np.sum(boot <= null_value) + 1
    hi = np.sum(boot >= null_value) + 1
    return float(min(1.0, 2 * min(lo, hi) / (B + 1)))


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Split-conformal quantile ceil((n+1)(1-alpha))/n of non-conformity scores."""
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(s[min(k, n) - 1])

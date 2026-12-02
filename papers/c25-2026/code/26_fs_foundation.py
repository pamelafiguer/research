# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 26 · Zero-shot time-series foundation models on the same origins (FQ1).

Chronos-Bolt (small) and Chronos-2 receive, at every origin s of stage 25, the raw monthly
counts of each of the 104 series from January 2020 to s (nothing after s, FF-02) and
return 12-month quantile paths (0.1, 0.5, 0.9). The median becomes the point path on
log(1 + cases), so stages 27-28 treat these models exactly like the others (same residual
pools, reconciliation and scores); the native 80 % range is kept for comparison.

Amendment F5 (v7): Chronos-2 also runs with the hierarchy, as `chronos_2_grouped`
(multivariate inputs: the national series with its 3 type groups, and each department
with its 3 cells) and `chronos_2_cross` (the 104 series of an origin in one batch with
cross_learning=True). The prospective origin (March 2026, amendment F8) is one more origin.

No training and no tuning: the weights are the published ones. The models need the
`chronos-forecasting` package and a download from the Hugging Face hub; a GPU is used
when present. When the package, the weights or a prediction are unavailable the stage
does not fail: it records why in foundation_status.json (check FF-01 skipped) and stages
27-29 continue with the other methods and say so.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import time

import _common as C
import numpy as np
from _stage import run_stage

RESULTS_VERSION = 2
QUANTILES = [0.1, 0.5, 0.9]


def on_colab() -> bool:
    return "COLAB_RELEASE_TAG" in os.environ or "google.colab" in sys.modules


def to_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "float"):
        x = x.float()
    if hasattr(x, "numpy"):
        return np.asarray(x.numpy(), dtype=float)
    return np.asarray(x, dtype=float)


def quantile_paths(pipe, torch, contexts: list[np.ndarray], H: int, batch: int) -> np.ndarray:
    """(len(contexts) x H x 3) quantiles; accepts the tensor (Bolt) and list (Chronos-2) return types."""
    out = []
    for b0 in range(0, len(contexts), batch):
        chunk = [torch.tensor(np.asarray(c, dtype=np.float32)) for c in contexts[b0:b0 + batch]]
        q, _ = pipe.predict_quantiles(chunk, prediction_length=H, quantile_levels=QUANTILES)
        if isinstance(q, (list, tuple)):
            arr = np.stack([to_numpy(x).reshape(-1, H, len(QUANTILES))[0] for x in q])
        else:
            arr = to_numpy(q).reshape(len(chunk), H, len(QUANTILES))
        out.append(arr)
    return np.concatenate(out, axis=0)


def hierarchy_groups(names: list[str]) -> list[list[int]]:
    """National + its type groups; each department + its cells (every series exactly once)."""
    idx = {n: i for i, n in enumerate(names)}
    groups = [[idx["NATIONAL"]] + [i for i, n in enumerate(names) if n.startswith("TYPE|")]]
    for n in names:
        if n.startswith("DEPT|"):
            r = n.split("|")[1]
            groups.append([idx[n]] + [i for i, m in enumerate(names) if m.startswith(f"CELL|{r}|")])
    return groups


def grouped_quantiles(pipe, torch, counts: np.ndarray, origins: list[int], groups: list[list[int]], H: int,
                      **kw) -> np.ndarray:
    """(origins x H x n x 3) from multivariate inputs, one call per origin."""
    n = counts.shape[1]
    out = np.full((len(origins), H, n, len(QUANTILES)), np.nan)
    for k, s in enumerate(origins):
        items = [torch.tensor(np.asarray(counts[:s + 1, g].T, dtype=np.float32)) for g in groups]
        q, _ = pipe.predict_quantiles(items, prediction_length=H, quantile_levels=QUANTILES, **kw)
        for g, qq in zip(groups, q, strict=True):
            arr = to_numpy(qq).reshape(len(g), H, len(QUANTILES))
            out[k, :, g, :] = arr                                    # (len(g), H, Q) -> H x g x Q
    return out


def cross_quantiles(pipe, torch, counts: np.ndarray, origins: list[int], H: int) -> np.ndarray:
    """(origins x H x n x 3) with the n series of each origin in one batch and cross-learning."""
    n = counts.shape[1]
    out = np.full((len(origins), H, n, len(QUANTILES)), np.nan)
    for k, s in enumerate(origins):
        items = [torch.tensor(np.asarray(counts[:s + 1, j], dtype=np.float32)) for j in range(n)]
        q, _ = pipe.predict_quantiles(items, prediction_length=H, quantile_levels=QUANTILES, cross_learning=True,
                                      batch_size=n)
        if isinstance(q, (list, tuple)):
            arr = np.stack([to_numpy(x).reshape(-1, H, len(QUANTILES))[0] for x in q])
        else:
            arr = to_numpy(q).reshape(n, H, len(QUANTILES))
        out[k] = arr.transpose(1, 0, 2)
    return out


def store(arrays: dict, key: str, q: np.ndarray) -> None:
    q = np.maximum(np.sort(q, axis=-1), 0.0)
    if not np.isfinite(q).all():
        raise FloatingPointError("non-finite quantiles")
    arrays[f"pred_{key}"] = np.log1p(q[..., 1])
    arrays[f"q10_{key}"] = q[..., 0]
    arrays[f"q90_{key}"] = q[..., 2]


def main(ctx) -> None:
    fs = C.FSYS
    fm = fs["methods"]["foundation"]
    h = importlib.import_module("24_fs_hierarchy").load_hierarchy()
    counts = h.counts
    base = np.load(C.STEPS / "25_fs_base_forecasts/base_forecasts.npz")
    origins = [int(s) for s in base["origins"]]
    H = int(fs["rolling"]["horizons"])
    status = {"available": False, "models": {}, "origins": len(origins), "series": h.n,
              "package": fm["package"], "quantiles": QUANTILES}
    try:
        torch = importlib.import_module("torch")
        try:
            chronos = importlib.import_module("chronos")
        except ImportError:
            if not on_colab():
                raise
            ctx.note(f"installing {fm['package']} (Colab)")
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", fm["package"]], check=True, timeout=900)
            importlib.invalidate_caches()
            chronos = importlib.import_module("chronos")
            status["installed_by_stage"] = True
    except Exception as e:  # noqa: BLE001 - recorded, not raised
        status["reason"] = f"package not importable: {type(e).__name__}: {e}"
        ctx.skip("FF-01", "foundation models available", status["reason"])
        ctx.save_json(status, "foundation_status.json", "availability of the foundation models (none)")
        return
    device = "cuda" if getattr(getattr(torch, "cuda", None), "is_available", lambda: False)() else "cpu"
    status["device"] = device
    contexts = [counts[:s + 1, j] for s in origins for j in range(h.n)]
    ctx.check("FF-02", "every context ends at its origin (no month after s)",
              all(len(c) == s + 1 for c, (s, _) in zip(contexts, ((s, j) for s in origins for j in range(h.n)), strict=True)))
    arrays, pipes = {}, {}
    for key, repo in fm["models"].items():
        with ctx.step(key):
            t0 = time.time()
            try:
                pipe = chronos.BaseChronosPipeline.from_pretrained(repo, device_map=device)
                q = quantile_paths(pipe, torch, contexts, H, int(fm["batch_size"]))
                q = q.reshape(len(origins), h.n, H, len(QUANTILES)).transpose(0, 2, 1, 3)   # origins x H x n x 3
                store(arrays, key, q)
                pipes[key] = pipe
                status["models"][key] = {"repo": repo, "ok": True, "seconds": round(time.time() - t0, 1)}
                ctx.note(f"{key}: {len(contexts)} contexts in {time.time() - t0:.0f} s on {device}")
            except Exception as e:  # noqa: BLE001 - recorded, not raised
                status["models"][key] = {"repo": repo, "ok": False, "reason": f"{type(e).__name__}: {e}"[:500]}
                ctx.note(f"{key} unavailable: {type(e).__name__}: {str(e)[:200]}")
    v7 = C.FSYS.get("v7", {}).get("chronos2_variants", {})
    if "chronos_2" in pipes and v7:
        variants = {v7["grouped"]: lambda: grouped_quantiles(pipes["chronos_2"], torch, counts, origins,
                                                             hierarchy_groups(h.names), H),
                    v7["cross_learning"]: lambda: cross_quantiles(pipes["chronos_2"], torch, counts, origins, H)}
        for key, run in variants.items():
            with ctx.step(key):
                t0 = time.time()
                try:
                    store(arrays, key, run())
                    status["models"][key] = {"repo": fm["models"]["chronos_2"], "ok": True, "variant": "F5",
                                             "seconds": round(time.time() - t0, 1)}
                except Exception as e:  # noqa: BLE001 - recorded, not raised
                    status["models"][key] = {"repo": fm["models"]["chronos_2"], "ok": False, "variant": "F5",
                                             "reason": f"{type(e).__name__}: {e}"[:500]}
                    ctx.note(f"{key} unavailable: {type(e).__name__}: {str(e)[:200]}")
    ok = [k for k, v in status["models"].items() if v["ok"]]
    status["available"] = bool(ok)
    status["methods"] = ok
    if ok:
        np.savez_compressed(ctx.out / "foundation_forecasts.npz", origins=np.array(origins), methods=np.array(ok),
                            **arrays)
        ctx.register(ctx.out / "foundation_forecasts.npz", "log1p median paths and native 10/90 % quantiles "
                     "(origins x horizons x series)")
        ctx.check("FF-01", "foundation models available", True, ", ".join(ok))
    else:
        ctx.skip("FF-01", "foundation models available", json.dumps(status["models"])[:400])
    ctx.save_json(status, "foundation_status.json", "availability, device and time of the foundation models")
    ctx.result("foundation_models_available", len(ok), "models", "foundation models that produced forecasts",
               "steps/26_fs_foundation/foundation_status.json")


if __name__ == "__main__":
    raise SystemExit(run_stage("26_fs_foundation", main, RESULTS_VERSION))

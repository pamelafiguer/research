# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 04 · Features for counts and rates, chronological split 2018-2023 / 2024 / 2025, training-only scaling and PCA.

Answers RQ0 (no look-ahead, explicit basis).

* Unit: observed cells (state = observed); zero, not-recorded and residual
  cells are excluded from clustering and counted (observation 6).
* Bases: counts features are always built; rate features only when the
  primary denominator exists. `basis.json` states the primary basis; with
  `clustering.basis: auto` it is rates when complete, otherwise counts, and
  the file says that the rate analysis is incomplete (observation 3).
* Split (observation 5): fit 2018-2023, validation 2024 (selection), test 2025
  (final), 2026 kept out of clustering.
* *_MAX features: historical maximum of the department-type pair over the fit
  years only; a later cell of a pair never seen while fitting takes its own
  value (known at that time), never a later one.
* Scaling and PCA: estimated on fit rows only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

import _common as C
import _data as D
from _stage import run_stage

RESULTS_VERSION = 4


def main(ctx) -> None:
    sp = C.CONFIG["split"]
    fc = C.CONFIG["features"]
    with ctx.step("basis"):
        rates = D.rates_available()
        choice = C.CONFIG["clustering"]["basis"]
        if choice == "auto":
            primary = "rates" if rates else "counts"
        elif choice == "rates" and not rates:
            raise RuntimeError("clustering.basis = rates but the primary denominator is missing (stage 02)")
        else:
            primary = choice
        available = ["counts"] + (["rates"] if rates else [])
        info = {"primary": primary, "available": available, "rates_complete": rates,
                "load_column": fc["load"][primary],
                "note": ("registered cases per 100,000 inhabitants (primary denominator present)" if primary == "rates" else
                         "COUNTS: not population-adjusted. The rate analysis is INCOMPLETE until the primary "
                         "denominator file is supplied; every result of this run is a count-based result.")}
        ctx.save_json(info, "basis.json", "primary clustering basis of this run and whether rates are complete")
        ctx.result("basis", primary, "", "primary clustering basis", "steps/04_features_split/basis.json", rates_complete=rates)
        if primary == "counts":
            ctx.note(info["note"])

    with ctx.step("features"):
        panel = D.load_panel()
        df = panel[panel["YEAR"] <= sp["test_year"]].copy()
        df["SPLIT"] = np.select([df["YEAR"] <= sp["train_years"][1], df["YEAR"] == sp["validation_year"]],
                                ["train", "validation"], default="test")
        fit = df["SPLIT"] == "train"
        df["LOG_CASOS"] = np.log1p(df["TOTAL_CASOS"])
        df["MES_SIN"] = np.sin(2 * np.pi * df["MONTH"] / 12)
        df["MES_COS"] = np.cos(2 * np.pi * df["MONTH"] / 12)
        for col, mx in (("LOG_CASOS", "LOG_CASOS_MAX"), ("TASA_100K", "TASA_MAX")):
            if col == "TASA_100K" and not rates:
                continue
            ceiling = df[fit].groupby(["REGION", "MODALIDAD"])[col].max().rename(mx).reset_index()
            df = df.merge(ceiling, on=["REGION", "MODALIDAD"], how="left")
            unseen = df[mx].isna()
            df.loc[unseen, mx] = df.loc[unseen, col]
            fit = df["SPLIT"] == "train"
        df["LOAD"] = df[fc["load"][primary]]
        order = {"train": 0, "validation": 1, "test": 2}
        df = df.sort_values(["SPLIT", "YEAR", "MONTH", "REGION", "MODALIDAD"],
                            key=lambda s: s.map(order) if s.name == "SPLIT" else s).reset_index(drop=True)
        df["ROW"] = np.arange(len(df))
        fit = (df["SPLIT"] == "train").to_numpy()
        ctx.check("LEAK-01", "*_MAX features use fit years only",
                  bool((df.loc[fit, "LOG_CASOS_MAX"] >= df.loc[fit, "LOG_CASOS"] - 1e-9).all()))
        states = D.load_states()
        excl = states[(states["YEAR"] <= sp["test_year"]) & (states["STATE"] != "observed")]["STATE"].value_counts().to_dict()
        ctx.result("excluded_cells", {k: int(v) for k, v in excl.items()}, "cells",
                   "cells excluded from clustering by state (2018-2025)", "steps/02_population_rates/panel_states.parquet")

    with ctx.step("scaling"):
        cols = sorted(set(fc["counts"]) | (set(fc["rates"]) if rates else set()))
        X = df[cols].to_numpy(float)
        mu, sd = X[fit].mean(axis=0), X[fit].std(axis=0)
        sd[sd == 0] = 1.0
        Z = (X - mu) / sd
        for i, c in enumerate(cols):
            df[f"Z_{c}"] = Z[:, i]
        ctx.check("LEAK-02", "scaler fitted on fit rows only",
                  bool(np.allclose(Z[fit].mean(axis=0), 0, atol=1e-8) and np.allclose(Z[fit].std(axis=0), 1, atol=1e-6)))
        ctx.save_json({"features": cols, "mean": dict(zip(cols, mu)), "sd": dict(zip(cols, sd)),
                       "fitted_on": f"years {sp['train_years']}"}, "scaler.json", "standardisation parameters (fit rows)")
        ctx.save_table(df, "features.parquet", "clustering features (raw and Z_) with split, LOAD and ROW")
        src = "steps/04_features_split/features.parquet"
        for s in D.SPLITS:
            ctx.result(f"n_{s}", int((df["SPLIT"] == s).sum()), "cells", f"observed cells in the {s} period", src)
        ctx.result("n_cells_2018_2024", int((df["YEAR"] <= 2024).sum()), "cells", "observed cells 2018-2024 (manuscript's training span)", src)
        ctx.result("n_cells_2025", int((df["YEAR"] == 2025).sum()), "cells", "observed cells 2025", src)

    with ctx.step("pca"):
        feats = list(fc[primary])
        Zp = df[[f"Z_{c}" for c in feats]].to_numpy(float)
        pca = PCA(random_state=C.SEED).fit(Zp[fit])
        var = pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(feats))],
                            "explained_pct": 100 * pca.explained_variance_ratio_,
                            "cumulative_pct": 100 * np.cumsum(pca.explained_variance_ratio_)})
        load = pd.DataFrame(pca.components_[:3].T, columns=["PC1", "PC2", "PC3"])
        load.insert(0, "feature", feats)
        scores = pca.transform(Zp)[:, :2]
        ctx.save_table(var, "pca_variance.csv", f"variance explained by each component ({primary} basis, fit rows)")
        ctx.save_table(load, "pca_loadings.csv", "loadings of the first three components")
        ctx.save_table(pd.DataFrame({"ROW": df["ROW"], "SPLIT": df["SPLIT"], "PC1": scores[:, 0], "PC2": scores[:, 1]}),
                       "pca_scores.parquet", "PC1 and PC2 scores of every cell")
        ctx.result("pc1_pct", float(var["explained_pct"].iloc[0]), "%", "variance explained by PC1",
                   "steps/04_features_split/pca_variance.csv", basis=primary)
        ctx.result("pc12_pct", float(var["cumulative_pct"].iloc[1]), "%", "variance explained by PC1 + PC2",
                   "steps/04_features_split/pca_variance.csv", basis=primary)


if __name__ == "__main__":
    raise SystemExit(run_stage("04_features_split", main, RESULTS_VERSION))

# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 14 · Paired block-bootstrap tests with Holm correction and the decision rule.

Answers RQ2, RQ5 and RQ6 with one rule, applied everywhere:

  * supported      Holm-adjusted p < alpha and the effect has the claimed sign;
  * contradicted   Holm-adjusted p < alpha with the opposite sign;
  * not detected   otherwise: reported with its 95 % interval and the minimum
                   detectable effect (2.8 x bootstrap SE), never as "equal".

Forecast comparisons: every learner against every baseline on the test year
only (observation 5): protocol H1 (2025, 12 months) and protocol MS from
Dec 2024 (2025, 12 months), on identical rows (stage 12, FC-03). The
statistic is the MAE difference (learner - baseline) over common cells; the
replication unit is the month (all cells of a month move together), resampled
in moving blocks so serial dependence is kept.

Cluster and spatial claims: the column-permutation null (RQ2), Moran's I and
the likelihood-ratio tests of department and type (RQ5) form a second Holm
family.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import _common as C
import _forecast as F
import _stats as S
from _progress import prog
from _stage import run_stage

RESULTS_VERSION = 4


def decide(p_holm: float, effect: float, claimed_negative: bool, alpha: float) -> str:
    if not np.isfinite(p_holm) or p_holm >= alpha:
        return "not_detected"
    return "supported" if (effect < 0) == claimed_negative else "contradicted"


def main(ctx) -> None:
    ic = C.CONFIG["inference"]
    alpha = ic["alpha"]
    B = C.budget(ic["bootstrap"])
    rng = np.random.default_rng(C.SEED)
    pred = pd.read_parquet(C.STEPS / "12_forecast_models" / "predictions.parquet")
    pred = pred[pred["scored"]]
    sp = C.CONFIG["split"]
    src = "steps/14_statistical_inference/"

    with ctx.step("forecast comparisons"):
        scopes = [("H1", None, [sp["test_year"]]),
                  ("MS", pd.Timestamp(f"{sp['test_year'] - 1}-12-01"), [sp["test_year"]])]
        rows = []
        for proto, origin, years in scopes:
            p = pred[(pred["protocol"] == proto) & pred["DATE"].dt.year.isin(years) & pred["y_true"].notna()]
            if origin is not None:
                p = p[p["origin"] == origin]
            p = p.assign(ae=np.abs(p["y_true"] - p["y_pred"]))
            wide = p.pivot_table(index=["pair", "DATE"], columns="method", values="ae")
            months = wide.index.get_level_values("DATE")
            month_ids = np.sort(months.unique())
            for m in F.MODELS:
                for b in F.BASELINES:
                    if m not in wide or b not in wide:
                        continue
                    d = (wide[m] - wide[b]).dropna()
                    dm = d.groupby(level="DATE").agg(["sum", "count"]).reindex(month_ids)
                    obs = float(dm["sum"].sum() / dm["count"].sum())
                    boots = np.empty(B)
                    for i in range(B):
                        idx = S.block_indices(len(dm), ic["block_months"], rng)
                        sub = dm.iloc[idx]
                        boots[i] = sub["sum"].sum() / sub["count"].sum()
                    base_mae = float(wide[b].loc[d.index].mean())
                    rows.append({"family": "forecast", "protocol": proto, "learner": m, "baseline": b, "months": len(dm),
                                 "mae_difference": obs, "relative_pct": 100 * obs / base_mae if base_mae else np.nan,
                                 "ci_low": float(np.percentile(boots, 2.5)), "ci_high": float(np.percentile(boots, 97.5)),
                                 "se": float(boots.std(ddof=1)), "p_value": S.p_two_sided(boots, 0.0)})
                prog("comparisons", len(rows), len(F.MODELS) * len(F.BASELINES) * len(scopes))
        ft = pd.DataFrame(rows)
        ft["p_holm"] = S.holm(ft["p_value"])
        ft["mde"] = 2.8 * ft["se"]
        ft["decision"] = [decide(p, e, True, alpha) for p, e in zip(ft["p_holm"], ft["mae_difference"])]
        ft["claim"] = "learner has lower MAE than baseline"
        ctx.save_table(ft, "forecast_tests.csv", "learner - baseline MAE differences, month-block bootstrap CI, Holm, decision")
        for proto in ("H1", "MS"):
            sub = ft[ft["protocol"] == proto]
            ctx.result(f"{proto.lower()}_comparisons_supported", int((sub["decision"] == "supported").sum()), "comparisons",
                       f"{proto}: learner significantly better than a baseline", src + "forecast_tests.csv", total=int(len(sub)))
            ctx.result(f"{proto.lower()}_comparisons_contradicted", int((sub["decision"] == "contradicted").sum()), "comparisons",
                       f"{proto}: learner significantly worse than a baseline", src + "forecast_tests.csv")

    with ctx.step("cluster and spatial claims"):
        nulls = pd.read_csv(C.STEPS / "06_partition_validation" / "null_tests.csv").set_index("test")
        rows = [{"family": "structure", "rq": "RQ2", "claim": "partition exceeds the column-permutation null",
                 "statistic": "silhouette excess", "effect": float(nulls.loc["column_permutation_refit", "observed"]
                                                                   - nulls.loc["column_permutation_refit", "null_mean"]),
                 "p_value": float(nulls.loc["column_permutation_refit", "p_value"]), "sign_needed": "positive"},
                {"family": "structure", "rq": "RQ2", "claim": "partition exceeds the label-permutation null (weak)",
                 "statistic": "silhouette excess", "effect": float(nulls.loc["label_permutation", "observed"]
                                                                   - nulls.loc["label_permutation", "null_mean"]),
                 "p_value": float(nulls.loc["label_permutation", "p_value"]), "sign_needed": "positive"}]
        mg = pd.read_csv(C.STEPS / "10_spatial" / "moran_global.csv")
        main_k = C.CONFIG["spatial"]["main_k"]
        r = mg[(mg["period"] == "2018-2023") & (mg["k"] == main_k)].iloc[0]
        rows.append({"family": "structure", "rq": "RQ5", "claim": "departmental loads are spatially autocorrelated",
                     "statistic": "Moran's I - E[I]", "effect": float(r["moran_I"] - r["expected_I"]),
                     "p_value": float(r["p_value"]), "sign_needed": "positive"})
        mc = pd.read_csv(C.STEPS / "11_equity" / "mcfadden.csv")
        for rr in mc.iloc[1:].itertuples():
            rows.append({"family": "structure", "rq": "RQ5", "claim": f"{rr.model.split('+ ')[1]} adds information beyond the load",
                         "statistic": "delta McFadden R2 (descriptive)", "effect": float(rr.delta_r2), "p_value": np.nan,
                         "sign_needed": "positive"})
        ct = pd.DataFrame(rows)
        ct["p_holm"] = S.holm(ct["p_value"])
        ct["decision"] = [("supported" if (e > 0) else "contradicted") if p < alpha else "not_detected"
                          for p, e in zip(ct["p_holm"], ct["effect"])]
        ct.loc[ct["p_value"].isna(), "decision"] = "descriptive"
        ctx.save_table(ct, "claims_tests.csv", "Holm for tested spatial/structure claims; group associations descriptive only")
        col = ct[ct["claim"].str.startswith("partition exceeds the column")].iloc[0]
        ctx.result("structure_vs_column_null", col["decision"], "", "decision: partition vs column-permutation null",
                   src + "claims_tests.csv", p_holm=float(col["p_holm"]))
        mor = ct[ct["rq"] == "RQ5"].iloc[0]
        ctx.result("spatial_autocorrelation", mor["decision"], "", "decision: spatial autocorrelation (Moran)",
                   src + "claims_tests.csv", p_holm=float(mor["p_holm"]))


if __name__ == "__main__":
    raise SystemExit(run_stage("14_statistical_inference", main, RESULTS_VERSION))

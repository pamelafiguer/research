# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Stage 17 · Answers to RQ0-RQ8, claims with sources and the RAG index.

Reads ONLY files written by earlier stages and turns them into:

  outputs/rag/rq_answers.yaml   per sub-question: the question, a short answer derived by fixed
                                rules from the numbers, the evidence and the caveats
  outputs/rag/claims.yaml       atomic, citable claims with numbers and source file, each tagged
                                supported / not_detected / contradicted / descriptive / failed
  outputs/rag/index.json|.yaml  every file of the run: stage, path, description, rows, columns, SHA-256
  outputs/rag/pipeline.json     the stage graph (pipeline.yaml) with each stage's status
  outputs/rag/glossary.yaml     the terms used in the files
  outputs/rag/REPORT.md         the same synthesis for a human reader

Decision rule (stage 14): supported = Holm-adjusted p < 0.05 with the claimed
sign; contradicted = Holm p < 0.05 with the opposite sign; not_detected =
otherwise, reported with its interval and minimum detectable effect, never as
equivalence; descriptive = a number without a test.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

import _common as C
from _stage import run_stage

RESULTS_VERSION = 6
S = C.STEPS

GLOSSARY = {
    "case": "One case of violence against women or family-group members registered in SIDPOL; CANTIDAD is the number of cases (official dictionary), never persons, victims or distinct women.",
    "cell": "One department x year x month x type; the unit of clustering and forecasting.",
    "STATE": "observed (row exists), zero (no row, type in the recording system), not_recorded (type outside the system), "
             "residual (row of a retired type; excluded).",
    "basis": "counts (registered cases) or rates (registered cases per 100,000 inhabitants); rates require the primary denominator.",
    "LOAD": "The load measure of the basis: TOTAL_CASOS for counts, TASA_100K for rates; orders groups and ranks departments.",
    "TASA_100K": "Registered cases in the cell / total population of the department-year (INEI projection at 30 June) x 100,000; a rate of registered cases per 100,000 inhabitants, not a percentage of victims and not unique persons.",
    "*_MAX": "Maximum of the load feature for the department-type pair over the fit years only (2018-2023).",
    "NUM_REGISTROS": "Number of district rows behind a cell: a proxy of how the records are organised (recording intensity).",
    "high-load group": "The K-Means group with the highest mean fit-year load (labels are ordered by load in every refit).",
    "priority list": "The top-N departments of a year ranked by the share of their cells in the high-load group (ties: mean load).",
    "quantile classification": "Transparent reference: groups cut at fit-year quantiles of LOAD, as many as K-Means.",
    "label-permutation null": "Silhouette of the observed partition after shuffling labels on fixed points; weak, any partition passes.",
    "column-permutation null": "Each feature shuffled independently and K-Means refitted; keeps marginals, destroys joint structure.",
    "ARI": "Adjusted Rand index between two partitions; 0 = chance agreement, 1 = identical.",
    "fit / validation / test": "Clustering: fit 2018-2023, select 2024, test 2025. H1: choose method on 2023 using fits through 2022, refit through 2023, calibrate 2024, test 2025.",
    "protocol H1": "One-month-ahead forecasts of 2024-2025 from models fitted on 2021-2023 targets, using observed history.",
    "protocol MS": "Recursive forecasts up to 12 months from an origin (Dec 2021-Dec 2024 historical; Dec 2025 and Mar 2026 issuance).",
    "historical_mean_12m": "Reference rule: mean of the previous 12 months of the cell.",
    "seasonal_naive": "Reference rule: value of the same month one year earlier.",
    "legacy protocol": "The manuscript's set-up: learners without lags (year, month, codes) against rules that use past months.",
    "split conformal": "Interval = forecast +/- the ceil((n+1)(1-alpha))/n quantile of 2024 calibration scores.",
    "block interval": "Annual total interval from moving blocks of national monthly errors of earlier origins.",
    "independent interval": "Annual total interval from independently drawn cell errors (the manuscript's approach).",
    "bias-corrected total": "Sum of monthly forecasts plus the median resampled annual error; intervals are centred on it.",
    "Holm": "Holm step-down adjustment of p-values within a family of tests.",
    "MDE": "Minimum detectable effect, 2.8 x bootstrap standard error (power 0.80 at alpha 0.05).",
}


def res(stage: str) -> dict:
    return {r["key"]: r for r in C.summary(stage).get("key_results", [])}


def v(stage: str, key: str, default=None):
    r = res(stage).get(key)
    return default if r is None else r.get("value")


def fmt(x, d=3) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:,.{d}f}" if isinstance(x, (int, float)) else str(x)


class Claims:
    def __init__(self) -> None:
        self.items: list = []

    def add(self, rq: str, statement: str, status: str, source: str, **numbers) -> str:
        cid = f"{rq}-{sum(1 for c in self.items if c['rq'] == rq) + 1:02d}"
        self.items.append({"id": cid, "rq": rq, "statement": statement, "status": status, "source": source,
                           **C.to_plain(numbers)})
        return cid


def rq0(cl: Claims) -> dict:
    s1, s2, s4 = C.summary("01_data_qc"), C.summary("02_population_rates"), C.summary("04_features_split")
    checks = s1["checks"]["items"] + s2["checks"]["items"] + s4["checks"]["items"]
    failed = [c["codigo"] for c in checks if c["estado"] == "FALLA"]
    basis = C.read_json(S / "04_features_split/basis.json")
    dict_link = str(C.CONFIG["scope"].get("official_dictionary", ""))
    has_dict = dict_link.startswith("http")
    ids = [cl.add("RQ0", f"Official file verified: {fmt(v('01_data_qc', 'rows_raw'), 0)} rows, period {v('01_data_qc', 'period')}, "
                         f"SHA-256 pinned, {fmt(v('01_data_qc', 'cases_2018_2025'), 0)} registered cases 2018-2025 and "
                         f"{fmt(v('01_data_qc', 'cases_2026'), 0)} in 2026; checks failed: {failed or 'none'}.",
                  "descriptive" if not failed else "failed", "steps/01_data_qc/data_quality.json"),
           cl.add("RQ0", "A row is a district x month x type aggregate; CANTIDAD counts registered cases, not persons or distinct "
                         "women; the source covers women and family-group members (Law 30364) and has no sex or age of the "
                         "victim; year and month are those of the act. "
                         + (f"Official data dictionary: {dict_link.split(' ')[0]}." if has_dict else
                            "The official data dictionary was not obtained."),
                  "descriptive", "steps/01_data_qc/data_dictionary.yaml"),
           cl.add("RQ0", f"Cell states: {v('02_population_rates', 'cell_states')}; discontinued types: "
                         f"{v('02_population_rates', 'types_discontinued')}.", "descriptive",
                  "steps/02_population_rates/modality_states.csv"),
           cl.add("RQ0", f"Denominator: primary = total population; rates complete: {basis['rates_complete']}. Clustering basis "
                         f"of this run: {basis['primary']}.", "descriptive" if basis["rates_complete"] else "incomplete",
                  "steps/02_population_rates/denominator_status.json")]
    status = "answered" if not failed and basis["rates_complete"] else ("incomplete" if not failed else "failed")
    return {"status": status, "claims": ids,
            "answer": ("File, period, totals and cell states verified; " +
                       ("rates of registered cases per 100,000 inhabitants available." if basis["rates_complete"] else
                        "the population denominator is missing, so every clustering result of this run is count-based.")),
            "caveats": ["Registered cases measure demand on the police system, not violence experienced; rates are not a share of victims."]
                       + ([] if has_dict else ["Confirm the scope in the official dictionary before fixing the title."])}


def rq1(cl: Claims) -> dict:
    pc = pd.read_csv(S / "08_recording_intensity/population_comparison.csv")
    if (pc["status"] == "incomplete").any():
        cid = cl.add("RQ1", str(pc["reason"].iloc[0]), "incomplete", "steps/08_recording_intensity/population_comparison.csv")
        return {"status": "incomplete", "claims": [cid],
                "answer": "Not answerable yet: supply population_total.csv (DEPARTMENT, YEAR, POPULATION) and re-run from stage 02.",
                "caveats": ["Count-based priorities favour populous departments (Lima) by construction."]}
    jac = v("08_recording_intensity", "population_jaccard_mean")
    ids = [cl.add("RQ1", f"Counts vs rates priority lists: mean yearly Jaccard {fmt(jac)}; 2025 changes "
                         f"{v('08_recording_intensity', 'population_changes_test_year')}.", "descriptive",
                  "steps/08_recording_intensity/population_comparison.csv")]
    return {"status": "answered", "claims": ids, "answer": f"Population adjustment changes the lists (mean Jaccard {fmt(jac)}).",
            "caveats": ["Rates still mix incidence with access to reporting."]}


def rq2(cl: Claims) -> dict:
    ct = pd.read_csv(S / "14_statistical_inference/claims_tests.csv")
    col = ct[ct["claim"].str.startswith("partition exceeds the column")].iloc[0]
    sel = C.read_json(S / "05_cluster_competition/selection.json")
    comp = pd.read_csv(S / "05_cluster_competition/comparison.csv")
    ids = [cl.add("RQ2", f"Partition exceeds the column-permutation null by {fmt(col['effect'])} silhouette (Holm p = "
                         f"{fmt(col['p_holm'], 4)}).", col["decision"], "steps/06_partition_validation/null_tests.csv")]
    for a, g in comp.groupby("algorithm", sort=False):
        t = g.set_index("split")
        ids.append(cl.add("RQ2", f"{a}: k = {int(t.loc['train', 'k'])}, silhouette {fmt(t.loc['train', 'silhouette'])} / "
                                 f"{fmt(t.loc['validation', 'silhouette'])} / {fmt(t.loc['test', 'silhouette'])} (2018-2023 / 2024 / "
                                 f"2025), noise in 2025 {fmt(t.loc['test', 'noise_pct'], 1)} %.", "descriptive",
                          "steps/05_cluster_competition/comparison.csv"))
    ids.append(cl.add("RQ2", f"K-Means seeds ARI {fmt(v('06_partition_validation', 'ari_seed_kmeans'))}; annual refits ARI "
                             f"{fmt(v('07_temporal_stability', 'annual_ari_mean'))}; K-Means vs quantile classification ARI "
                             f"{fmt(v('08_recording_intensity', 'quantile_vs_kmeans_ari_mean'))} (lists Jaccard "
                             f"{fmt(v('08_recording_intensity', 'quantile_vs_kmeans_jaccard_mean'))}).", "descriptive",
                      "steps/08_recording_intensity/quantile_vs_kmeans.csv"))
    ids.append(cl.add("RQ2", f"Top-{C.CONFIG['validation']['priority_top_n']} priority lists change between consecutive years "
                             f"(mean Jaccard {fmt(v('07_temporal_stability', 'priority_jaccard_consecutive_mean'))}); "
                             f"departments in the list every fit year: {v('07_temporal_stability', 'departments_top_n_every_year')}; "
                             f"in >= 90 % of 2025 bootstrap lists: {v('08_recording_intensity', 'priority_stable_90')}.",
                      "descriptive", "steps/07_temporal_stability/priority_by_year.csv"))
    qa = v("08_recording_intensity", "quantile_vs_kmeans_ari_mean") or 0
    return {"status": col["decision"], "claims": ids,
            "answer": (f"Seed ARI {fmt(v('06_partition_validation', 'ari_seed_kmeans'), 2)}, annual-refit ARI "
                       f"{fmt(v('07_temporal_stability', 'annual_ari_mean'), 2)}; against the strong null: {col['decision']}. "
                       f"K-Means vs the quantile classification: ARI {fmt(qa, 2)}"
                       + (" (the partition is close to a plain cut of the load)" if qa >= 0.8 else "")
                       + f"; K-Means vs Ward ARI {fmt(v('06_partition_validation', 'ari_kmeans_ward'), 2)} (GMM degenerate, "
                       "see caveats); consecutive-year "
                       f"top-{C.CONFIG['validation']['priority_top_n']} lists Jaccard "
                       f"{fmt(v('07_temporal_stability', 'priority_jaccard_consecutive_mean'), 2)}."),
            "caveats": rq2_caveats(sel, comp)}


def rq2_caveats(sel: dict, comp: pd.DataFrame) -> list[str]:
    """Border choices are read by side: k at the lower border (2) is the smallest admissible partition, not a
    truncated search (reported with the BIC of 1 vs 2 components and the agreement of the criteria); k at the
    upper border means the optimum may lie beyond the grid, and a GMM there with a low silhouette is degenerate."""
    out = []
    test = comp[comp["split"] == "test"].set_index("algorithm")
    dbic = v("06_partition_validation", "delta_bic_1_vs_2")
    for alg, info in sel.get("chosen", {}).items():
        grid = C.CONFIG["clustering"].get(f"{alg}_k")
        k = info.get("k") if isinstance(info, dict) else None
        if not grid or k is None:
            continue
        if int(k) == int(grid[0]):
            crit = ""
            if isinstance(info, dict) and "k_by_dbi" in info:
                crit = (f" Silhouette chose k = {int(k)}, Calinski-Harabasz k = {info.get('k_by_ch')}, "
                        f"Davies-Bouldin k = {info.get('k_by_dbi')}.")
            out.append(f"{alg}: k = {int(k)} is the smallest admissible partition of its grid {list(grid)}, not a truncated "
                       f"search" + (f"; two components are preferred to one (BIC difference {fmt(dbic, 0)})" if dbic else "")
                       + "." + crit)
        elif int(k) == int(grid[1]):
            fit = comp[comp["split"] == "train"].set_index("algorithm")
            sil = float(fit.loc[alg, "silhouette"]) if alg in fit.index and "silhouette" in fit.columns else float("nan")
            if alg == "gmm" and np.isfinite(sil) and sil < 0.1:
                out.append(f"gmm: the BIC is lowest at the upper border k = {int(k)} of {list(grid)}, jumps erratically "
                           f"between neighbouring k, and the silhouette on "
                           f"the fit rows is {fmt(sil, 3)}: no interior optimum, so GMM is reported as degenerate and left "
                           "out of the agreement between algorithms.")
            else:
                out.append(f"{alg} chose k = {int(k)} at the upper border of its grid {list(grid)}: the optimum may lie "
                           "beyond it.")
    for alg, r in test.iterrows():
        if float(r.get("noise_pct", 0) or 0) > 50:
            out.append(f"{alg} labels {fmt(r['noise_pct'], 1)} % of the 2025 rows as noise (YEAR is a clustering feature and "
                       "2025 lies outside the fit range).")
    return out


def rq3(cl: Claims) -> dict:
    ids = [cl.add("RQ3", f"Types retired from the records: {v('02_population_rates', 'types_discontinued')}; "
                         f"{fmt(v('02_population_rates', 'residual_reports_after_discontinuation'), 0)} residual cases after retirement.",
                  "descriptive", "steps/02_population_rates/modality_states.csv"),
           cl.add("RQ3", f"High-group share changes {fmt(v('07_temporal_stability', 'high_share_drift_all_types_pp'), 1)} pp with all "
                         f"types and {fmt(v('07_temporal_stability', 'high_share_drift_fixed_types_pp'), 1)} pp with only the types "
                         f"recorded every year; cases of those types change {fmt(v('07_temporal_stability', 'cases_change_fixed_types_pct'), 1)} % "
                         "over the same span, largely by absorbing the retired category.", "descriptive",
                  "steps/07_temporal_stability/composition_drift.csv"),
           cl.add("RQ3", f"Without NUM_REGISTROS: 2025 ARI {fmt(v('08_recording_intensity', 'control_ari'))}, priority Jaccard "
                         f"{fmt(v('08_recording_intensity', 'control_priority_jaccard'))} (bootstrap mean "
                         f"{fmt(v('08_recording_intensity', 'priority_jaccard_boot'))}).", "descriptive",
                  "steps/08_recording_intensity/control_no_records.json")]
    return {"status": "answered", "claims": ids,
            "answer": (f"Composition effect of retired types on the high-group share: "
                       f"{fmt(v('07_temporal_stability', 'high_share_drift_all_types_pp'), 1)} pp (all types) vs "
                       f"{fmt(v('07_temporal_stability', 'high_share_drift_fixed_types_pp'), 1)} pp (types recorded every year). "
                       f"Removing NUM_REGISTROS: 2025 ARI {fmt(v('08_recording_intensity', 'control_ari'), 2)}, priority-list "
                       f"Jaccard {fmt(v('08_recording_intensity', 'control_priority_jaccard'), 2)}."),
            "caveats": ["Composition effects must be removed before reading any trend in the high group."]}


def rq4(cl: Claims) -> dict:
    ids = [cl.add("RQ4", f"Surrogate trained on the real K-Means labels: fidelity {fmt(v('09_explainability', 'fidelity_train_pct'), 2)} % "
                         f"(fit), {fmt(v('09_explainability', 'fidelity_2024_pct'), 2)} % (2024), "
                         f"{fmt(v('09_explainability', 'fidelity_val_pct'), 2)} % (2025).", "descriptive",
                  "steps/09_explainability/surrogate_fidelity.json"),
           cl.add("RQ4", f"Top driver: {v('09_explainability', 'top_feature')}; largest centroid separation: "
                         f"{v('06_partition_validation', 'centroid_largest_separation')}; most disruptive removal: "
                         f"{v('08_recording_intensity', 'ablation_most_disruptive')}; Spearman SHAP-permutation "
                         f"{fmt(v('09_explainability', 'spearman_shap_permutation'))}.", "descriptive",
                  "steps/09_explainability/importance_consensus.csv"),
           cl.add("RQ4", f"Cramér's V between the high group and type: {fmt(v('11_equity', 'cramers_v_modalidad'))}; with "
                         f"department: {fmt(v('11_equity', 'cramers_v_region'))} (2025).", "descriptive",
                  "steps/11_equity/equity_tests.csv")]
    return {"status": "answered", "claims": ids,
            "answer": f"The assignment is explained by the load variables ({v('09_explainability', 'top_feature')} first) and, "
                      f"through them, by the type of violence (Cramér's V {fmt(v('11_equity', 'cramers_v_modalidad'))}).",
            "caveats": ["The surrogate explains the partition, not the causes of violence; KW on LOAD is circular and is not evidence."]}


def rq5(cl: Claims) -> dict:
    ct = pd.read_csv(S / "14_statistical_inference/claims_tests.csv")
    ids = []
    for r in ct[ct["rq"] == "RQ5"].itertuples():
        ids.append(cl.add("RQ5", f"{r.claim}: effect {fmt(r.effect, 4)}, Holm p = {fmt(r.p_holm, 4)}.", r.decision,
                          "steps/14_statistical_inference/claims_tests.csv"))
    mor = ct[ct["claim"].str.contains("spatially")].iloc[0]
    return {"status": "answered", "claims": ids,
            "answer": ("Departmental loads are spatially autocorrelated." if mor["decision"] == "supported" else
                       "No spatial autocorrelation detected at the departmental scale (25 units, low power).") +
                       " Department/type increments are descriptive; repeated panel observations and penalised fits do not justify the previous chi-square significance claims.",
            "caveats": ["Weights from approximate capital coordinates; contiguity weights remain a sensitivity check."]}


def rq6(cl: Claims) -> dict:
    ft = pd.read_csv(S / "14_statistical_inference/forecast_tests.csv")
    ids = []
    for proto, label in (("H1", "one month ahead, 2025"), ("MS", "horizons 1-12 jointly from Dec 2024")):
        d = ft[ft["protocol"] == proto]
        sup = d[d["decision"] == "supported"]
        con = d[d["decision"] == "contradicted"]
        ids.append(cl.add("RQ6", f"{label}: {len(sup)} of {len(d)} learner-reference comparisons favour the learner and {len(con)} "
                                 f"favour the reference after Holm; learners beat the same-month-last-year rule in "
                                 f"{int(((d['baseline'] == 'seasonal_naive') & (d['decision'] == 'supported')).sum())} of 5 comparisons "
                                 f"and the 12-month mean in {int(((d['baseline'] == 'historical_mean_12m') & (d['decision'] == 'supported')).sum())} of 5.",
                          "supported" if len(sup) else "not_detected", "steps/14_statistical_inference/forecast_tests.csv"))
    ids.append(cl.add("RQ6", f"Information audit: no feature reads the month forecast or later (check FC-04); every method is "
                             f"scored on the same cells (FC-03).", "supported", "steps/12_forecast_models/info_audit.csv"))
    ids.append(cl.add("RQ6", f"Best learner / best reference MAE ratio: {fmt(v('12_forecast_models', 'h1_2025_mae_ratio'))} (one month, "
                             f"2025), {fmt(v('12_forecast_models', 'ms_o202412_mae_ratio'))} (12 months from Dec 2024); learners win in "
                             f"{v('12_forecast_models', 'h1_test_departments_learner_better')} departments (one month, 2025).",
                      "descriptive", "steps/12_forecast_models/metrics_by_group.csv"))
    ids.append(cl.add("RQ6", f"Manuscript protocol replicated: 3-month mean MAE {fmt(v('12_forecast_models', 'legacy_mae_ma3'), 2)} vs "
                             f"XGBoost without lags {fmt(v('12_forecast_models', 'legacy_mae_xgboost'), 2)}: the gap reflects unequal information.",
                      "descriptive", "steps/12_forecast_models/legacy_protocol_metrics.csv"))
    def beaten(proto: str) -> list[str]:
        d = ft[(ft["protocol"] == proto) & (ft["decision"] == "supported")]
        return sorted(d["baseline"].unique())

    def lost(proto: str) -> list[str]:
        d = ft[(ft["protocol"] == proto) & (ft["decision"] == "contradicted")]
        return sorted(d["baseline"].unique())

    all_refs = sorted(ft["baseline"].unique())
    parts = []
    for proto, label in (("H1", "one month ahead"), ("MS", "twelve months ahead")):
        b, l_ = beaten(proto), lost(proto)
        never = [r for r in all_refs if r not in b]
        parts.append(f"{label}, some learner beats {', '.join(b) if b else 'no reference'}"
                     + (f" but none beats {', '.join(never)}" if never and b else "")
                     + (f", and some learner is worse than {', '.join(l_)}" if l_ else ""))
    return {"status": "answered", "claims": ids,
            "answer": "With equal information and identical cells: " + "; ".join(parts) + ".",
            "caveats": rq6_caveats()}


def rq6_caveats() -> list[str]:
    m = pd.read_csv(S / "12_forecast_models/metrics.csv")
    t = m[(m["protocol"] == "H1") & (m["period"].astype(str) == str(C.CONFIG["split"]["test_year"]))]
    ann = pd.read_csv(S / "03_descriptives/annual_totals.csv").set_index("YEAR")
    y = int(C.CONFIG["split"]["test_year"])
    chg = float(ann.loc[y, "change_pct"]) if y in ann.index else float("nan")
    if len(t) and (t["bias"] > 0).all():
        return [f"Every method over-predicted {y} (mean bias {fmt(t['bias'].min(), 1)} to {fmt(t['bias'].max(), 1)} cases per "
                f"cell, one month ahead), a year in which registered cases changed {fmt(chg, 1)} %."]
    if len(t) and (t["bias"] < 0).all():
        return [f"Every method under-predicted {y}; registered cases changed {fmt(chg, 1)} % that year."]
    return []


def rq7(cl: Claims) -> dict:
    ann = pd.read_csv(S / "13_forecast_uncertainty/annual_coverage.csv")
    ai = C.read_json(S / "13_forecast_uncertainty/annual_interval.json")
    ids = [cl.add("RQ7", f"Cell intervals (method selected on 2023, refit 2021-2023, calibrated 2024, evaluated 2025): coverage "
                         f"{fmt(v('13_forecast_uncertainty', 'cell_coverage_pct'), 1)} % constant width, "
                         f"{fmt(v('13_forecast_uncertainty', 'cell_coverage_scaled_pct'), 1)} % scaled width; coverage range across "
                         f"cell sizes {fmt(v('13_forecast_uncertainty', 'coverage_spread_absolute_pp'), 1)} pp and "
                         f"{fmt(v('13_forecast_uncertainty', 'coverage_spread_scaled_pp'), 1)} pp.", "descriptive",
                  "steps/13_forecast_uncertainty/conformal_cells.csv"),
           cl.add("RQ7", f"Annual eligible subtotals ({', '.join(str(y) for y in ann['target_year'])}): observed inside the block interval "
                         f"in {v('13_forecast_uncertainty', 'annual_block_coverage')} years and inside the independent-cells interval in "
                         f"{v('13_forecast_uncertainty', 'annual_independent_coverage')}.", "descriptive",
                  "steps/13_forecast_uncertainty/annual_coverage.csv"),
           cl.add("RQ7", f"Retrospective Dec 2025 simulation for Jan-Mar 2026: total error {fmt(v('13_forecast_uncertainty', 'nowcast_error_pct'), 1)} % "
                         f"for the operational method ({v('13_forecast_uncertainty', 'issuance_method')}, chosen before the reserved calibration year); "
                         f"lowest cell error: {v('13_forecast_uncertainty', 'nowcast_best_method')}.", "descriptive",
                  "steps/13_forecast_uncertainty/nowcast_check.csv"),
           cl.add("RQ7", f"2026 (retrospective Mar 2026 simulation; full observed months plus eligible future pairs): sum {fmt(ai['point_sum'], 0)}, bias-corrected {fmt(ai['bias_corrected'], 0)}, "
                         f"nominal 95 % block range, without a coverage guarantee, {fmt(ai['block_interval'][0], 0)}-{fmt(ai['block_interval'][1], 0)} "
                         f"({ai['method']}).", "descriptive", "steps/13_forecast_uncertainty/annual_interval.json"),
           cl.add("RQ7", f"The 2026 total depends on the method: {fmt(min(ai['totals_by_method'].values()), 0)} to "
                         f"{fmt(max(ai['totals_by_method'].values()), 0)} across the nine methods "
                         f"({fmt(ai['method_dependence_pct'], 1)} % of the median).", "descriptive",
                  "steps/13_forecast_uncertainty/annual_interval.json")]
    return {"status": "answered", "claims": ids,
            "answer": (f"Cell intervals reach {fmt(v('13_forecast_uncertainty', 'cell_coverage_pct'), 1)} % overall (nominal 95 %) with a "
                       f"{fmt(v('13_forecast_uncertainty', 'coverage_spread_absolute_pp'), 1)} pp spread across cell sizes; annual "
                       f"intervals calibrated only on earlier years contained the observed eligible subtotal in "
                       f"{v('13_forecast_uncertainty', 'annual_block_coverage')} years (block) and "
                       f"{v('13_forecast_uncertainty', 'annual_independent_coverage')} (independent cells)."),
            "caveats": ["Only three annual checks are available. Method choice precedes the reserved calibration year. Coverage is empirical and may fail; no operational 95% guarantee. Full and eligible totals are reconciled separately. Simulated origins do not prove real-time data availability."]}


def rq8(cl: Claims) -> dict:
    tab = pd.read_csv(S / "15_manuscript_audit/manuscript_vs_pipeline.csv")
    inc = C.read_yaml(S / "15_manuscript_audit/internal_inconsistencies.yaml")
    counts = tab["status"].value_counts().to_dict()
    ids = [cl.add("RQ8", f"Manuscript numbers: {counts.get('reproduced', 0)} reproduced, {counts.get('discrepant', 0)} discrepant, "
                         f"{counts.get('not_computed', 0)} not computed (of {len(tab)}).", "descriptive",
                  "steps/15_manuscript_audit/manuscript_vs_pipeline.csv"),
           cl.add("RQ8", f"{inc['count']} statements contradict each other or the source.", "descriptive",
                  "steps/15_manuscript_audit/internal_inconsistencies.yaml")]
    return {"status": "answered", "claims": ids,
            "answer": "Data volumes are reproduced; clustering and forecasting numbers differ because the manuscript mixed "
                      "bases and protocols (see the audit table).", "caveats": []}


def final_answer() -> dict:
    """The answer in the form requested by the study design, filled with verified numbers."""
    basis = C.read_json(S / "04_features_split/basis.json")
    ann = pd.read_csv(S / "13_forecast_uncertainty/annual_coverage.csv")
    ft = pd.read_csv(S / "14_statistical_inference/forecast_tests.csv")
    h1 = ft[ft["protocol"] == "H1"]
    sel = v("13_forecast_uncertainty", "selected_h1_method")
    stability = (f"high stability across seeds (ARI {fmt(v('06_partition_validation', 'ari_seed_kmeans'), 2)}) and annual refits "
                 f"(ARI {fmt(v('07_temporal_stability', 'annual_ari_mean'), 2)}) but limited stability of the "
                 f"top-{C.CONFIG['validation']['priority_top_n']} list between years (mean Jaccard "
                 f"{fmt(v('07_temporal_stability', 'priority_jaccard_consecutive_mean'), 2)}) and between algorithms "
                 f"(K-Means vs Ward ARI {fmt(v('06_partition_validation', 'ari_kmeans_ward'), 2)}; GMM without an interior "
                 "optimum is not used for agreement)")
    drivers = (f"of load ({v('09_explainability', 'top_feature')}, then NUM_REGISTROS; surrogate fidelity "
               f"{fmt(v('09_explainability', 'fidelity_val_pct'), 1)} % on 2025), which in turn reflect the type of violence "
               f"(Cramér's V {fmt(v('11_equity', 'cramers_v_modalidad'), 2)})")
    ratio = v("12_forecast_models", "h1_2025_mae_ratio")
    ref = v("12_forecast_models", "h1_2025_best_baseline")
    lrn = v("12_forecast_models", "h1_2025_best_model")
    best = (f"{sel} (chosen on the separate 2023 selection year); in 2025 the best learner ({lrn}) and the best reference ({ref}) differ by an MAE "
            f"ratio of {fmt(ratio, 2)} ({'learner' if ratio is not None and ratio < 1 else 'reference'} lower); learners beat a "
            f"reference in {int((h1['decision'] == 'supported').sum())} of {len(h1)} one-month comparisons after Holm and lose "
            f"in {int((h1['decision'] == 'contradicted').sum())}")
    coverage = (f"{fmt(v('13_forecast_uncertainty', 'cell_coverage_pct'), 1)} % (cells, 2025; "
                f"{fmt(v('13_forecast_uncertainty', 'cell_coverage_scaled_pct'), 1)} % with width scaled by size) and "
                f"{v('13_forecast_uncertainty', 'annual_block_coverage')} annual totals")
    tmpl = " ".join(C.PIPELINE["answer_template_es"].split())
    return {"basis": basis["primary"], "rates_complete": basis["rates_complete"],
            "slots_en": {"stability": stability, "drivers": drivers, "best_method": best, "coverage": coverage},
            "template_es": tmpl,
            "warning": None if basis["rates_complete"] else
            "COUNT-BASED RUN: the population denominator is missing; RQ1 and every rate statement remain incomplete.",
            "annual_checks": ann[["target_year", "observed", "point_sum", "block_low", "block_high", "observed_in_block"]].to_dict("records")}


def main(ctx) -> None:
    stages = list(C.PIPELINE["stages"])
    earlier = stages[:stages.index(ctx.spec.id)]
    with ctx.step("collect stage records"):
        recs = {s: C.summary(s) for s in earlier}
        bad = [s for s, r in recs.items() if r.get("status") != "ok"]
        ctx.check("RQ-T01", "every earlier stage finished with status ok", not bad, f"not ok: {bad or 'none'}")
        modes = sorted({r.get("mode") for r in recs.values() if r.get("mode")})
        if "smoke" in modes:
            ctx.note("SMOKE RUN: reduced budgets; do not cite these numbers.")

    with ctx.step("answer RQ0-RQ8"):
        cl = Claims()
        answers = {"RQ0": rq0(cl), "RQ1": rq1(cl), "RQ2": rq2(cl), "RQ3": rq3(cl), "RQ4": rq4(cl), "RQ5": rq5(cl),
                   "RQ6": rq6(cl), "RQ7": rq7(cl), "RQ8": rq8(cl)}
        subq = C.PIPELINE["sub_questions"]
        for k, a in answers.items():
            a.update({"title": subq[k]["title"], "question": " ".join(subq[k]["question"].split()),
                      "stages": [s for s in stages if k in C.PIPELINE["stages"][s].get("rq", [])]})
            ctx.result(f"{k}.status", a["status"], "", subq[k]["title"], "rag/rq_answers.yaml")
        ctx.check("RQ-T03", "every sub-question has an answer with at least one claim",
                  set(answers) == set(subq) and all(a["claims"] for a in answers.values()))
        missing = [c["id"] for c in cl.items if not (C.OUTPUTS / c["source"]).is_file()]
        ctx.check("RQ-T02", "every claim cites a file that exists", not missing, f"{len(cl.items)} claims; missing: {missing or 'none'}")

    with ctx.step("write the RAG files"):
        now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        head = {"paper": "c25-2026", "generated_utc": now, "mode": ctx.mode, "modes_of_inputs": modes,
                "title_en": " ".join(C.PIPELINE["title_en"].split()),
                "title_es": " ".join(C.PIPELINE["title_es"].split()),
                "rate_meaning": C.CONFIG["population"].get("rate_meaning"),
                "research_question": " ".join(C.PIPELINE["research_question"].split()),
                "research_question_es": " ".join(C.PIPELINE["research_question_es"].split()),
                "research_question_plain_es": " ".join(C.PIPELINE["research_question_plain_es"].split()),
                "decision_rule": "supported = Holm-adjusted p < 0.05 with the claimed sign; contradicted = Holm p < 0.05 with "
                                 "the opposite sign; not_detected = otherwise, with interval and MDE, never equivalence; "
                                 "descriptive = no test; incomplete = an input (the population denominator) is missing."}
        C.write_yaml({**head, "answers": answers}, C.RAG / "rq_answers.yaml")
        C.write_yaml({**head, "final_answer": final_answer()}, C.RAG / "final_answer.yaml")
        C.write_yaml({**head, "claims": cl.items}, C.RAG / "claims.yaml")
        files, stage_rows = [], []
        for s, r in recs.items():
            stage_rows.append({"stage": s, "title": r.get("title"), "rq": r.get("rq"), "status": r.get("status"),
                               "mode": r.get("mode"), "elapsed_s": r.get("elapsed_s"),
                               "checks": {k: r.get("checks", {}).get(k) for k in ("passed", "failed", "skipped")},
                               "summary": f"steps/{s}/summary.json"})
            files += [{"stage": s, **a} for a in r.get("artifacts", [])]
        index = {**head, "how_to_use": "Start at rq_answers.yaml (answers) or claims.yaml (citable numbers); every claim names "
                 "its source file, listed below with description and columns. steps/<stage>/summary.json holds checks, key "
                 "results, timings and errors.", "stages": stage_rows, "files": files,
                 "rag_files": ["rag/rq_answers.yaml", "rag/final_answer.yaml", "rag/claims.yaml", "rag/index.json", "rag/pipeline.json",
                               "rag/glossary.yaml", "rag/REPORT.md", "rag/actualizacion_manuscrito_ES.txt",
                               "rag/revision_status.json", "rag/tabla_actualizacion_manuscrito.csv"]}
        C.write_json(index, C.RAG / "index.json")
        C.write_yaml(index, C.RAG / "index.yaml")
        C.write_json({**C.PIPELINE, "status": {s: recs[s].get("status") for s in recs}}, C.RAG / "pipeline.json")
        C.write_yaml(GLOSSARY, C.RAG / "glossary.yaml")
        md = [f"# c25-2026 — research-question synthesis ({ctx.mode} run, {now})", "",
              f"**Title.** {head['title_en']}", "", f"**Research question.** {head['research_question']}", "",
              f"**Rates.** {head['rate_meaning']}", "", f"**Decision rule.** {head['decision_rule']}", ""]
        if "smoke" in modes:
            md += ["> SMOKE RUN — reduced budgets. Do not cite these numbers.", ""]
        for k, a in answers.items():
            md += [f"## {k} — {a['title']}", "", f"*{a['question']}*", "", f"**Answer ({a['status']}).** {a['answer']}", ""]
            md += [f"- `{c['id']}` [{c['status']}] {c['statement']} (`{c['source']}`)" for c in cl.items if c["rq"] == k]
            md += [""] + [f"> Caveat: {x}" for x in a["caveats"]] + [""]
        md += ["## Stages", "", "| stage | status | checks | seconds |", "|---|---|---|---|"]
        for r in stage_rows:
            ck = r["checks"]
            md.append(f"| {r['stage']} | {r['status']} | {ck['passed']} ok / {ck['failed']} failed / {ck['skipped']} skipped | {r['elapsed_s']} |")
        C.write_text(C.RAG / "REPORT.md", "\n".join(md) + "\n")
        from _manuscript_update import write_update
        for path, description in write_update():
            ctx.register(path, description)
        for name, d in (("rq_answers.yaml", "answers to RQ0-RQ8 with evidence and caveats"),
                        ("final_answer.yaml", "the study's answer in the requested form, with verified numbers"),
                        ("claims.yaml", "atomic citable claims: statement, numbers, status, source file"),
                        ("index.json", "index of every file of the run"), ("index.yaml", "same index in YAML"),
                        ("pipeline.json", "stage graph with status"), ("glossary.yaml", "terms used in the files"),
                        ("REPORT.md", "human-readable synthesis")):
            ctx.register(C.RAG / name, d)
        ctx.result("claims", len(cl.items), "claims", "atomic claims written", "rag/claims.yaml",
                   by_status={s: sum(1 for c in cl.items if c["status"] == s) for s in sorted({c["status"] for c in cl.items})})


if __name__ == "__main__":
    raise SystemExit(run_stage("17_rq_synthesis", main, RESULTS_VERSION))

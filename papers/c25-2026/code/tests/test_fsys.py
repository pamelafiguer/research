"""Unit tests of the forecasting-system core (_fsys.py)."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
import _fsys as F  # noqa: E402

GROUPS = {"A": ["T1"], "B": ["T2", "T3"]}


def toy_states(seed=0, months=36):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=months, freq="MS")
    rows = []
    for r in ("R1", "R2", "R3"):
        for t in ("T1", "T2", "T3"):
            for d in dates:
                rows.append({"REGION": r, "MODALIDAD": t, "DATE": d, "STATE": "observed",
                             "TOTAL_CASOS": float(rng.poisson(20))})
    rows.append({"REGION": "R1", "MODALIDAD": "T1", "DATE": dates[0], "STATE": "not_recorded", "TOTAL_CASOS": 999.0})
    return pd.DataFrame(rows), dates


class HierarchyTests(unittest.TestCase):
    def setUp(self):
        self.states, self.dates = toy_states()
        self.h = F.build_hierarchy(self.states, GROUPS, "2020-01", "2022-12")

    def test_shapes_and_coherence(self):
        h = self.h
        self.assertEqual(h.m, 6)                                    # 3 regions x 2 groups
        self.assertEqual(h.n, 1 + 2 + 3 + 6)
        C = h.counts
        self.assertTrue(np.allclose(C[:, 0], h.bottom.sum(axis=1)))
        dept = [i for i, lv in enumerate(h.level) if lv == "department"]
        self.assertTrue(np.allclose(C[:, dept].sum(axis=1), C[:, 0]))
        typ = [i for i, lv in enumerate(h.level) if lv == "type"]
        self.assertTrue(np.allclose(C[:, typ].sum(axis=1), C[:, 0]))

    def test_excluded_states_not_counted(self):
        ok = self.states[self.states.STATE == "observed"]
        self.assertEqual(self.h.counts[:, 0].sum(), ok.TOTAL_CASOS.sum())

    def test_unknown_type_rejected(self):
        bad = self.states.copy()
        bad.loc[0, "MODALIDAD"] = "T9"
        with self.assertRaises(ValueError):
            F.build_hierarchy(bad, GROUPS, "2020-01", "2022-12")


class ReconciliationTests(unittest.TestCase):
    def setUp(self):
        states, _ = toy_states(1)
        self.h = F.build_hierarchy(states, GROUPS, "2020-01", "2022-12")
        rng = np.random.default_rng(3)
        self.resid = rng.normal(size=(40, self.h.n)) * 3

    def test_projections_are_idempotent_and_coherent(self):
        S = self.h.S
        for meth in ("bottom_up", "ols", "wls_structural", "mint_shrink"):
            G, _ = F.reconciler(S, meth, self.resid)
            P = S @ G
            self.assertTrue(np.allclose(P @ P, P, atol=1e-8), meth)
            self.assertTrue(np.allclose(P @ S, S, atol=1e-8), meth)   # coherent forecasts are unchanged

    def test_mint_with_identity_covariance_equals_ols(self):
        S = self.h.S
        G_ols, _ = F.reconciler(S, "ols")
        StW = S.T
        G_id = np.linalg.solve(StW @ S, StW)
        self.assertTrue(np.allclose(G_ols, G_id))

    def test_reconciled_samples_coherent_and_non_negative(self):
        S = self.h.S
        G, _ = F.reconciler(S, "ols")
        rng = np.random.default_rng(0)
        x = rng.normal(5, 10, size=(200, 3, self.h.n))
        y, neg = F.reconcile_samples(x, S, G)
        self.assertGreaterEqual(y.min(), 0.0)
        bottom = y[..., -self.h.m:]
        self.assertTrue(np.allclose(y, bottom @ S.T))
        self.assertGreater(neg, 0.0)

    def test_shrinkage_in_unit_interval(self):
        _, lam = F.shrink_cov(self.resid)
        self.assertTrue(0.0 <= lam <= 1.0)


class ScoreTests(unittest.TestCase):
    def test_crps_matches_brute_force(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(60, 4))
        y = rng.normal(size=4)
        brute = np.abs(X - y).mean(axis=0) - 0.5 * np.abs(X[:, None, :] - X[None, :, :]).mean(axis=(0, 1))
        self.assertTrue(np.allclose(F.crps_samples(X, y), brute))

    def test_crps_point_mass_is_absolute_error(self):
        X = np.full((10, 2), 3.0)
        self.assertTrue(np.allclose(F.crps_samples(X, np.array([1.0, 5.0])), [2.0, 2.0]))

    def test_wis_of_point_mass_is_half_absolute_error_scaled(self):
        X = np.full((50, 1), 2.0)
        alphas = [0.2, 0.5]
        w = F.wis_samples(X, np.array([5.0]), alphas)
        expected = (0.5 * 3 + sum(a / 2 * (2 / a * 3) for a in alphas)) / (len(alphas) + 0.5)
        self.assertAlmostEqual(float(w[0]), expected)

    def test_wis_approximates_crps(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(4000, 1))
        alphas = np.linspace(0.02, 0.98, 49)
        w = F.wis_samples(X, np.array([0.3]), alphas)
        c = F.crps_samples(X, np.array([0.3]))
        self.assertAlmostEqual(float(w[0]), float(c[0]), delta=0.03)

    def test_coverage(self):
        X = np.arange(101, dtype=float)[:, None]
        self.assertTrue(F.coverage_samples(X, np.array([50.0]), 0.8)[0])
        self.assertFalse(F.coverage_samples(X, np.array([99.5]), 0.8)[0])


class PathTests(unittest.TestCase):
    def test_draw_paths_blocks_come_from_one_past_path(self):
        rng = np.random.default_rng(0)
        P, H, n = 5, 12, 3
        pool = np.stack([np.full((H, n), float(k)) for k in range(P)])
        out = F.draw_paths(np.zeros((H, n)), pool, 50, 3, rng)
        self.assertEqual(out.shape, (50, H, n))
        for b in range(0, H, 3):
            blk = out[:, b:b + 3, :]
            self.assertTrue(np.all(blk == blk[:, :1, :1]))           # constant within a block and across series

    def test_rule_forecasts(self):
        Y = np.arange(40, dtype=float)[:, None] * np.ones((1, 2))
        sn = F.rule_forecast(Y, 30, 12, "seasonal_naive")
        self.assertTrue(np.allclose(sn[:, 0], np.arange(19, 31)))
        self.assertTrue(np.allclose(F.rule_forecast(Y, 30, 2, "mean_3m")[:, 0], 29.0))
        self.assertTrue(np.allclose(F.rule_forecast(Y, 30, 2, "mean_12m")[:, 0], np.arange(19, 31).mean()))

    def test_count_glm_recovers_mean_and_dispersion(self):
        rng = np.random.default_rng(5)
        N = 4000
        X = rng.normal(size=(N, 2))
        expo = rng.uniform(5, 50, N)
        mu = expo * np.exp(0.3 * X[:, 0] - 0.2 * X[:, 1])
        alpha = 0.1
        y = rng.negative_binomial(1 / alpha, (1 / alpha) / (1 / alpha + mu))
        g = F.CountGLM(1e-6).fit(X, y.astype(float), expo)
        self.assertLess(np.abs(np.log(g.predict_mean(X, expo) / mu)).mean(), 0.05)
        self.assertAlmostEqual(g.alpha, alpha, delta=0.03)
        q = g.quantiles(np.array([10.0]), np.array([0.1, 0.5, 0.9]))
        self.assertTrue(q[0, 0] <= q[1, 0] <= q[2, 0])


class InferenceTests(unittest.TestCase):
    def test_dm_sign_and_symmetry(self):
        rng = np.random.default_rng(4)
        d = rng.normal(0.5, 1, 60)
        a, b = F.dm_test(d, 2), F.dm_test(-d, 2)
        self.assertAlmostEqual(a["stat"], -b["stat"])
        self.assertAlmostEqual(a["p"], b["p"])
        self.assertLess(a["p"], 0.05)

    def test_dm_degenerate(self):
        self.assertTrue(np.isnan(F.dm_test(np.zeros(10), 2)["p"]))

    def test_holm(self):
        p = np.array([0.01, 0.04, 0.03, np.nan])
        h = F.holm(p)
        self.assertTrue(np.allclose(h[:3], [0.03, 0.06, 0.06]))
        self.assertTrue(np.isnan(h[3]))


class ACITests(unittest.TestCase):
    def test_gamma_zero_is_split_conformal(self):
        rng = np.random.default_rng(0)
        s = np.abs(rng.normal(size=80))
        out = F.aci(s, 12, 0.9, 0.0)
        for t in (20, 50, 79):
            self.assertEqual(out["radius"][t], F.conformal_radius(s[t - 12:t], 0.1))

    def test_aci_recovers_coverage_after_shift(self):
        rng = np.random.default_rng(1)
        s = np.abs(np.concatenate([rng.normal(0, 1, 300), rng.normal(0, 3, 700)]))
        static = F.aci(s, 50, 0.9, 0.0)
        adapt = F.aci(s, 50, 0.9, 0.02)
        tail = slice(300, None)
        self.assertLess(abs(np.nanmean(adapt["covered"][tail]) - 0.9), 0.03)
        self.assertGreaterEqual(abs(np.nanmean(static["covered"][tail]) - 0.9) + 1e-9,
                                abs(np.nanmean(adapt["covered"][tail]) - 0.9) - 0.02)

    def test_radius_infinite_when_quantile_beyond_window(self):
        self.assertEqual(F.conformal_radius(np.arange(5.0), 0.05), float("inf"))


class V7Tests(unittest.TestCase):
    def test_quantile_tracking_bounded_and_calibrated(self):
        rng = np.random.default_rng(3)
        s = np.abs(np.concatenate([rng.normal(0, 1, 400), rng.normal(0, 3, 600)]))
        qt = F.quantile_tracking(s, 12, 0.9, 0.1)
        r = qt["radius"][12:]
        self.assertTrue(np.all(np.isfinite(r)) and np.all(r >= 0))
        self.assertLess(abs(np.nanmean(qt["covered"][500:]) - 0.9), 0.04)

    def test_quantile_tracking_starts_at_static_radius(self):
        s = np.arange(1.0, 30.0)
        qt = F.quantile_tracking(s, 12, 0.9, 0.1)
        self.assertEqual(qt["radius"][12], F.conformal_radius(s[:12], 0.1))

    def test_ensembles(self):
        rng = np.random.default_rng(0)
        T, H, n = 40, 3, 4
        Y = rng.normal(size=(T + H + 1, n))
        origins = list(range(5, T))
        truth = np.stack([np.stack([Y[s + h] for h in range(1, H + 1)]) for s in origins])
        good = truth + rng.normal(0, 0.01, truth.shape)
        bad = truth + 1.0
        levels = np.array(["a", "a", "b", "b"])
        eq, sel, ch = F.ensemble_paths({"good": good, "bad": bad}, origins, Y, levels, window=12, min_origins=6)
        self.assertTrue(np.allclose(eq, (good + bad) / 2))
        late = ch[(ch.n_past >= 6)]
        self.assertTrue((late.method == "good").all())
        k = len(origins) - 1
        self.assertTrue(np.allclose(sel[k], good[k]))
        early = ch[ch.n_past < 6]
        self.assertTrue((early.method == "equal weight").all())
        self.assertTrue(np.allclose(sel[0], eq[0]))

    def test_selection_uses_only_observed_targets(self):
        T, H, n = 30, 3, 2
        Y = np.zeros((T + H + 1, n))
        origins = list(range(3, T))
        a = np.zeros((len(origins), H, n))
        b = np.ones((len(origins), H, n))
        Y2 = Y.copy()
        Y2[25:] = 1.0                                   # changes only months after origin 20 + h
        lv = np.array(["x", "x"])
        _, _, c1 = F.ensemble_paths({"a": a, "b": b}, origins, Y, lv)
        _, _, c2 = F.ensemble_paths({"a": a, "b": b}, origins, Y2, lv)
        r1 = c1[c1.origin == 20].method.tolist()
        r2 = c2[c2.origin == 20].method.tolist()
        self.assertEqual(r1, r2)


class ProspectiveToolTests(unittest.TestCase):
    def test_crps_from_quantiles_matches_sample_crps(self):
        sys.path.insert(0, str(CODE / "tools"))
        import evaluate_prospective as EP
        rng = np.random.default_rng(1)
        X = rng.normal(10, 2, size=(20000, 3))
        y = np.array([9.0, 12.0, 16.0])
        lv = np.arange(1, 100) / 100
        Q = np.quantile(X, lv, axis=0).T
        approx = EP.crps_from_quantiles(Q, lv, y)
        exact = F.crps_samples(X, y)
        self.assertTrue(np.allclose(approx, exact, rtol=0.03, atol=0.02))


if __name__ == "__main__":
    unittest.main()

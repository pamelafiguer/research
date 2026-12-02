"""Regression tests for the A2 temporal design and independent exports."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
import _trajectory as T

def load_stage(name):
    spec = importlib.util.spec_from_file_location(name, CODE / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

F = load_stage('21_divergence_forecast')

class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.dates = pd.date_range('2018-01-01','2025-12-01',freq='MS')
        rng = np.random.default_rng(42)
        self.y = 4 + rng.normal(0,.2,(96,4))
        self.first, self.end = 23, 59

    def test_selection_and_fit_do_not_read_calibration_or_future(self):
        a = F.temporal_split(self.y,self.dates,self.first,self.end,12)
        altered = self.y.copy(); altered[self.end-11:] = 1e6
        b = F.temporal_split(altered,self.dates,self.first,self.end,12)
        for idx in [0,1,2]: pd.testing.assert_frame_equal(a[idx],b[idx])
        self.assertEqual(a[0].t.max(), self.end-12)
        self.assertEqual(a[1].t.max(), self.end-24)
        self.assertLess((a[2].s+a[2].h).max(),(a[3].s+a[3].h).min())

    def test_forecast_features_do_not_read_future(self):
        a=T.direct_rows(self.y,self.dates,np.array([self.end]),range(1,13),target=False)
        altered=self.y.copy();altered[self.end+1:]=1e9
        b=T.direct_rows(altered,self.dates,np.array([self.end]),range(1,13),target=False)
        pd.testing.assert_frame_equal(a,b)

    def test_selection_ignores_future_distance(self):
        y=pd.DataFrame(self.y,index=self.dates)
        a,_=T.origin_table(y,'2022-12');y.loc[y.index>'2022-12-01']*=10
        b,_=T.origin_table(y,'2022-12')
        np.testing.assert_array_equal(a.selected,b.selected)
        self.assertFalse(np.allclose(a.D_P,b.D_P))

    def test_distance_decomposition(self):
        d=T.pair_distances(self.y)
        np.testing.assert_allclose(d['D']**2,d['L']**2+d['S']**2,atol=1e-12)

    def test_interval_table_and_block_reproduction(self):
        tab,_=T.origin_table(pd.DataFrame(self.y,index=self.dates),'2022-12')
        rng=np.random.default_rng(7);draws=np.abs(rng.normal(.2,.1,(100,6)))
        out=F.interval_table(tab,draws,'2022-12','ridge','learner','ridge',.9,7,3,{'fit_end':'2021-12-01'})
        np.testing.assert_allclose(out.Dhat_P,draws.mean(axis=0))
        np.testing.assert_allclose(out.lower,np.quantile(draws,.05,axis=0))
        np.testing.assert_allclose(out.upper,np.quantile(draws,.95,axis=0))
        np.testing.assert_array_equal(out.covered,(tab.D_P>=out.lower)&(tab.D_P<=out.upper))
        np.testing.assert_array_equal(T._blocks(12,12,3,np.random.default_rng(7)),T._blocks(12,12,3,np.random.default_rng(7)))

    def test_independent_shap_expected_value_linear_and_tree(self):
        from sklearn.ensemble import RandomForestRegressor
        X=np.random.default_rng(9).normal(size=(60,len(T.FEATURES)));y=X[:,0]*2-X[:,1]
        models={'ridge':F.make('ridge',{'alpha':1}),
                'random_forest':RandomForestRegressor(n_estimators=12,max_depth=3,random_state=42,n_jobs=1)}
        for name,model in models.items():
            model.fit(X,y);phi,expected=F.attributions(model,name,X[:8])
            np.testing.assert_allclose(expected+phi.sum(axis=1),model.predict(X[:8]),atol=1e-7)
            # A wrong expected value must fail: it is not reconstructed from phi.
            self.assertGreater(np.max(np.abs(expected+1+phi.sum(axis=1)-model.predict(X[:8]))),.9)

    def test_short_history_rejected(self):
        with self.assertRaises(ValueError): F.temporal_split(self.y,self.dates,23,35,12)


@unittest.skipUnless(os.environ.get('C25_REVIEW_OUTPUTS'),'Set C25_REVIEW_OUTPUTS after a completed validation run')
class ArtifactTests(unittest.TestCase):
    def setUp(self): self.s=Path(os.environ['C25_REVIEW_OUTPUTS'])/'steps'

    def test_all_stages_complete(self):
        summaries=list(self.s.glob('*/summary.json'))
        sys.path.insert(0, str(CODE)); import _common as C
        self.assertEqual(len(summaries),len(C.PIPELINE['stages']))
        for f in summaries:
            d=json.loads(f.read_text(encoding='utf-8'))
            self.assertEqual(d['status'],'ok',f.parent.name)

    def test_interval_metrics_reconstruct_from_export(self):
        d=self.s/'21_divergence_forecast'
        p=pd.read_csv(d/'pair_predictive_intervals.csv');c=pd.read_csv(d/'interval_coverage.csv')
        m=pd.read_csv(d/'separation_metrics.csv')
        for r in c.itertuples():
            q=p[(p.origin==r.origin)&(p.method==r.method)&(p.role=='primary')]
            if r.pairs=='selected':q=q[q.selected]
            self.assertAlmostEqual(q.covered.mean(),r.coverage,places=12)
            self.assertAlmostEqual(q.width.mean(),r.mean_width,places=12)
            a=m[(m.origin==r.origin)&(m.protocol=='MS')&(m.method==r.method)&(m.pairs==r.pairs)&m.estimator.str.startswith('predictive_mean')]
            self.assertEqual(len(a),1)
            self.assertAlmostEqual((q.D_P-q.Dhat_P).abs().mean(),a.iloc[0].mae_DP,places=12)

    def test_chronology_and_shap_saved_rows(self):
        d=self.s/'21_divergence_forecast';a=pd.read_csv(d/'selection_audit.csv')
        self.assertTrue((a.selection_end<a.calibration_start).all())
        self.assertTrue((a.calibration_fit_end<a.calibration_start).all())
        self.assertTrue((a.final_fit_end<a.evaluation_start).all())
        self.assertTrue((a.calibration_end<a.evaluation_start).all())
        x=pd.read_parquet(d/'shap_values.parquet')
        self.assertTrue(x['h'].between(1,12).all())
        np.testing.assert_allclose(x[[f'shap_{f}' for f in T.FEATURES]].sum(axis=1)+x['base']+x.expected_value,x.prediction,atol=1e-5)

    def test_primary_intervals_reproduce_from_saved_residuals(self):
        d=self.s/'21_divergence_forecast';p=pd.read_csv(d/'pair_predictive_intervals.csv')
        q=p[(p.role=='primary')&(p.origin=='2022-12')&(p.method=='ridge')]
        fc=pd.read_parquet(d/'forecasts.parquet');r=pd.read_parquet(d/'calibration_residuals.parquet')
        path=fc[(fc.origin=='2022-12')&(fc.method=='ridge')&(fc.protocol=='MS')].pivot(index='h',columns='REGION',values='y_pred')
        e=r[(r.origin=='2022-12')&(r.method=='ridge')].pivot(index='h',columns='REGION',values='residual').reindex(columns=path.columns)
        rng=np.random.default_rng(int(q.seed.iloc[0]));B=int(q.draws.iloc[0]);block=int(q.block_months.iloc[0])
        draws=np.array([T.pair_rms(path.to_numpy()+e.to_numpy()[T._blocks(12,12,block,rng)]) for _ in range(B)])
        np.testing.assert_allclose(q.Dhat_P,draws.mean(axis=0),atol=1e-12)
        np.testing.assert_allclose(q.lower,np.quantile(draws,.05,axis=0),atol=1e-12)
        np.testing.assert_allclose(q.upper,np.quantile(draws,.95,axis=0),atol=1e-12)

if __name__=='__main__':unittest.main()

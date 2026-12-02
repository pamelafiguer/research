"""Regression tests for temporal leakage, own-model residuals and missingness.
Run: python -m unittest discover -s code/tests -v (from project root).
"""
import importlib.util
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd

CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))
import _common as C
import _forecast as F
import _uncertainty as U


def module(name):
    spec=importlib.util.spec_from_file_location('test_'+name,CODE/(name+'.py'))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


class RevisionTests(unittest.TestCase):
    def test_annual_selection_cannot_read_calibration_or_target(self):
        met=pd.DataFrame([{'protocol':'MS','period':f'origin {year-1}-12','method':m,'mae':v}
                          for year,a,b in [(2022,1,2),(2023,5,1),(2024,0,10),(2025,0,10)]
                          for m,v in [('ridge',a),('seasonal_naive',b)]])
        choice=U.select_annual_method(met,2025)
        self.assertEqual(choice['method'],'seasonal_naive')
        self.assertEqual(choice['selection_target_year'],2023)
        met.loc[met.period.isin(['origin 2023-12','origin 2024-12']),'mae']=-1e9
        self.assertEqual(U.select_annual_method(met,2025),choice)

    def test_no_selection_data_uses_declared_fallback(self):
        met=pd.DataFrame([{'protocol':'MS','period':'origin 2021-12','method':'ridge','mae':0}])
        c=U.select_annual_method(met,2023)
        self.assertEqual(c['method'],'seasonal_naive');self.assertIsNone(c['selection_target_year'])

    def test_h1_selection_ignores_calibration_winner(self):
        met=pd.DataFrame([{'protocol':'H1','period':y,'method':m,'mae':v}
                          for y,m,v in [('2023','ridge',1),('2023','xgboost',2),('2024','xgboost',0)]])
        self.assertEqual(U.select_h1_method(met,2023),'ridge')

    def test_ranges_use_own_model_errors(self):
        rows=[]
        for o in ['2021-12','2022-12']:
            for m,error in [('ridge',10),('xgboost',-50)]:
                rows.append({'protocol':'MS','origin':pd.Timestamp(o+'-01'),'method':m,
                             'DATE':pd.Timestamp(o+'-01')+pd.DateOffset(months=1),'y_true':100.,'y_pred':100.-error})
        p=pd.DataFrame(rows)
        self.assertEqual(U.same_horizon_ranges(p,'ridge',['2021-12','2022-12'],1),(10,10,2))
        self.assertEqual(U.same_horizon_ranges(p,'xgboost',['2021-12','2022-12'],1),(-50,-50,2))
        self.assertTrue(np.isnan(U.same_horizon_ranges(p,'ridge',['2021-12'],1)[0]))

    def test_state_classification_ignores_future_counts(self):
        stage=module('02_population_rates')
        months=pd.period_range('2018-01','2026-03',freq='M')
        rec=pd.DataFrame({'MODALIDAD':'A','YEAR':months.year,'MONTH':months.month,'CANTIDAD':100})
        rec.loc[(rec.YEAR==2019)&(rec.MONTH>=8),'CANTIDAD']=0
        rec.loc[rec.YEAR>=2020,'CANTIDAD']=0
        a=stage.modality_states(rec,months)
        rec.loc[rec.YEAR>=2021,'CANTIDAD']=1e9
        pd.testing.assert_frame_equal(a,stage.modality_states(rec,months))

    def test_population_duplicates_rejected(self):
        stage=module('02_population_rates')
        with TemporaryDirectory() as d:
            p=Path(d)/'pop.csv'
            pd.DataFrame({'DEPARTMENT':['LIMA','LIMA'],'YEAR':[2025,2025],'POPULATION':[100,100]}).to_csv(p,index=False)
            with self.assertRaises(ValueError):stage.read_population(p)

    def test_absence_policy_preserves_observed_zeros(self):
        states=pd.DataFrame({'REGION':['LIMA']*3,'MODALIDAD':['A']*3,
                             'DATE':pd.date_range('2020-01-01',periods=3,freq='MS'),
                             'STATE':['observed','zero','not_recorded'],'TOTAL_CASOS':[0,0,np.nan]})
        a,b=F.Grid(states),F.Grid(states,'unknown')
        self.assertEqual(b.Y[0,0],0);self.assertTrue(np.isnan(b.Y[0,1]))
        self.assertEqual(a.Y[0,1],0);self.assertTrue(np.isnan(a.Y[0,2]))

    def test_h1_origin_is_month_before_target(self):
        stage=module('12_forecast_models')
        dates=pd.date_range('2018-01-01','2025-12-01',freq='MS')
        g=F.Grid(pd.DataFrame({'REGION':'LIMA','MODALIDAD':'A','DATE':dates,'STATE':'observed','TOTAL_CASOS':np.arange(len(dates))+1.}))
        tr=g.t('2023-12-01');targets=[g.t('2025-01-01'),g.t('2025-02-01')]
        p=stage.run_h1(g,g.t('2021-01-01'),tr,targets,['moving_average_3'])
        self.assertEqual(list(p.origin),[pd.Timestamp('2024-12-01'),pd.Timestamp('2025-01-01')])
        self.assertTrue((p.training_end==pd.Timestamp('2023-12-01')).all())

    def test_forecast_features_do_not_read_future(self):
        dates=pd.date_range('2018-01-01','2025-12-01',freq='MS')
        g=F.Grid(pd.DataFrame({'REGION':'LIMA','MODALIDAD':'A','DATE':dates,'STATE':'observed','TOTAL_CASOS':np.arange(len(dates))+1.}))
        t=g.t('2025-01-01');base=g.features(g.Y,t);altered=g.Y.copy();altered[:,t:]=1e9
        np.testing.assert_equal(base,g.features(altered,t))

    def test_invalid_absence_policy_rejected(self):
        with self.assertRaises(ValueError):F.Grid(pd.DataFrame(),'guess')


if __name__=='__main__':unittest.main()

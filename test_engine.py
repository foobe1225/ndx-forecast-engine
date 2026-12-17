import unittest
import numpy as np
import pandas as pd
from engine import clean,sample,aggregate,features,patterns,analogs,manual_path,forecast_ma,summary,replay,hypothesis

class EngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.d=sample()
    def test_clean(self):
        z=self.d.iloc[:5].reset_index()
        z.loc[0,'Date']=pd.NaT
        with self.assertRaises(ValueError): clean(z)
    def test_aggregate(self):
        for tf in ('W','M'):
            z=aggregate(self.d,tf)
            self.assertTrue(z.index.is_monotonic_increasing)
            self.assertTrue((z.high>=z[['open','close']].max(axis=1)).all())
            self.assertTrue((z.low<=z[['open','close']].min(axis=1)).all())
    def test_features_no_future_leak(self):
        d=self.d; ctx={'VXN':pd.Series(np.linspace(20,40,len(d)),index=d.index)}
        a=features(d,ctx)
        for end in (1000,2000,3500):
            b=features(d.iloc[:end],ctx)
            pd.testing.assert_frame_equal(a.iloc[:end],b,check_exact=False,rtol=1e-10,atol=1e-12)
    def test_analogs(self):
        d=self.d; f=features(d)
        for h in (5,10,20,40,60,120):
            for w in (10,20,40,60):
                p,meta=analogs(d,h,10,w,f=f)
                self.assertEqual(p.shape[1:],(h,4))
                self.assertTrue((p[:,:,1]>=np.max(p[:,:,[0,2,3]],axis=2)).all())
                self.assertTrue((p[:,:,2]<=np.min(p[:,:,[0,1,3]],axis=2)).all())
                _,_,pr=summary(p,d.close.iloc[-1]); self.assertAlmostEqual(pr.sum(),1.)
                dates=pd.to_datetime(meta['기준일']); ids=d.index.get_indexer(dates)
                self.assertTrue((ids+h+w<len(d)).all())
                self.assertTrue((np.diff(np.sort(ids))>=h+w).all())
    def test_future_ma(self):
        z=manual_path(self.d,20,.4)
        for n in (5,10,20,50,60,100,120,150,200):
            v=forecast_ma(self.d,z[:,3],n); a=np.r_[self.d.close.to_numpy(),z[:,3]]
            np.testing.assert_allclose(v,[np.mean(a[i-n+1:i+1]) for i in range(len(a)-20,len(a))])
    def test_patterns(self):
        p=patterns(self.d); self.assertEqual(len(p.columns),14)
        self.assertFalse(p.isna().any().any())
        pd.testing.assert_frame_equal(p.iloc[:1500],patterns(self.d.iloc[:1500]))
    def test_hypotheses(self):
        for n in ['월봉 20개월선 하향 이탈','200일선 하향 이탈','200일선 상향 돌파',*patterns(self.d).columns]:
            out=hypothesis(self.d,n,20)
            if not out.empty: self.assertTrue(np.isfinite(out['이후 수익률 %']).all())
    def test_replay(self):
        z=replay(self.d,20,10,max_tests=5)
        self.assertGreater(len(z),0); self.assertTrue(z.Brier.between(0,2).all())

if __name__=='__main__': unittest.main()

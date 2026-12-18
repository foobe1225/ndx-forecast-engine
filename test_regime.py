import unittest
import numpy as np
import pandas as pd
from engine import sample
from regime import completed_weeks,weekly_state,support_signals,event_study,event_stats,wilson,support_snapshot

class RegimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.d=sample(); cls.w=completed_weeks(cls.d)
    def test_week_completion(self):
        short=self.d.iloc[:1002]
        self.assertNotEqual(short.index[-1].weekday(),4)
        self.assertLess(completed_weeks(short).index[-1],short.index[-1])
        full=completed_weeks(self.d); self.assertTrue(full.index.is_monotonic_increasing)
        self.assertEqual(full.index[-1].weekday(),4)
    def test_no_future_leak(self):
        w=self.w
        for cut in (250,400,600):
            pd.testing.assert_frame_equal(weekly_state(w).iloc[:cut],weekly_state(w.iloc[:cut]))
            pd.testing.assert_frame_equal(support_signals(w,100).iloc[:cut],support_signals(w.iloc[:cut],100))
    def test_event_definition_and_outcome(self):
        w=self.w
        for n in (20,50,100,200):
            for h in (4,12,26,52):
                events,base,signals=event_study(w,n,h)
                self.assertGreater(len(base),0)
                if not events.empty:
                    ix=w.index.get_indexer(pd.to_datetime(events['기준일']))
                    self.assertTrue((np.diff(ix)>=h).all())
                    self.assertTrue((ix+h<len(w)).all())
                    self.assertTrue(signals.iloc[ix]['새 접촉'].all())
                    np.testing.assert_allclose(events['기준선'],w.close.rolling(n).mean().shift(1).iloc[ix])
                    np.testing.assert_allclose(events['이후 수익률 %'],(w.close.iloc[ix+h].to_numpy()/w.close.iloc[ix].to_numpy()-1)*100)
                    self.assertTrue((events['최대 불리 변동 %']<=0).all())
                    self.assertTrue((events['최대 유리 변동 %']>=0).all())
                    stat=event_stats(events)
                    self.assertLessEqual(stat['lo'],stat['win'])
                    self.assertGreaterEqual(stat['hi'],stat['win'])
    def test_wilson(self):
        for a in (0,1,10):
            lo,hi=wilson(a,10)
            self.assertTrue(0<=lo<=a/10<=hi<=1)
    def test_snapshot(self):
        self.assertEqual(len(support_snapshot(self.d,self.w)),4)
    def test_conditional_filters(self):
        w=self.w
        for kind in ('종가 지지','종가 이탈'):
            events,_,_=event_study(w,50,4,regime_filter='상승 추세 내 조정',kind=kind)
            if not events.empty:
                self.assertTrue((events['직전 시장 국면']=='상승 추세 내 조정').all())
                self.assertTrue((events['종가 지지']==(kind=='종가 지지')).all())
if __name__=='__main__': unittest.main()

"""Causal weekly market regime and moving-average event research.

The MA used for an intraweek test is the previous completed week's SMA.
Returns start at the signal week's closing price, not the intrabar line.
"""
import math
import numpy as np
import pandas as pd

PERIODS=(20,50,100,200)
REGIMES=('상승 추세','상승 추세 내 조정','하락 추세','장기 약세','전환·혼조')

def completed_weeks(d):
    """Conservatively exclude a trailing partial calendar week (incl. holiday Thu)."""
    g=d.resample('W-FRI')
    w=g.agg({'open':'first','high':'max','low':'min','close':'last','volume':lambda x:x.sum(min_count=1)}).dropna(subset=['close'])
    last=g.close.apply(lambda x:x.index[-1] if len(x) else pd.NaT).reindex(w.index)
    w.index=pd.DatetimeIndex(last)
    if len(w) and w.index[-1].weekday()!=4:
        w=w.iloc[:-1]
    return w

def weekly_state(w):
    c=w.close
    out=pd.DataFrame(index=w.index)
    for n in PERIODS:
        m=c.rolling(n,min_periods=n).mean()
        out[f'MA{n}']=m
        out[f'Slope{n}']=(m/m.shift(4)-1)*100
    out['Drawdown']=(c/c.rolling(52,min_periods=52).max()-1)*100
    out['Regime']='이력 부족'
    ready=out[['MA20','MA50','MA100','Slope50','Drawdown']].notna().all(axis=1)
    for i in np.flatnonzero(ready):
        r=out.iloc[i]; p=c.iloc[i]
        if p<r.MA100 and r.Slope50<0:
            state='장기 약세'
        elif p<r.MA50 and r.Slope50<0:
            state='하락 추세'
        elif p>=r.MA20 and p>=r.MA50 and r.Slope50>0:
            state='상승 추세'
        elif p>=r.MA100 and r.Slope50>0 and (p<r.MA20 or p<r.MA50):
            state='상승 추세 내 조정'
        else:
            state='전환·혼조'
        out.loc[out.index[i],'Regime']=state
    return out

def support_signals(w,n=100,tolerance=.5):
    if n not in PERIODS or not 0<=tolerance<=5: raise ValueError('지원 이평선 또는 오차 범위가 아닙니다.')
    s=weekly_state(w); line=s[f'MA{n}'].shift(1)
    # Tests from above against the level known before the signal week.
    overlap=(w.low<=line*(1+tolerance/100))&(w.high>=line*(1-tolerance/100))
    from_above=w.close.shift(1)>=line
    touch=(overlap&from_above&line.notna()).fillna(False)
    # Each consecutive contact is an episode, not independent observations.
    first=touch&~touch.shift(1,fill_value=False)
    gap=(w.high<line*(1-tolerance/100))&from_above&line.notna()
    return pd.DataFrame({'기준선':line,'접촉':touch,'새 접촉':first,'종가 유지':touch&(w.close>=line),'완전 하방 갭':gap,
                         '직전 시장 국면':s.Regime.shift(1).fillna('이력 부족'),'직전 SMA 4주 변화 %':s[f'Slope{n}'].shift(1)},index=w.index)

def event_study(w,n=100,horizon=12,tolerance=.5,regime_filter='전체',kind='모든 접촉'):
    if horizon not in (4,12,26,52): raise ValueError('4/12/26/52주를 선택하세요.')
    signals=support_signals(w,n,tolerance)
    match=signals['새 접촉'].copy()
    if kind=='종가 지지': match &= signals['종가 유지']
    elif kind=='종가 이탈': match &= ~signals['종가 유지']
    elif kind!='모든 접촉': raise ValueError('지원하지 않는 사건')
    if regime_filter!='전체':
        match &= signals['직전 시장 국면'].eq(regime_filter)
    cols=['기준일','기준선','신호 종가','종가 지지','직전 시장 국면','직전 SMA 4주 변화 %','이후 수익률 %','최대 불리 변동 %','최대 유리 변동 %']
    def rows_for(mask):
        out=[]; previous=-horizon-1
        for i in np.flatnonzero(mask.to_numpy()):
            if i+horizon>=len(w) or i-previous<horizon: continue
            r=w.iloc[i]; q=w.iloc[i+1:i+horizon+1]; sig=signals.iloc[i]
            out.append([w.index[i].date().isoformat(),sig['기준선'],r.close,bool(sig['종가 유지']),sig['직전 시장 국면'],sig['직전 SMA 4주 변화 %'],
                        (q.close.iloc[-1]/r.close-1)*100,min(0.,(q.low.min()/r.close-1)*100),max(0.,(q.high.max()/r.close-1)*100)])
            previous=i
        return pd.DataFrame(out,columns=cols)
    eligible=signals['기준선'].notna()
    if regime_filter!='전체': eligible &= signals['직전 시장 국면'].eq(regime_filter)
    return rows_for(match),rows_for(eligible),signals

def wilson(success,n,z=1.95996398454):
    if n<=0: return (np.nan,np.nan)
    p=success/n; den=1+z*z/n; ctr=(p+z*z/(2*n))/den
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0.,min(p,ctr-half)),min(1.,max(p,ctr+half))

def event_stats(events):
    n=len(events)
    if not n: return None
    returns=events['이후 수익률 %']; adverse=events['최대 불리 변동 %']
    wins=int((returns>0).sum()); lo,hi=wilson(wins,n)
    return dict(n=n,win=wins/n,lo=lo,hi=hi,median=float(returns.median()),mean=float(returns.mean()),
                adverse=float(adverse.median()),worst=float(adverse.min()),
                support=float(events['종가 지지'].mean()),p10=float(returns.quantile(.1)),p90=float(returns.quantile(.9)))

def support_snapshot(d,w):
    if w.empty: return pd.DataFrame()
    state=weekly_state(w); rows=[]; latest=d.close.iloc[-1]
    for n in PERIODS:
        level=state[f'MA{n}'].iloc[-1]
        sig=support_signals(w,n)
        recent=sig[sig['새 접촉']].tail(1)
        if recent.empty: last='—'; holding='관측 없음'
        else:
            last=recent.index[-1].date().isoformat()
            i=w.index.get_loc(recent.index[-1])
            holding='접촉 이후 종가 유지' if bool(recent['종가 유지'].iloc[-1]) and (w.close.iloc[i:]>=state[f'MA{n}'].shift(1).iloc[i:]).all() else '접촉 후 이탈 또는 미회복'
        rows.append({'주봉 SMA':f'{n}주','최근 완결선':level,'현재 괴리 %':(latest/level-1)*100 if pd.notna(level) else np.nan,
                     '4주 기울기 %':state[f'Slope{n}'].iloc[-1],'최근 접촉':last,'접촉 상태':holding})
    return pd.DataFrame(rows)

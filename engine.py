"""Historical conditional scenario research; no network dependencies."""
import numpy as np
import pandas as pd

MA = [5,10,20,50,60,100,120,150,200]

def clean(frame):
    d=frame.copy()
    if isinstance(d.columns,pd.MultiIndex): d.columns=d.columns.get_level_values(0)
    d.columns=[str(c).strip().lower() for c in d.columns]
    if 'date' in d: d=d.set_index('date')
    elif 'datetime' in d: d=d.set_index('datetime')
    if isinstance(d.index,pd.RangeIndex): raise ValueError('Date 열이 필요합니다.')
    d.index=pd.to_datetime(d.index,errors='raise')
    if d.index.tz is not None: d.index=d.index.tz_localize(None)
    if d.index.hasnans: raise ValueError('날짜가 비어 있습니다.')
    d.index=d.index.normalize(); d=d.sort_index()
    if d.index.has_duplicates: raise ValueError('중복 날짜가 있습니다.')
    cols=['open','high','low','close']
    if not set(cols)<=set(d): raise ValueError('Date, Open, High, Low, Close 열이 필요합니다.')
    for c in cols: d[c]=pd.to_numeric(d[c],errors='coerce')
    if 'volume' not in d: d['volume']=np.nan
    d['volume']=pd.to_numeric(d.volume,errors='coerce')
    if d[cols].isna().any().any() or not np.isfinite(d[cols]).all().all() or (d[cols]<=0).any().any(): raise ValueError('OHLC 결측 또는 비정상 가격')
    if ((d.high<d[['open','close','low']].max(axis=1)) | (d.low>d[['open','close','high']].min(axis=1))).any(): raise ValueError('OHLC 고가/저가 관계 오류')
    d.index.name='Date'
    return d[cols+['volume']]

def sample():
    rng=np.random.default_rng(42); idx=pd.bdate_range('2010-01-04',periods=4000)
    t=np.arange(len(idx)); r=.0005+.0015*np.sin(t/110)+rng.normal(0,.009+.008*(np.sin(t/80)**8),len(t))
    c=2200*np.exp(np.cumsum(r)); p=np.r_[c[0],c[:-1]]; o=p*np.exp(rng.normal(0,.003,len(t))); h=np.maximum(o,c)*(1+rng.uniform(.001,.012,len(t))); l=np.minimum(o,c)*(1-rng.uniform(.001,.012,len(t)))
    return clean(pd.DataFrame(dict(open=o,high=h,low=l,close=c,volume=np.nan),index=idx))

def aggregate(d,tf):
    if tf=='D': return d.copy()
    g=d.resample('W-FRI' if tf=='W' else 'ME')
    z=g.agg({'open':'first','high':'max','low':'min','close':'last','volume':lambda x:x.sum(min_count=1)}).dropna(subset=['close'])
    z.index=g['close'].apply(lambda x:x.index[-1] if len(x) else pd.NaT).dropna().values
    return z

def features(d,context=None):
    c=d.close; r=np.log(c).diff(); p=c.shift(); atr=pd.concat([d.high-d.low,(d.high-p).abs(),(d.low-p).abs()],axis=1).max(axis=1).rolling(14).mean()
    f=pd.DataFrame(index=d.index)
    for n in [5,20,60,120,200]:
        m=c.rolling(n).mean(); f[f'dist{n}']=c/m-1; f[f'slope{n}']=m/m.shift(5)-1
    for n in [5,20,60]: f[f'ret{n}']=c/c.shift(n)-1
    f['dd']=c/c.rolling(252).max()-1; f['vol']=r.rolling(20).std(); f['atr']=atr/c
    span=(d.high-d.low).replace(0,np.nan)
    f['body']=((c-d.open)/span).fillna(0).rolling(5).mean(); f['upper']=((d.high-d[['open','close']].max(axis=1))/span).fillna(0).rolling(5).mean(); f['lower']=((d[['open','close']].min(axis=1)-d.low)/span).fillna(0).rolling(5).mean()
    f['gap']=(d.open/p-1).rolling(5).mean(); f['ribbon']=pd.concat([c.rolling(n).mean() for n in [5,20,60,120,200]],axis=1).std(axis=1)/c
    # Only previous completed calendar period is visible on each daily row.
    for freq,names in [('W-FRI',[5,10,20,40]),('M',[3,5,10,20])]:
        p=d.index.to_period(freq); closes=c.groupby(p).last()
        for n in names:
            m=closes.rolling(n).mean()
            f[f'{freq}_dist{n}']=c.to_numpy()/m.shift(1).reindex(p).to_numpy()-1
            f[f'{freq}_slope{n}']=(m/m.shift(2)-1).shift(1).reindex(p).to_numpy()
        f[f'{freq}_return']=closes.pct_change().shift(1).reindex(p).to_numpy()
    if context is not None:
        for name,series in context.items():
            # One trading-day lag, no backward fill; limit carried data to 7 days.
            x=series.sort_index().reindex(d.index,method='ffill',tolerance=pd.Timedelta(days=7)).shift(1)
            f[f'ctx_{name}_r20']=x/x.shift(20)-1
            f[f'ctx_{name}_dist']=x/x.rolling(60).mean()-1
            if name in ['VXN','VIX','TNX']: f[f'ctx_{name}_level']=x
            if name=='VXN':
                f['ctx_VXN_peak']=x/x.rolling(20).max()-1
    return f.replace([np.inf,-np.inf],np.nan)

def patterns(d):
    b=(d.close-d.open).abs(); span=d.high-d.low; lower=d[['open','close']].min(axis=1)-d.low; upper=d.high-d[['open','close']].max(axis=1); trend=d.close.shift(1)/d.close.shift(6)-1
    small=(b<=span*.35)&(b>0)&(span>0)
    hammer=small&(lower>=2*b)&(upper<=b*.5); inv=small&(upper>=2*b)&(lower<=b*.5)
    bull=d.close>d.open; bear=d.close<d.open
    out=pd.DataFrame({'망치형':hammer&(trend<0),'교수형':hammer&(trend>0),'역망치형':inv&(trend<0),'유성형':inv&(trend>0),'상승 장악형':bull&bear.shift(1,fill_value=False)&(d.open<=d.close.shift())&(d.close>=d.open.shift())&(trend<0),'하락 장악형':bear&bull.shift(1,fill_value=False)&(d.open>=d.close.shift())&(d.close<=d.open.shift())&(trend>0)},index=d.index)
    avg=b.rolling(20,min_periods=10).median().shift(1)
    long=b>=1.5*avg; mid=(d.open+d.close)/2
    out['장대양봉']=bull&long&(b>=span*.65); out['장대음봉']=bear&long&(b>=span*.65)
    out['상승갭']=d.low>d.high.shift(); out['하락갭']=d.high<d.low.shift()
    out['샛별형 후보']=bear.shift(2,fill_value=False)&long.shift(2,fill_value=False)&(b.shift(1)<=b.shift(2)*.35)&bull&long&(d.close>=mid.shift(2))&(trend.shift(2)<0)
    out['석별형 후보']=bull.shift(2,fill_value=False)&long.shift(2,fill_value=False)&(b.shift(1)<=b.shift(2)*.35)&bear&long&(d.close<=mid.shift(2))&(trend.shift(2)>0)
    out['적삼병 후보']=bull&bull.shift(1,fill_value=False)&bull.shift(2,fill_value=False)&(d.close>d.close.shift())&(d.close.shift()>d.close.shift(2))&(b>=span*.5)&(b.shift(1)>=span.shift(1)*.5)&(b.shift(2)>=span.shift(2)*.5)&(d.open>=d.open.shift())&(d.open<=d.close.shift())&(d.open.shift()>=d.open.shift(2))&(d.open.shift()<=d.close.shift(2))
    out['흑삼병 후보']=bear&bear.shift(1,fill_value=False)&bear.shift(2,fill_value=False)&(d.close<d.close.shift())&(d.close.shift()<d.close.shift(2))&(b>=span*.5)&(b.shift(1)>=span.shift(1)*.5)&(b.shift(2)>=span.shift(2)*.5)&(d.open<=d.open.shift())&(d.open>=d.close.shift())&(d.open.shift()<=d.open.shift(2))&(d.open.shift()>=d.close.shift(2))
    return out.fillna(False)

def analogs(d,horizon=20,k=30,window=20,f=None):
    f=features(d) if f is None else f.loc[d.index]; n=len(d); last=n-1; c=d.close.to_numpy(); rr=np.diff(np.log(c),prepend=np.nan)
    if last<500 or f.iloc[-1].isna().any(): raise ValueError('멀티 타임프레임 또는 시장 변수의 유효 이력이 부족합니다 (최소 약 2년 일봉, 월봉 22개월 이상).')
    end=last-window-horizon
    valid=f.iloc[:end+1].dropna() if end>=0 else f.iloc[:0]; ids=d.index.get_indexer(valid.index); ids=ids[ids>=window]
    if len(ids)<5: raise ValueError('유사 구간을 검색할 데이터가 부족합니다.')
    a=f.iloc[ids].to_numpy(); q=f.iloc[-1].to_numpy(); med=np.median(a,axis=0); scale=np.median(np.abs(a-med),axis=0)*1.4826; scale=np.where(scale>1e-10,scale,1.)
    dist=np.mean(np.minimum(np.abs((a-q)/scale),10)**2,axis=1)
    qpath=np.cumsum(rr[last-window+1:last+1]); qpath=qpath-qpath[0]
    paths=np.array([np.cumsum(rr[i-window+1:i+1]) for i in ids]); paths-=paths[:,[0]]
    dist=.75*dist+.25*np.mean(((paths-qpath)/max(np.std(paths),.005))**2,axis=1)
    selected=[]
    for j in np.argsort(dist):
        i=int(ids[j])
        if all(abs(i-z[0])>=window+horizon for z in selected): selected.append((i,float(dist[j])))
        if len(selected)>=k: break
    if len(selected)<3: raise ValueError('독립 유사 구간이 3개 미만입니다.')
    candles=[]; meta=[]
    for i,score in selected:
        z=d.iloc[i+1:i+1+horizon][['open','high','low','close']].to_numpy()/c[i]*c[-1]; candles.append(z); meta.append({'기준일':d.index[i].date().isoformat(),'거리 (작을수록 유사)':score,'이후 수익률 (%)':(z[-1,3]/c[-1]-1)*100})
    return np.stack(candles),pd.DataFrame(meta)

def manual_path(d,horizon,daily_pct):
    c=d.close.iloc[-1]; z=c*(1+daily_pct/100)**np.arange(1,horizon+1); o=np.r_[c,z[:-1]]; return np.column_stack([o,np.maximum(o,z),np.minimum(o,z),z])

def forecast_ma(d,closes,n):
    a=np.concatenate([d.close.to_numpy(),np.asarray(closes)]); return pd.Series(a).rolling(n).mean().to_numpy()[-len(closes):]

def summary(paths,base,threshold=2):
    r=(paths[:,-1,3]/base-1)*100; q=np.quantile(paths[:,:,3],[.1,.5,.9],axis=0); return r,q, np.array([(r>threshold).mean(),(np.abs(r)<=threshold).mean(),(r<-threshold).mean()])

def replay(d,h=20,k=20,threshold=2,max_tests=30,window=20,context=None):
    f=features(d,context); rows=[]; c=d.close.to_numpy(); start=max(400,len(d)-h*(max_tests+1))
    for i in range(start,len(d)-h,h):
        try: p,_=analogs(d.iloc[:i+1],h,k,window,f=f); r,q,probs=summary(p,c[i],threshold)
        except ValueError: continue
        actual=(c[i+h]/c[i]-1)*100; actual_cls=0 if actual>threshold else 2 if actual<-threshold else 1; ref=(c[h:i+1]/c[:i+1-h]-1)*100; base_probs=np.array([(ref>threshold).mean(),(np.abs(ref)<=threshold).mean(),(ref<-threshold).mean()]); one=np.eye(3)[actual_cls]
        rows.append({'기준일':d.index[i].date().isoformat(),'실제 수익률 %':actual,'예측 중앙값 %':float(np.median(r)),'방향 적중':int(np.argmax(probs)==actual_cls),'기준모델 적중':int(np.argmax(base_probs)==actual_cls),'80% 구간 포함':int(q[0,-1]<=c[i+h]<=q[2,-1]),'Brier':float(np.sum((probs-one)**2)),'기준 Brier':float(np.sum((base_probs-one)**2)),'표본':len(p)})
    return pd.DataFrame(rows)

def hypothesis(d,which,h=60):
    c=d.close
    if which=='월봉 20개월선 하향 이탈':
        p=d.index.to_period('M'); last=c.groupby(p).last(); m=last.rolling(20).mean()
        event=(last<m)&(last.shift()>=m.shift())
        # Last available month's completion is unknown; exclude it.
        periods=event.index[event & (event.index<event.index[-1])]
        ids=[np.flatnonzero(p==q)[-1] for q in periods]
        # Signal becomes knowable on next observed session; measure from that close.
        ids=[i+1 for i in ids if i+1<len(d)]
    elif which=='200일선 하향 이탈':
        m=c.rolling(200).mean(); ids=np.flatnonzero((c<m)&(c.shift()>=m.shift()))
    elif which=='200일선 상향 돌파':
        m=c.rolling(200).mean(); ids=np.flatnonzero((c>m)&(c.shift()<=m.shift()))
    else:
        p=patterns(d); ids=np.flatnonzero(p[which])
    out=[]; previous=-h
    for i in ids:
        if i+h>=len(d) or i-previous<h: continue
        z=c.iloc[i:i+h+1]; out.append({'기준일':str(d.index[i].date()),'이후 수익률 %':(z.iloc[-1]/z.iloc[0]-1)*100,'구간 최저 수익률 %':(z.min()/z.iloc[0]-1)*100}); previous=i
    return pd.DataFrame(out)

def ml_research(d,h=20,threshold=2,context=None):
    """Holdout classifier: time-ordered, purged outcomes, separate from analog paths."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    f=features(d,context); c=d.close
    ret=(c.shift(-h)/c-1)*100
    labels=np.select([ret>threshold,ret<-threshold],[0,2],default=1)
    valid=f.notna().all(axis=1).to_numpy() & ret.notna().to_numpy()
    idx=np.flatnonzero(valid)
    if len(idx)<500 or f.iloc[-1].isna().any(): raise ValueError('ML 학습용 이력이 부족합니다.')
    cut=idx[int(len(idx)*.8)]; train=idx[idx+h<cut]; test=idx[idx>=cut][::h]
    if len(test)<5 or len(np.unique(labels[train]))<2: raise ValueError('검증 표본 또는 클래스 부족')
    def fit(ids):
        model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,C=.1))
        model.fit(f.iloc[ids],labels[ids]); return model
    def probs(model,x):
        p=np.zeros((len(x),3)); p[:,model.classes_.astype(int)]=model.predict_proba(x); return p
    model=fit(train); p=probs(model,f.iloc[test]); one=np.eye(3)[labels[test]]
    ref=np.bincount(labels[train],minlength=3)/len(train)
    final=fit(idx); current=probs(final,f.iloc[[-1]])[0]
    return dict(current=current,accuracy=float((p.argmax(axis=1)==labels[test]).mean()),baseline_accuracy=float((ref.argmax()==labels[test]).mean()),brier=float(np.mean(np.sum((p-one)**2,axis=1))),baseline_brier=float(np.mean(np.sum((ref-one)**2,axis=1))),train=len(train),test=len(test),cut=str(d.index[cut].date()))

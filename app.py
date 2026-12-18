import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from engine import *
from market import render_live, COLORS

st.set_page_config(page_title='NDX Forecast Engine',layout='wide',page_icon='📈')
st.markdown('''<style>.block-container{padding-top:2rem;max-width:1600px} [data-testid="stMetric"]{border:1px solid #283344;border-radius:12px;padding:14px} </style>''',unsafe_allow_html=True)
st.title('NDX / Forecast Engine'); st.caption('PERSONAL RESEARCH TERMINAL · v0.4 WEB')
page=st.sidebar.radio('워크스페이스',['시장 모니터 (분봉·자동 갱신)','시장 국면 · 지지선 연구','예측 연구 (완결 일봉)'],index=0)
if page.startswith('시장 모니터'):
    render_live()
    st.stop()

@st.cache_data(ttl=1800, show_spinner=False, max_entries=16)
def fetch(symbol):
    import yfinance as yf
    z=yf.download(symbol,period='max',interval='1d',auto_adjust=False,progress=False,threads=False,timeout=20)
    if z is None or z.empty: raise ValueError('시세 응답 없음')
    z=clean(z)
    today=pd.Timestamp.now(tz='America/New_York').tz_localize(None).normalize()
    return z[z.index<today]

with st.sidebar:
    st.header('데이터 센터')
    source=st.radio('데이터', ['실제 NDX','CSV 가져오기','가상 데모'],index=0)
    if source=='실제 NDX':
        if st.button('실제 NDX 데이터 새로고침',type='primary'): fetch.clear('^NDX')
        try:
            with st.spinner('NDX 일봉 조회 중'): d=fetch('^NDX')
            label='Yahoo Finance / ^NDX (30분 캐시)'
        except Exception as e:
            st.warning(f'실제 데이터 조회 실패: {e}. CSV 가져오기 또는 가상 데모를 선택하세요.')
            st.stop()
    elif source=='CSV 가져오기':
        upload=st.file_uploader('OHLC CSV',type=['csv'])
        if upload is None: st.stop()
        try: d=clean(pd.read_csv(upload)); label='사용자 CSV · 종목 및 완결봉 여부 미검증'
        except Exception as e: st.error(str(e)); st.stop()
    else: d=sample(); label='가상 데모 (실제 시장 아님)'
    st.caption('미국 당일 거래봉 제외 · 실시간 아님 · 사용자 CSV는 앱에서 파일로 저장하지 않음')
    if len(d)<501: st.error('멀티 타임프레임 연구에는 최소 약 2년 일봉이 필요합니다. 시장 모니터는 별도 이용 가능합니다.'); st.stop()
    latest_date=d.index[-1].date()
    asof=st.date_input('분석 기준일 (리플레이)',value=d.index[-1].date(),min_value=d.index[500].date(),max_value=d.index[-1].date())
    d=d.loc[:pd.Timestamp(asof)]
    if page.startswith('예측'):
        horizon=st.select_slider('예측 거래일',options=[5,10,20,40,60,120],value=20)
        k=st.slider('최대 유사 구간 수',5,50,25); window=st.selectbox('비교 구간 (거래일)',[10,20,40,60],index=1)
        threshold=st.slider('횡보 기준 ± %',.5,10.,2.,.5)
        ma_periods=st.multiselect('일봉 MA Ribbon',MA,default=[5,20,60,120,200])
        lookback=st.selectbox('표시 봉 수',[60,120,250,500],index=1)
        use_context=st.checkbox('시장 변수 예측에 반영 (VXN·SOX·금리·QQQ 등)',value=False,disabled=source!='실제 NDX')
    st.divider(); st.caption('연구용 도구. 예측값은 검증되지 않은 조건부 표본 통계이며 매매 추천이 아닙니다.')

if page=='시장 국면 · 지지선 연구':
    from regime_ui import render_regime
    render_regime(d,label,source,fetch,asof==latest_date)
    st.stop()

if source=='가상 데모': st.warning('가상 데이터 모드 — 실제 NDX 수치가 아닙니다. 왼쪽에서 실제 일봉을 다운로드하거나 CSV를 가져오세요.')
else: st.info(label+' · 마지막 봉 '+str(d.index[-1].date())+' · 실시간 아님')
base=d.close.iloc[-1]; c1,c2,c3,c4=st.columns(4); c1.metric('기준 종가',f'{base:,.2f}'); c2.metric('1일 수익률',f'{(base/d.close.iloc[-2]-1)*100:+.2f}%'); c3.metric('200일선 괴리',f'{(base/d.close.tail(200).mean()-1)*100:+.2f}%'); c4.metric('데이터',f'{len(d):,} 일봉')
colors=['#15b8a6','#63b3ed','#eab308','#f97316','#c084fc','#ec4899','#a3e635','#94a3b8','#f8fafc']
context={}; missing=[]
if use_context:
    with st.spinner('시장 변수 조회 및 과거 데이터 정렬'):
        for name,sym in [('VXN','^VXN'),('SOX','^SOX'),('TNX','^TNX'),('QQQ','QQQ'),('DXY','DX-Y.NYB'),('COPPER','HG=F')]:
            try:
                a=fetch(sym).loc[:d.index[-1]]; x=a.close
                if len(x)<300: raise ValueError('이력 부족')
                context[name]=x
                if name=='QQQ' and (a.volume>0).any(): context['QQQ_VOLUME']=a.volume.where(a.volume>0)
            except Exception: missing.append(name)
    st.caption('예측에 투입되는 시장 변수 (1거래일 지연): '+(', '.join(context) or '없음'))
    if missing: st.warning('조회 실패 · 제외: '+', '.join(missing))
    if not context: st.warning('시장 변수 없이 가격 모델을 사용합니다.')

def plot_chart(z,mas,forecast=None,quantiles=None,fdates=None):
    x=z.tail(lookback); fig=go.Figure(go.Candlestick(x=x.index,open=x.open,high=x.high,low=x.low,close=x.close,name='실제/입력 OHLC',increasing_line_color='#21c49a',decreasing_line_color='#f05c74'))
    for j,n in enumerate(mas):
        m=z.close.rolling(n).mean().reindex(x.index); col=COLORS.get(n,colors[j%len(colors)]); fig.add_trace(go.Scatter(x=x.index,y=m,name=f'MA {n}',line=dict(color=col,width=1.25)))
        if forecast is not None:
            fm=forecast_ma(z,forecast[:,3],n); fig.add_trace(go.Scatter(x=[x.index[-1],*fdates],y=[m.iloc[-1],*fm],name=f'미래 MA {n}',line=dict(color=col,dash='dot',width=1.3),showlegend=False))
    if forecast is not None:
        fig.add_vline(x=x.index[-1].timestamp()*1000,line_dash='dash',line_color='#94a3b8'); fig.add_trace(go.Candlestick(x=fdates,open=forecast[:,0],high=forecast[:,1],low=forecast[:,2],close=forecast[:,3],name='가상 OHLC',opacity=.55,increasing_line_color='#21c49a',decreasing_line_color='#f05c74'))
        if quantiles is not None:
            fig.add_trace(go.Scatter(x=fdates,y=quantiles[0],line=dict(width=0),showlegend=False,hoverinfo='skip')); fig.add_trace(go.Scatter(x=fdates,y=quantiles[2],fill='tonexty',fillcolor='rgba(96,165,250,.13)',line=dict(width=0),name='P10–P90')); fig.add_trace(go.Scatter(x=fdates,y=quantiles[1],line=dict(color='#93c5fd',dash='dash'),name='P50 종가'))
    p=patterns(z).reindex(x.index).fillna(False); mask=p.any(axis=1)
    if mask.any():
        text=p.apply(lambda r:' · '.join(r.index[r]),axis=1)
        fig.add_trace(go.Scatter(x=x.index[mask],y=x.low[mask],mode='markers',marker=dict(size=7,symbol='triangle-up',color='#facc15'),text=text[mask],hovertemplate='%{text}<extra>패턴 후보</extra>',name='캔들 패턴'))
    fig.update_yaxes(tickformat=',.2f',showspikes=True,spikemode='across',spikesnap='cursor')
    fig.update_layout(height=650,template='plotly_dark',paper_bgcolor='#0e1117',plot_bgcolor='#0e1117',margin=dict(l=10,r=10,t=15,b=10),xaxis_rangeslider_visible=False,legend=dict(orientation='h'),hovermode='x unified',yaxis_side='right',dragmode='pan'); fig.update_xaxes(rangebreaks=[dict(bounds=['sat','mon'])],showspikes=True,spikemode='across',spikesnap='cursor'); return fig

def future_dates(last,h):
    try:
        import exchange_calendars as xc
        end=last+pd.Timedelta(days=h*3+15); cal=xc.get_calendar('XNYS',start=last-pd.Timedelta(days=10),end=end+pd.Timedelta(days=10)); dates=cal.sessions_in_range(last+pd.Timedelta(days=1),end)[:h].tz_localize(None)
        if len(dates)!=h: raise ValueError('거래일 부족')
        return dates, 'NYSE 거래일 달력 (NDX 대용)'
    except Exception: return pd.bdate_range(last+pd.Timedelta(days=1),periods=h), '평일 근사 (휴장일 미반영)'

@st.cache_data(ttl=1800,max_entries=32,show_spinner=False)
def compute(d,h,k,w,context): return analogs(d,h,k,w,f=features(d,context))

t1,t2,t3,t4,t5,t6,t7=st.tabs(['차트 연구','미래 경로','과거 유사 구간','백테스트','시장 보조지표','가설 검증','ML 연구'])
with t1:
    tf=st.radio('타임프레임',['D','W','M'],horizontal=True,format_func=lambda x:{'D':'일봉','W':'주봉','M':'월봉'}[x]); z=aggregate(d,tf); mas=ma_periods if tf=='D' else [5,10,20,50,100,200] if tf=='W' else [3,5,10,20,36,60]
    st.plotly_chart(plot_chart(z,mas),use_container_width=True,config={'scrollZoom':True}); st.caption('주·월봉 마지막 봉은 진행 중일 수 있음. 패턴은 참고용이며 확인 캔들 미반영.')
    pat=patterns(z); events=pat.tail(20).apply(lambda row:', '.join(row.index[row]),axis=1); st.dataframe(events[events!=''].rename('탐지 패턴').to_frame(),use_container_width=True)
    st.download_button('현재 기준 OHLC CSV',d.to_csv().encode('utf-8-sig'),'ndx_asof.csv')
try: paths,meta=compute(d,horizon,k,window,context); r,q,probs=summary(paths,base,threshold); ok=True
except ValueError as e: ok=False; err=str(e)
with t2:
    if not ok: st.warning(err)
    else:
        st.subheader('조건부 가격 경로 · 일봉'); st.caption(f'과거 경로 {len(paths)}개를 현재 가격으로 환산. 확률은 표본 빈도이며 시장의 참 확률이 아닙니다.')
        a,b,c=st.columns(3); a.metric('상승 표본',f'{probs[0]:.1%}'); b.metric('횡보 표본',f'{probs[1]:.1%}'); c.metric('하락 표본',f'{probs[2]:.1%}')
        mode=st.radio('경로 선택',['중앙값에 가까운 실제 경로','상위 10% 근접 경로','하위 10% 근접 경로','수동 일일 변화율','미래 캔들 직접 편집'],horizontal=True)
        if mode=='수동 일일 변화율': pct=st.slider('매일 수익률 %',-3.,3.,.2,.05); chosen=manual_path(d,horizon,pct); band=None; st.caption('수동 가정: 꼬리 없는 OHLC. 확률 표는 위 역사 표본과 별개.')
        elif mode=='미래 캔들 직접 편집':
            seed=manual_path(d,horizon,.0)
            custom=pd.DataFrame(seed,columns=['Open','High','Low','Close'])
            custom.insert(0,'거래일',np.arange(1,horizon+1))
            edited=st.data_editor(custom,hide_index=True,disabled=['거래일'],key=f'future_edit_{d.index[-1]}_{horizon}')
            candidate=edited[['Open','High','Low','Close']].to_numpy(dtype=float)
            good=np.isfinite(candidate).all() and (candidate>0).all() and (candidate[:,1]>=candidate[:,[0,2,3]].max(axis=1)).all() and (candidate[:,2]<=candidate[:,[0,1,3]].min(axis=1)).all()
            if good: chosen=candidate
            else: st.warning('OHLC 입력 오류: 고가 ≥ 시가/종가/저가, 저가 ≤ 시가/종가/고가. 수정 전에는 횡보 가정을 표시합니다.'); chosen=seed
            band=None
            st.caption('가상 미래 OHLC를 편집하면 이동평균선 및 레버리지 손익이 다시 계산됩니다.')
        else:
            target={'중앙값에 가까운 실제 경로':.5,'상위 10% 근접 경로':.9,'하위 10% 근접 경로':.1}[mode]; j=int(np.argmin(np.abs(r-np.quantile(r,target)))); chosen=paths[j]; band=q; st.caption('대표 경로 원본 기준일: '+meta.iloc[j]['기준일'])
        dates,calendar=future_dates(d.index[-1],horizon); st.plotly_chart(plot_chart(d,ma_periods,chosen,band,dates),use_container_width=True,config={'scrollZoom':True}); st.caption(calendar+' · 미래 봉은 가상 시나리오')
        a,b,c=st.columns(3); a.metric('대표 경로 마지막 종가',f'{chosen[-1,3]:,.2f}'); b.metric('P10 / P90',f'{q[0,-1]:,.0f} / {q[2,-1]:,.0f}'); c.metric('대표 경로 수익률',f'{(chosen[-1,3]/base-1)*100:+.2f}%')
        rows=[]
        for n in ma_periods:
            fm=forecast_ma(d,chosen[:,3],n); cond=(chosen[:,3]>=fm); hits=np.flatnonzero(cond); allhit=np.mean([np.any(p[:,3]>=forecast_ma(d,p[:,3],n)) for p in paths]); needed=d.close.tail(n-1).mean(); rows.append({'이평선':n,'다음 봉 상회 필요 종가':needed,'마지막 MA':fm[-1],'대표 경로 최초 상회 (거래일)':int(hits[0]+1) if len(hits) else None,'표본 내 기간 중 상회 비율':allhit})
        st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
        st.subheader('레버리지 경로 연구'); capital=st.number_input('가상 원금 (원)',min_value=1000,value=10000000,step=1000000); lev=st.selectbox('일일 배수',[1,2,3,-1,-2,-3],index=1); returns=chosen[:,3]/np.r_[base,chosen[:-1,3]]-1; values=capital*np.cumprod(np.maximum(0,1+lev*returns)); st.metric('대표 경로 종료 평가금액',f'{values[-1]:,.0f}원',f'{(values[-1]/capital-1)*100:+.2f}%'); st.caption('이론 일일 추종. 비용·환율·추적오차·세금 제외. 원금 전액 손실 하한 적용.')
        export=pd.DataFrame(chosen,index=dates,columns=['Open','High','Low','Close']); export.index.name='Date'; st.download_button('대표 미래 OHLC CSV',export.to_csv().encode('utf-8-sig'),'scenario.csv')
        import json
        snapshot={'version':'0.4','source':label,'asof':str(d.index[-1].date()),'generated_utc':pd.Timestamp.now(tz='UTC').isoformat(),'horizon':horizon,'threshold_pct':threshold,'window':window,'k_requested':k,'sample_count':len(paths),'market_variables':list(context),'sample_frequency':probs.tolist(),'terminal_quantiles':q[:,-1].tolist(),'mode':mode,'path':chosen.tolist(),'historical_cases':meta.to_dict('records')}
        st.download_button('예측 원본 JSON 저장',json.dumps(snapshot,ensure_ascii=False,indent=2),'prediction_'+str(d.index[-1].date())+'.json',mime='application/json')
with t3:
    if not ok: st.warning(err)
    else:
        st.caption('비교 변수: MA 괴리·기울기, 수익률, 낙폭, 변동성, ATR, 꼬리, 갭, Ribbon 폭, 최근 가격 경로. 주봉·월봉 완결 기준 및 선택된 시장 변수 반영. 유동성·기업실적은 아직 예측에 미반영.')
        st.dataframe(meta,use_container_width=True,hide_index=True); fig=go.Figure()
        current=d.close.tail(window).to_numpy(); before=go.Figure(go.Scatter(x=np.arange(-window+1,1),y=(current/current[-1]-1)*100,name='현재 비교 구간',line=dict(width=3,color='#f8fafc')))
        for day in meta['기준일'].head(8):
            z=d.loc[:pd.Timestamp(day)].close.tail(window).to_numpy(); before.add_trace(go.Scatter(x=np.arange(-len(z)+1,1),y=(z/z[-1]-1)*100,name=day,opacity=.65))
        before.update_layout(template='plotly_dark',height=380,xaxis_title='기준일 이전 거래일',yaxis_title='기준 종가 대비 %'); st.plotly_chart(before,use_container_width=True)
        for j,p in enumerate(paths[:15]): fig.add_trace(go.Scatter(x=np.arange(horizon+1),y=np.r_[0,(p[:,3]/base-1)*100],mode='lines',name=meta.iloc[j]['기준일'],opacity=.6))
        fig.update_layout(template='plotly_dark',height=400,xaxis_title='거래일',yaxis_title='누적 수익률 %'); st.plotly_chart(fig,use_container_width=True)
with t4:
    st.caption('기준일별 과거 데이터만 사용 · 평가 기간 비중첩 · 단순 과거 빈도 기준 모델과 비교. 현재 선택 설정의 탐색적 검증이며 독립 최종 테스트가 아님.')
    if st.button('워크포워드 검증 실행'):
        with st.spinner('검증 중'): bt=replay(d,horizon,k,threshold,window=window,context=context)
        if bt.empty: st.warning('검증 표본 부족')
        else:
            a,b,c=st.columns(3); a.metric('유사 모델 적중',f'{bt["방향 적중"].mean():.1%}'); b.metric('기준 모델 적중',f'{bt["기준모델 적중"].mean():.1%}'); c.metric('80% 구간 포함률',f'{bt["80% 구간 포함"].mean():.1%}'); st.write(f'Brier (낮을수록 좋음): 모델 {bt.Brier.mean():.3f} / 기준 {bt["기준 Brier"].mean():.3f} · 평가 {len(bt)}회'); st.dataframe(bt,use_container_width=True,hide_index=True); st.download_button('검증 CSV',bt.to_csv(index=False).encode('utf-8-sig'),'backtest.csv')
with t5:
    st.caption('시장 변수 체크박스를 선택하면 지원되는 가격 기반 변수만 예측에 투입. 아래 FRED 자료는 현재 공개된 관측값이며 과거 시점 빈티지가 아니므로 예측에 미투입.')
    if st.button('보조 시장 데이터 조회 (인터넷 필요)'):
        rows=[]
        for name,sym in [('VXN','^VXN'),('VIX','^VIX'),('SOX','^SOX'),('QQQ','QQQ'),('미국 10년물 금리','^TNX'),('달러지수','DX-Y.NYB'),('구리 선물','HG=F')]:
            try:
                x=fetch(sym).loc[:d.index[-1]]; c=x.close; rows.append({'지표':name,'기준일':str(x.index[-1].date()),'값':c.iloc[-1],'20일 변화 %':(c.iloc[-1]/c.iloc[-21]-1)*100})
            except Exception as e: rows.append({'지표':name,'오류':str(e)})
        st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
    if st.button('VXN 교차 검증 (Yahoo / CBOE / FRED)'):
        import requests, io
        try:
            y=fetch('^VXN').loc[:d.index[-1]]
            response=requests.get('https://cdn.cboe.com/api/global/us_indices/daily_prices/VXN_History.csv',timeout=12); response.raise_for_status()
            official=clean(pd.read_csv(io.StringIO(response.text)))
            joint=y[['open','high','low','close']].join(official[['open','high','low','close']],lsuffix='_Yahoo',rsuffix='_CBOE',how='inner')
            if joint.empty: raise ValueError('공통 거래일 없음')
            joint=joint.loc[:d.index[-1]].tail(5)
            for col in ['open','high','low','close']: joint[col+'_일치']=np.isclose(joint[col+'_Yahoo'],joint[col+'_CBOE'],atol=.01,rtol=0)
            st.dataframe(joint,use_container_width=True)
            st.caption(f'Yahoo 마지막 거래일 {y.index[-1].date()} / CBOE 마지막 거래일 {official.index[-1].date()} · 날짜 또는 값 불일치 시 확정 금지')
            try:
                r=requests.get('https://fred.stlouisfed.org/graph/fredgraph.csv',params={'id':'VXNCLS'},timeout=12); r.raise_for_status()
                fred=pd.read_csv(io.StringIO(r.text),index_col=0,parse_dates=True)['VXNCLS'].dropna()
                compared=joint.join(fred.rename('FRED 종가'),how='left')
                compared['FRED-CBOE 종가 일치']=np.isclose(compared['FRED 종가'],compared['close_CBOE'],atol=.01,rtol=0)
                st.dataframe(compared[['close_Yahoo','close_CBOE','FRED 종가','FRED-CBOE 종가 일치']],use_container_width=True)
            except Exception as e: st.warning('FRED 교차 검증 실패: '+str(e))
            v=official.loc[:d.index[-1]].tail(60)
            peak=v.high.max(); peak_day=v.high.idxmax(); close=v.close.iloc[-1]
            st.write(f'CBOE 최근 60거래일 장중 최고 {peak:.2f} ({peak_day.date()}) · 최근 종가 {close:.2f} · 정점 대비 {(close/peak-1)*100:+.2f}%')
            st.caption('45·50 돌파와 -15%/-20% 완화 연구 참고. 최근 60일 고점 기준이며 개별 공포 사이클 확정 및 알림은 미구현.')
        except Exception as e: st.warning('VXN 공식 OHLC 검증 불가: '+str(e))
    if st.button('FRED 금리·유동성·경기 데이터 조회'):
        import requests,io
        from concurrent.futures import ThreadPoolExecutor
        series=[('M2','M2SL'),('연준 총자산','WALCL'),('TGA','WTREGEN'),('ON RRP','RRPONTSYD'),('은행 준비금','WRESBAL'),('기준금리','FEDFUNDS'),('2년물','DGS2'),('10년물','DGS10'),('10년-2년 금리차','T10Y2Y'),('HY 신용스프레드','BAMLH0A0HYM2'),('금융여건 NFCI','NFCI'),('CPI','CPIAUCSL'),('실업률','UNRATE'),('비농업 고용','PAYEMS'),('PCE 물가','PCEPI'),('실질 GDP','GDPC1')]
        def get_fred(item):
            name,code=item
            try:
                response=requests.get('https://fred.stlouisfed.org/graph/fredgraph.csv',params={'id':code},timeout=12); response.raise_for_status()
                z=pd.read_csv(io.StringIO(response.text),index_col=0,parse_dates=True); a=pd.to_numeric(z[code],errors='coerce').dropna()
                return {'지표':name,'FRED ID':code,'관측일':str(a.index[-1].date()),'최신값 (원 단위)':a.iloc[-1],'직전값':a.iloc[-2]}
            except Exception as e: return {'지표':name,'FRED ID':code,'오류':str(e)}
        with ThreadPoolExecutor(max_workers=4) as pool: rows=list(pool.map(get_fred,series))
        st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
        st.caption('각 FRED 시계열의 고유 단위 사용. 관측일과 발표일이 다르며 최신 수정값일 수 있습니다. 과거 예측에는 사용하지 않습니다.')
    st.markdown('경제 데이터 후속 연동: [FRED](https://fred.stlouisfed.org/) / [ALFRED](https://alfred.stlouisfed.org/) · VXN 공식 교차 검증 후속 구현.')

with t6:
    st.subheader('가설 연구실')
    which=st.selectbox('검증할 사건',['월봉 20개월선 하향 이탈','200일선 하향 이탈','200일선 상향 돌파',*patterns(d).columns.tolist()])
    h=st.select_slider('이후 평가 기간',[5,20,60,120,252],value=60,key='hyp_h')
    result=hypothesis(d,which,h)
    st.caption('기준일 종가 이후 수익률 · 평가구간 중복 제거 · 월봉 신호는 다음 거래일 종가부터 평가. 인과관계나 매매성과를 보장하지 않음.')
    if result.empty: st.warning('완료된 평가 표본이 없습니다.')
    else:
        a,b,c,e=st.columns(4); a.metric('독립 사건 수',len(result)); b.metric('상승 비율',f'{(result["이후 수익률 %"]>0).mean():.1%}'); c.metric('평균 수익률',f'{result["이후 수익률 %"].mean():+.2f}%'); e.metric('최악 구간 저점',f'{result["구간 최저 수익률 %"].min():+.2f}%')
        if len(result)<20: st.warning('표본이 20개 미만입니다. 장기 패턴 결론을 일반화하지 마세요.')
        st.dataframe(result,hide_index=True,use_container_width=True)
        st.download_button('가설 결과 CSV',result.to_csv(index=False).encode('utf-8-sig'),'hypothesis.csv')

with t7:
    st.subheader('머신러닝 비교 연구 · 로지스틱 회귀')
    st.caption('시간순 80% 학습 / 20% 검증, 경계에서 미래 결과가 겹치는 학습 표본 제거, 검증 기간 비중첩. 마지막 예측용 모델은 현재까지 결과가 확정된 표본으로 재학습. 보정되지 않은 모델 출력이며 역사적 경로 모델과 별개입니다.')
    if st.button('ML 학습 및 검증 실행'):
        try:
            with st.spinner('모델 학습 중'): result=ml_research(d,horizon,threshold,context)
            a,b,c=st.columns(3); a.metric('ML 상승 출력',f'{result["current"][0]:.1%}'); b.metric('ML 횡보 출력',f'{result["current"][1]:.1%}'); c.metric('ML 하락 출력',f'{result["current"][2]:.1%}')
            a,b=st.columns(2); a.metric('홀드아웃 분류 적중률',f'{result["accuracy"]:.1%}'); b.metric('단순 빈도 기준 모델',f'{result["baseline_accuracy"]:.1%}')
            st.write(f'Brier: ML {result["brier"]:.3f} / 기준 {result["baseline_brier"]:.3f} · 학습 {result["train"]} / 검증 {result["test"]} · 검증 시작 {result["cut"]}')
            if result['test']<20: st.warning('검증 표본이 20개 미만입니다.')
        except Exception as e: st.warning('ML 실행 불가: '+str(e))

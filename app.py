import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from engine import *

st.set_page_config(page_title='NDX Forecast Engine',layout='wide',page_icon='📈')
st.markdown('''<style>.block-container{padding-top:2rem;max-width:1600px} [data-testid="stMetric"]{border:1px solid #283344;border-radius:12px;padding:14px} </style>''',unsafe_allow_html=True)
st.title('NDX / Forecast Engine'); st.caption('PERSONAL RESEARCH TERMINAL · v0.2 WEB · 일봉 기반 조건부 역사 시뮬레이션')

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
    if len(d)<301: st.error('최소 301개 일봉 필요'); st.stop()
    asof=st.date_input('분석 기준일 (리플레이)',value=d.index[-1].date(),min_value=d.index[300].date(),max_value=d.index[-1].date())
    d=d.loc[:pd.Timestamp(asof)]
    horizon=st.select_slider('예측 거래일',options=[5,10,20,40,60,120],value=20)
    k=st.slider('최대 유사 구간 수',5,50,25); window=st.selectbox('비교 구간 (거래일)',[10,20,40,60],index=1)
    threshold=st.slider('횡보 기준 ± %',.5,10.,2.,.5)
    ma_periods=st.multiselect('일봉 MA Ribbon',MA,default=[5,20,60,120,200])
    lookback=st.selectbox('표시 봉 수',[60,120,250,500],index=1)
    st.divider(); st.caption('연구용 도구. 예측값은 검증되지 않은 조건부 표본 통계이며 매매 추천이 아닙니다.')

if source=='가상 데모': st.warning('가상 데이터 모드 — 실제 NDX 수치가 아닙니다. 왼쪽에서 실제 일봉을 다운로드하거나 CSV를 가져오세요.')
else: st.info(label+' · 마지막 봉 '+str(d.index[-1].date())+' · 실시간 아님')
base=d.close.iloc[-1]; c1,c2,c3,c4=st.columns(4); c1.metric('기준 종가',f'{base:,.2f}'); c2.metric('1일 수익률',f'{(base/d.close.iloc[-2]-1)*100:+.2f}%'); c3.metric('200일선 괴리',f'{(base/d.close.tail(200).mean()-1)*100:+.2f}%'); c4.metric('데이터',f'{len(d):,} 일봉')
colors=['#15b8a6','#63b3ed','#eab308','#f97316','#c084fc','#ec4899','#a3e635','#94a3b8','#f8fafc']

def plot_chart(z,mas,forecast=None,quantiles=None,fdates=None):
    x=z.tail(lookback); fig=go.Figure(go.Candlestick(x=x.index,open=x.open,high=x.high,low=x.low,close=x.close,name='실제/입력 OHLC',increasing_line_color='#21c49a',decreasing_line_color='#f05c74'))
    for j,n in enumerate(mas):
        m=z.close.rolling(n).mean().reindex(x.index); col=colors[j%len(colors)]; fig.add_trace(go.Scatter(x=x.index,y=m,name=f'MA {n}',line=dict(color=col,width=1.25)))
        if forecast is not None:
            fm=forecast_ma(z,forecast[:,3],n); fig.add_trace(go.Scatter(x=[x.index[-1],*fdates],y=[m.iloc[-1],*fm],name=f'미래 MA {n}',line=dict(color=col,dash='dot',width=1.3),showlegend=False))
    if forecast is not None:
        fig.add_vline(x=x.index[-1].timestamp()*1000,line_dash='dash',line_color='#94a3b8'); fig.add_trace(go.Candlestick(x=fdates,open=forecast[:,0],high=forecast[:,1],low=forecast[:,2],close=forecast[:,3],name='가상 OHLC',opacity=.55,increasing_line_color='#21c49a',decreasing_line_color='#f05c74'))
        if quantiles is not None:
            fig.add_trace(go.Scatter(x=fdates,y=quantiles[0],line=dict(width=0),showlegend=False,hoverinfo='skip')); fig.add_trace(go.Scatter(x=fdates,y=quantiles[2],fill='tonexty',fillcolor='rgba(96,165,250,.13)',line=dict(width=0),name='P10–P90')); fig.add_trace(go.Scatter(x=fdates,y=quantiles[1],line=dict(color='#93c5fd',dash='dash'),name='P50 종가'))
    fig.update_layout(height=570,template='plotly_dark',paper_bgcolor='#0e1117',plot_bgcolor='#0e1117',margin=dict(l=10,r=10,t=15,b=10),xaxis_rangeslider_visible=False,legend=dict(orientation='h'),hovermode='x unified',yaxis_side='right',dragmode='pan'); fig.update_xaxes(rangebreaks=[dict(bounds=['sat','mon'])]); return fig

def future_dates(last,h):
    try:
        import exchange_calendars as xc
        cal=xc.get_calendar('XNYS'); return cal.sessions_in_range(last+pd.Timedelta(days=1),last+pd.Timedelta(days=h*3+15))[:h].tz_localize(None), 'NYSE 거래일 달력 (NDX 대용)'
    except Exception: return pd.bdate_range(last+pd.Timedelta(days=1),periods=h), '평일 근사 (휴장일 미반영)'

@st.cache_data(ttl=1800,max_entries=32,show_spinner=False)
def compute(d,h,k,w): return analogs(d,h,k,w)

t1,t2,t3,t4,t5=st.tabs(['차트 연구','미래 경로','과거 유사 구간','백테스트','시장 보조지표'])
with t1:
    tf=st.radio('타임프레임',['D','W','M'],horizontal=True,format_func=lambda x:{'D':'일봉','W':'주봉','M':'월봉'}[x]); z=aggregate(d,tf); mas=ma_periods if tf=='D' else [5,10,20,40,60] if tf=='W' else [3,5,10,20,36,60]
    st.plotly_chart(plot_chart(z,mas),use_container_width=True,config={'scrollZoom':True}); st.caption('주·월봉 마지막 봉은 진행 중일 수 있음. 패턴은 참고용이며 확인 캔들 미반영.')
    pat=patterns(z); events=pat.tail(20).apply(lambda row:', '.join(row.index[row]),axis=1); st.dataframe(events[events!=''].rename('탐지 패턴').to_frame(),use_container_width=True)
    st.download_button('현재 기준 OHLC CSV',d.to_csv().encode('utf-8-sig'),'ndx_asof.csv')
try: paths,meta=compute(d,horizon,k,window); r,q,probs=summary(paths,base,threshold); ok=True
except ValueError as e: ok=False; err=str(e)
with t2:
    if not ok: st.warning(err)
    else:
        st.subheader('조건부 가격 경로 · 일봉'); st.caption(f'과거 경로 {len(paths)}개를 현재 가격으로 환산. 확률은 표본 빈도이며 시장의 참 확률이 아닙니다.')
        a,b,c=st.columns(3); a.metric('상승 표본',f'{probs[0]:.1%}'); b.metric('횡보 표본',f'{probs[1]:.1%}'); c.metric('하락 표본',f'{probs[2]:.1%}')
        mode=st.radio('경로 선택',['중앙값에 가까운 실제 경로','상위 10% 근접 경로','하위 10% 근접 경로','수동 일일 변화율'],horizontal=True)
        if mode=='수동 일일 변화율': pct=st.slider('매일 수익률 %',-3.,3.,.2,.05); chosen=manual_path(d,horizon,pct); band=None; st.caption('수동 가정: 꼬리 없는 OHLC. 확률 표는 위 역사 표본과 별개.')
        else:
            target={'중앙값에 가까운 실제 경로':.5,'상위 10% 근접 경로':.9,'하위 10% 근접 경로':.1}[mode]; j=int(np.argmin(np.abs(r-np.quantile(r,target)))); chosen=paths[j]; band=q; st.caption('대표 경로 원본 기준일: '+meta.iloc[j]['기준일'])
        dates,calendar=future_dates(d.index[-1],horizon); st.plotly_chart(plot_chart(d,ma_periods,chosen,band,dates),use_container_width=True,config={'scrollZoom':True}); st.caption(calendar+' · 미래 봉은 가상 시나리오')
        a,b,c=st.columns(3); a.metric('대표 경로 마지막 종가',f'{chosen[-1,3]:,.2f}'); b.metric('P10 / P90',f'{q[0,-1]:,.0f} / {q[2,-1]:,.0f}'); c.metric('대표 경로 수익률',f'{(chosen[-1,3]/base-1)*100:+.2f}%')
        rows=[]
        for n in ma_periods:
            fm=forecast_ma(d,chosen[:,3],n); cond=(chosen[:,3]>=fm); hits=np.flatnonzero(cond); allhit=np.mean([np.any(p[:,3]>=forecast_ma(d,p[:,3],n)) for p in paths]); rows.append({'이평선':n,'마지막 MA':fm[-1],'대표 경로 최초 상회 (거래일)':int(hits[0]+1) if len(hits) else None,'표본 내 기간 중 상회 비율':allhit})
        st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
        st.subheader('레버리지 경로 연구'); capital=st.number_input('가상 원금 (원)',min_value=1000,value=10000000,step=1000000); lev=st.selectbox('일일 배수',[1,2,3,-1,-2,-3],index=1); returns=chosen[:,3]/np.r_[base,chosen[:-1,3]]-1; values=capital*np.cumprod(np.maximum(0,1+lev*returns)); st.metric('대표 경로 종료 평가금액',f'{values[-1]:,.0f}원',f'{(values[-1]/capital-1)*100:+.2f}%'); st.caption('이론 일일 추종. 비용·환율·추적오차·세금 제외. 원금 전액 손실 하한 적용.')
        export=pd.DataFrame(chosen,index=dates,columns=['Open','High','Low','Close']); export.index.name='Date'; st.download_button('대표 미래 OHLC CSV',export.to_csv().encode('utf-8-sig'),'scenario.csv')
with t3:
    if not ok: st.warning(err)
    else:
        st.caption('비교 변수: MA 괴리·기울기, 수익률, 낙폭, 변동성, ATR, 꼬리, 갭, Ribbon 폭, 최근 가격 경로. 매크로 미반영.')
        st.dataframe(meta,use_container_width=True,hide_index=True); fig=go.Figure()
        for j,p in enumerate(paths[:15]): fig.add_trace(go.Scatter(x=np.arange(horizon+1),y=np.r_[0,(p[:,3]/base-1)*100],mode='lines',name=meta.iloc[j]['기준일'],opacity=.6))
        fig.update_layout(template='plotly_dark',height=400,xaxis_title='거래일',yaxis_title='누적 수익률 %'); st.plotly_chart(fig,use_container_width=True)
with t4:
    st.caption('기준일별 과거 데이터만 사용 · 평가 기간 비중첩 · 단순 과거 빈도 기준 모델과 비교. 현재 선택 설정의 탐색적 검증이며 독립 최종 테스트가 아님.')
    if st.button('워크포워드 검증 실행'):
        with st.spinner('검증 중'): bt=replay(d,horizon,k,threshold,window=window)
        if bt.empty: st.warning('검증 표본 부족')
        else:
            a,b,c=st.columns(3); a.metric('유사 모델 적중',f'{bt["방향 적중"].mean():.1%}'); b.metric('기준 모델 적중',f'{bt["기준모델 적중"].mean():.1%}'); c.metric('80% 구간 포함률',f'{bt["80% 구간 포함"].mean():.1%}'); st.write(f'Brier (낮을수록 좋음): 모델 {bt.Brier.mean():.3f} / 기준 {bt["기준 Brier"].mean():.3f} · 평가 {len(bt)}회'); st.dataframe(bt,use_container_width=True,hide_index=True); st.download_button('검증 CSV',bt.to_csv(index=False).encode('utf-8-sig'),'backtest.csv')
with t5:
    st.caption('별도 조회 모듈. 현재 예측 모델에는 투입하지 않음. 선택한 기준일 이후 데이터 제외.')
    if st.button('보조 시장 데이터 조회 (인터넷 필요)'):
        rows=[]
        for name,sym in [('VXN','^VXN'),('VIX','^VIX'),('SOX','^SOX'),('QQQ','QQQ'),('미국 10년물 금리','^TNX'),('달러지수','DX-Y.NYB'),('구리 선물','HG=F')]:
            try:
                x=fetch(sym).loc[:d.index[-1]]; c=x.close; rows.append({'지표':name,'기준일':str(x.index[-1].date()),'값':c.iloc[-1],'20일 변화 %':(c.iloc[-1]/c.iloc[-21]-1)*100})
            except Exception as e: rows.append({'지표':name,'오류':str(e)})
        st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
    st.markdown('경제 데이터 후속 연동: [FRED](https://fred.stlouisfed.org/) / [ALFRED](https://alfred.stlouisfed.org/) · VXN 공식 교차 검증 후속 구현.')

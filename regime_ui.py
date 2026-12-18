"""NDX v0.4: regime, independent weekly event study, current macro snapshot."""
import io
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from regime import completed_weeks,weekly_state,event_study,event_stats,support_snapshot,PERIODS,REGIMES

# These observations are latest revised values, not point-in-time historical data.
FRED_SERIES=[
    ('HY 회사채 OAS','BAMLH0A0HYM2','%','신용'),('IG 회사채 OAS','BAMLC0A0CM','%','신용'),
    ('기준금리 실효치','DFF','%','금리'),('미국 2년물','DGS2','%','금리'),('미국 10년물','DGS10','%','금리'),
    ('금융여건 NFCI','NFCI','지수','금융여건'),
]
@st.cache_data(ttl=1800,show_spinner=False,max_entries=2)
def macro_snapshot():
    import requests
    def get(item):
        name,code,unit,group=item
        try:
            r=requests.get('https://fred.stlouisfed.org/graph/fredgraph.csv',params={'id':code},timeout=12)
            r.raise_for_status()
            x=pd.read_csv(io.StringIO(r.text),index_col=0,parse_dates=True)
            a=pd.to_numeric(x[code],errors='coerce').dropna().sort_index()
            if len(a)<2: raise ValueError('관측 이력 부족')
            date=a.index[-1]; past=a.loc[:date-pd.Timedelta(days=30)]
            if past.empty: delta=np.nan
            else: delta=float(a.iloc[-1]-past.iloc[-1])
            return {'분류':group,'지표':name,'관측일':str(date.date()),'최근값':float(a.iloc[-1]),'단위':unit,'30일 변화 (원 단위)':delta,'출처':f'https://fred.stlouisfed.org/series/{code}'}
        except Exception as e:
            return {'분류':group,'지표':name,'오류':str(e),'출처':f'https://fred.stlouisfed.org/series/{code}'}
    with ThreadPoolExecutor(max_workers=4) as pool: return pd.DataFrame(list(pool.map(get,FRED_SERIES)))

MARKET_SERIES=[('VXN (Yahoo 잠정값)','^VXN'),('SOX','^SOX'),('NVDA','NVDA'),('ORCL','ORCL'),('IREN','IREN'),('소프트뱅크','9984.T')]
def render_regime(d,label,source,fetch,latest):
    st.header('시장 국면 · 지지선 연구')
    st.caption(label+' · 기준일 '+str(d.index[-1].date()))
    if source=='가상 데모': st.warning('가상 데모 — 실제 시장 결과가 아닙니다.')
    w=completed_weeks(d)
    if len(w)<21:
        st.warning('완결 주봉이 부족합니다.'); return
    state=weekly_state(w); r=state.iloc[-1]
    st.subheader('시장 국면')
    a,b,c,e=st.columns(4)
    a.metric('가격 기반 국면',r.Regime)
    b.metric('최근 일봉 종가',f'{d.close.iloc[-1]:,.2f}')
    c.metric('52주 고점 대비 (완결 종가)',f'{r.Drawdown:+.1f}%' if pd.notna(r.Drawdown) else '이력 부족')
    e.metric('50주선 4주 변화',f'{r.Slope50:+.2f}%' if pd.notna(r.Slope50) else '이력 부족')
    st.caption(f'최근 완결 주봉: {w.index[-1].date()} · 20/50/100주선 및 50주선 기울기로 분류한 규칙 기반 기술적 국면입니다. 거시 위험과 별개이며 미래 방향 확률이 아닙니다.')
    with st.expander('국면 판별 기준'):
        st.markdown('상승: 종가가 20·50주선 이상 및 50주선 기울기 양수. 상승 추세 내 조정: 100주선 이상 및 50주선 기울기 양수이나 단기선 이탈. 장기 약세: 100주선 아래 및 50주선 기울기 음수. 하락: 50주선 아래 및 기울기 음수. 그 외 전환·혼조. 100주 및 52주 이력 부족 시 판정하지 않습니다.')
    snap=support_snapshot(d,w)
    st.dataframe(snap.style.format({'최근 완결선':'{:,.2f}','현재 괴리 %':'{:+.2f}','4주 기울기 %':'{:+.2f}'},na_rep='이력 부족'),hide_index=True,use_container_width=True)
    x=w.tail(150)
    fig=go.Figure(go.Candlestick(x=x.index,open=x.open,high=x.high,low=x.low,close=x.close,name='완결 주봉',increasing_line_color='#21c49a',decreasing_line_color='#f05c74'))
    for n,color in zip(PERIODS,['#60a5fa','#a78bfa','#facc15','#f472b6']):
        fig.add_trace(go.Scatter(x=x.index,y=state[f'MA{n}'].reindex(x.index),name=f'SMA {n}주',line=dict(color=color,width=1.6)))
    fig.update_layout(template='plotly_dark',height=420,xaxis_rangeslider_visible=False,margin=dict(l=10,r=10,t=10,b=10),legend=dict(orientation='h'),yaxis=dict(side='right',tickformat=',.0f'))
    st.plotly_chart(fig,use_container_width=True)
    st.divider(); st.subheader('주봉 이동평균선 반등 백테스트')
    a,b,c,e=st.columns(4)
    n=a.selectbox('주봉 SMA',PERIODS,index=2,key='reg_ma')
    h=b.selectbox('이후 관찰 주수',[4,12,26,52],index=1,key='reg_h')
    rf=c.selectbox('직전 시장 국면',['전체',*REGIMES],key='reg_filter')
    kind=e.selectbox('접촉 유형',['모든 접촉','종가 지지','종가 이탈'],key='reg_kind')
    tol=st.slider('접촉 허용 오차 (%)',0.,2.,.5,.1,key='reg_tol')
    events,baseline,sig=event_study(w,n,h,tol,rf,kind)
    st.caption('직전 완결 주봉의 SMA를 접촉 기준으로 고정하고, 위에서 접근한 주의 고가·저가가 허용 범위에 닿은 첫 접촉만 집계합니다. 신호 주 종가부터 이후 완결 주봉까지 평가. 연속 접촉·평가기간 중복 제거. 완전 하방 갭은 별도 처리.')
    last=sig[sig['새 접촉']].tail(1)
    if not last.empty:
        a=last.iloc[0]
        st.write(f"최근 새 접촉: {last.index[-1].date()} · 기준선 {a['기준선']:,.2f} · {'종가 지지' if a['종가 유지'] else '종가 이탈'} · {a['직전 시장 국면']}")
    st.caption(f"해당 {n}주선의 완전 하방 갭 발생: {int(sig['완전 하방 갭'].sum())}회 (전체 이력, 접촉 연구에서 제외)")
    out=event_stats(events); ref=event_stats(baseline)
    if out is None:
        st.info('조건과 관찰기간을 충족하는 독립 사건이 없습니다. 필터를 완화하거나 이력을 늘리세요.')
    else:
        a,b,c,e=st.columns(4)
        a.metric('독립 사건',f"{out['n']}개")
        b.metric('상승 표본 비율',f"{out['win']:.1%}")
        c.metric('수익률 중앙값',f"{out['median']:+.2f}%")
        e.metric('최대 불리 변동 중앙값',f"{out['adverse']:+.2f}%")
        st.caption(f"상승 비율 Wilson 95% 구간 (독립 가정 근사): {out['lo']:.1%}–{out['hi']:.1%} · 최악 불리 변동 {out['worst']:+.2f}% · 수익률 P10/P90 {out['p10']:+.2f}% / {out['p90']:+.2f}%")
        if out['n']<20: st.warning('표본 20개 미만: 통계적 일반화 및 확률 단정에 부적절합니다.')
        if ref:
            st.write(f"비교 기준 (동일 직전 국면 전체, {h}주 간격): {ref['n']}개 · 상승 {ref['win']:.1%} · 수익률 중앙값 {ref['median']:+.2f}%")
            st.caption('비교 기준은 사건 표본을 포함할 수 있으며, 인과 추정 또는 독립 검정은 아닙니다.')
        fig=go.Figure(go.Bar(x=events['기준일'],y=events['이후 수익률 %'],marker_color=np.where(events['이후 수익률 %']>0,'#21c49a','#f05c74')))
        fig.update_layout(template='plotly_dark',height=280,yaxis_title=f'{h}주 수익률 %',margin=dict(l=8,r=8,t=10,b=8))
        st.plotly_chart(fig,use_container_width=True)
        st.dataframe(events,hide_index=True,use_container_width=True)
        st.download_button('이평선 사건 연구 CSV',events.to_csv(index=False).encode('utf-8-sig'),f'weekly_ma{n}_{h}w.csv')
    st.divider(); st.subheader('거시·AI 신용위험 모니터')
    st.caption('금리·신용지표는 기술적 국면과 분리하여 판단합니다. 기업 주가 변화는 신용위험의 직접 측정값이 아닙니다.')
    if source!='실제 NDX' or not latest:
        st.info('현재 시장 스냅샷만 제공됩니다. 가상/CSV/과거 리플레이에 최신 신용정보를 섞지 않습니다.')
        return
    if st.button('최신 금리·신용·AI 시장 데이터 조회',key='reg_macro_btn'):
        with st.spinner('FRED / Yahoo Finance 조회 중'):
            macro=macro_snapshot()
            def get(item):
                name,sym=item
                try:
                    z=fetch(sym); a=z.close
                    if len(a)<21: raise ValueError('20거래일 이력 부족')
                    return {'지표':name,'기준일':str(a.index[-1].date()),'종가':float(a.iloc[-1]),'20거래일 변화 %':float((a.iloc[-1]/a.iloc[-21]-1)*100)}
                except Exception as e: return {'지표':name,'오류':str(e)}
            with ThreadPoolExecutor(max_workers=4) as pool: rows=list(pool.map(get,MARKET_SERIES))
            st.session_state['reg_macro_snapshot']=(macro,pd.DataFrame(rows))
    if 'reg_macro_snapshot' in st.session_state:
        macro,market=st.session_state['reg_macro_snapshot']
        def direction(name):
            x=macro.loc[macro['지표']==name,'30일 변화 (원 단위)'] if '30일 변화 (원 단위)' in macro else pd.Series(dtype=float)
            return float(x.iloc[0]) if len(x) and pd.notna(x.iloc[0]) else np.nan
        hy,ig,rate=direction('HY 회사채 OAS'),direction('IG 회사채 OAS'),direction('기준금리 실효치')
        credit='자료 부족'
        if np.isfinite(hy) and np.isfinite(ig):
            credit='동반 확대' if hy>0 and ig>0 else '동반 축소' if hy<0 and ig<0 else '혼조·보합'
        monetary='자료 부족' if not np.isfinite(rate) else '상승' if rate>0 else '하락' if rate<0 else '보합'
        a,b,c=st.columns(3)
        a.metric('기술적 국면 (완결 주봉)',r.Regime)
        b.metric('HY·IG 신용스프레드 (30일)',credit)
        c.metric('실효 기준금리 (30일)',monetary)
        st.caption('동반 확대·축소는 두 스프레드의 30일 변화 부호만 비교한 방향 지표입니다. 위기 확률 또는 합산 투자점수가 아닙니다.')
        st.dataframe(macro,hide_index=True,use_container_width=True,column_config={'출처':st.column_config.LinkColumn('출처')})
        st.dataframe(market,hide_index=True,use_container_width=True)
        st.caption('FRED는 최신 공개 관측/수정값, 관측일≠발표일. 30일 변화는 지표 자체 단위(금리·스프레드는 %p). Yahoo 종가는 거래소별 시차가 다릅니다. VXN 확정 OHLC는 기존 보조지표 탭의 교차검증을 이용하세요. 조회 실패는 오류로 표시하며, 이 값들은 백테스트나 예측 확률에 투입하지 않습니다.')
    st.markdown('**별도 검증 필요** · 소프트뱅크·오라클 CDS, OpenAI 자금조달, Nvidia 매출채권·현금흐름. 무료 신뢰 가능한 시계열 미연동: 가격으로 대체하거나 점수를 추정하지 않습니다.')

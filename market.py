"""Intraday research terminal. Yahoo polling, not exchange streaming."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from engine import patterns

SYMBOLS={'NASDAQ 100 · NDX':'^NDX','NASDAQ 100 선물 · NQ':'NQ=F','QQQ ETF':'QQQ','SOX 반도체':'^SOX','VXN 변동성':'^VXN'}
INTERVALS={'1분':'1m','5분':'5m','15분':'15m','30분':'30m','1시간':'60m','4시간':'4h','일봉':'1d','주봉':'1wk','월봉':'1mo'}
COLORS={5:'#23cbb0',10:'#83e6c1',20:'#60a5fa',50:'#a78bfa',60:'#eab308',100:'#fda4af',120:'#fb923c',150:'#94a3b8',200:'#d8b4fe'}
@st.cache_data(ttl=60,max_entries=32,show_spinner=False)
def get_bars(symbol,interval):
    import yfinance as yf
    native='60m' if interval=='4h' else interval
    period='5d' if native=='1m' else '1mo' if native in ['5m','15m','30m','60m'] else 'max'
    z=yf.download(symbol,period=period,interval=native,auto_adjust=False,progress=False,threads=False,timeout=15,prepost=False)
    if z is None or z.empty: raise ValueError('Yahoo 응답 없음')
    if isinstance(z.columns,pd.MultiIndex): z.columns=z.columns.get_level_values(0)
    z.columns=[str(c).lower() for c in z.columns]
    cols=['open','high','low','close']
    if 'volume' not in z: z['volume']=np.nan
    z=z[cols+['volume']].dropna(subset=cols).sort_index()
    z=z[~z.index.duplicated(keep='last')]
    if not len(z): raise ValueError('유효한 OHLC 없음')
    z=z[(z[cols]>0).all(axis=1)&(z.high>=z[['open','close','low']].max(axis=1))&(z.low<=z[['open','close','high']].min(axis=1))]
    if z.empty: raise ValueError('비정상 OHLC')
    if z.index.tz is not None: z.index=z.index.tz_convert('America/New_York').tz_localize(None)
    if interval=='4h':
        # Group within exchange date; never combine two dates. First hourly bar anchors each date.
        groups=[]
        for _,g in z.groupby(z.index.normalize()):
            anchor=g.index[0]; ids=((g.index-anchor)/pd.Timedelta(hours=4)).astype(int)
            for _,x in g.groupby(ids):
                groups.append((x.index[0],x.open.iloc[0],x.high.max(),x.low.min(),x.close.iloc[-1],x.volume.sum(min_count=1)))
        z=pd.DataFrame(groups,columns=['time',*cols,'volume']).set_index('time')
    return z,pd.Timestamp.now(tz='UTC')

def live_chart(z,mas,count,symbol,interval,show_patterns=True,fit_ma=True):
    x=z.tail(count); hasvol=symbol!='^NDX' and bool((x.volume.fillna(0)>0).any())
    fig=make_subplots(rows=2 if hasvol else 1,cols=1,shared_xaxes=True,vertical_spacing=.035,row_heights=[.78,.22] if hasvol else [1])
    # Numeric trading-bar index removes overnight/weekend gaps across all markets.
    xs=np.arange(len(x)); labels=x.index.strftime('%Y-%m-%d %H:%M' if interval not in ['1d','1wk','1mo'] else '%Y-%m-%d')
    fig.add_trace(go.Candlestick(x=xs,open=x.open,high=x.high,low=x.low,close=x.close,text=[f'{t}<br>O {o:,.2f}<br>H {h:,.2f}<br>L {l:,.2f}<br>C {c:,.2f}' for t,o,h,l,c in zip(labels,x.open,x.high,x.low,x.close)],hoverinfo='text',name='OHLC',increasing_line_color='#26c4a1',decreasing_line_color='#f06078'),row=1,col=1)
    bounds=[x.low.min(),x.high.max()]
    for n in mas:
        m=z.close.rolling(n).mean().reindex(x.index); fig.add_trace(go.Scatter(x=xs,y=m,text=labels,hovertemplate='%{text}<br>MA '+str(n)+': %{y:,.2f}<extra></extra>',name=f'MA {n}',line=dict(color=COLORS.get(n,'#94a3b8'),width=1.3)),row=1,col=1)
        if fit_ma and m.notna().any(): bounds.extend([m.min(),m.max()])
    if show_patterns:
        p=patterns(z).reindex(x.index).fillna(False); mask=p.any(axis=1).to_numpy()
        if mask.any():
            txt=p.apply(lambda r:' · '.join(r.index[r]),axis=1)
            fig.add_trace(go.Scatter(x=xs[mask],y=x.low.to_numpy()[mask],mode='markers',marker=dict(size=7,symbol='triangle-up',color='#facc15'),text=txt[mask],hovertemplate='%{text}<extra>패턴 후보</extra>',name='캔들 패턴'),row=1,col=1)
    if hasvol:
        fig.add_trace(go.Bar(x=xs,y=x.volume,marker_color=np.where(x.close>=x.open,'#26c4a1','#f06078'),name='거래량'),row=2,col=1)
    step=max(1,len(x)//8); ticks=list(range(0,len(x),step)); pad=max((max(bounds)-min(bounds))*.06,float(x.close.iloc[-1])*.001)
    fig.update_layout(height=670,template='plotly_dark',paper_bgcolor='#0e1117',plot_bgcolor='#0e1117',margin=dict(l=8,r=16,t=15,b=12),legend=dict(orientation='h',y=1.02),hovermode='x unified',dragmode='pan',uirevision=f'{symbol}-{interval}-{count}-{fit_ma}',xaxis_rangeslider_visible=False)
    fig.update_xaxes(tickmode='array',tickvals=ticks,ticktext=[labels[i] for i in ticks],showspikes=True,spikemode='across',spikesnap='cursor',showgrid=True,gridcolor='#1e293b',rangeslider_visible=False)
    fig.update_yaxes(side='right',tickformat=',.2f',showspikes=True,spikemode='across',gridcolor='#1e293b',row=1,col=1,range=[min(bounds)-pad,max(bounds)+pad])
    if hasvol: fig.update_yaxes(side='right',tickformat='~s',row=2,col=1)
    return fig

def render_live():
    st.caption('시장 모니터 · Yahoo Finance 조회형 시세 / 거래소 실시간 보장 없음')
    a,b,c,d=st.columns([2,2,1,1]); symbol=SYMBOLS[a.selectbox('종목',list(SYMBOLS),key='live_symbol')]; label=b.selectbox('봉 주기',list(INTERVALS),index=1,key='live_interval'); interval=INTERVALS[label]; auto=c.toggle('자동 갱신',value=True,key='live_auto'); count=d.selectbox('표시 봉',[60,120,250,500],index=1,key='live_count')
    mas=st.multiselect('MA Ribbon (봉 단위)',list(COLORS),default=[5,20,60,120,200],key='live_mas')
    p,fit=st.columns(2); marks=p.checkbox('패턴 마커 표시',True,key='live_patterns'); fit_ma=fit.checkbox('MA까지 가격축에 포함',True,key='live_fit')
    @st.fragment(run_every='60s' if auto else None)
    def board():
        if st.button('지금 새로고침',key='live_refresh'): get_bars.clear(symbol,interval)
        key=f'bars:{symbol}:{interval}'
        try:
            z,fetched=get_bars(symbol,interval); st.session_state[key]=(z,fetched); stale=False
        except Exception as e:
            if key not in st.session_state: st.error('시세를 불러오지 못했습니다. 잠시 후 다시 조회하거나 다른 종목/주기를 선택하세요. '+str(e)); return
            z,fetched=st.session_state[key]; stale=True; st.warning('조회 실패 · 이 세션의 마지막 정상 데이터를 표시합니다.')
        if stale: st.caption('오래된 데이터일 수 있음')
        last=z.iloc[-1]; prev=z.close.iloc[-2] if len(z)>1 else last.close
        a,b,c,d=st.columns(4); a.metric('최근 봉 가격',f'{last.close:,.2f}'); b.metric('직전 봉 대비',f'{(last.close/prev-1)*100:+.2f}%'); c.metric('최근 고가',f'{last.high:,.2f}'); d.metric('최근 저가',f'{last.low:,.2f}')
        st.caption(f'최근 봉 시작(미 동부): {z.index[-1]} · 마지막 조회(한국): {fetched.tz_convert("Asia/Seoul").strftime("%Y-%m-%d %H:%M:%S")} · 60초 캐시 · 최근 봉은 미완결/수정 가능')
        st.plotly_chart(live_chart(z,mas,count,symbol,interval,marks,fit_ma),use_container_width=True,config={'scrollZoom':True,'displaylogo':False},key='live_plot')
        if symbol=='^NDX': st.caption('NDX는 직접 거래되는 상품이 아닙니다. 거래량은 QQQ 또는 NQ를 선택해 별도로 확인하세요.')
        if interval=='4h': st.caption('4시간봉은 거래일별 첫 1시간봉 기준으로 합성하며 마지막 봉은 짧을 수 있습니다. 거래소 공식 4시간봉이 아님.')
        st.caption('분봉 보관 범위: 1분 약 5일, 기타 분봉·시간봉 약 1개월 요청. 공급처 가용 범위에 따라 달라짐. 자동 갱신은 접속 중에만 작동.')
        st.dataframe(pd.DataFrame([{'MA':n,'값':z.close.rolling(n).mean().iloc[-1],'괴리율 %':(last.close/z.close.rolling(n).mean().iloc[-1]-1)*100} for n in mas]),hide_index=True,use_container_width=True)
    board()

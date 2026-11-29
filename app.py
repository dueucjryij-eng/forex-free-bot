import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import requests
import xml.etree.ElementTree as ET
from urllib.parse import quote

st.set_page_config(page_title="Forex PRO AI Analyzer", page_icon="📈", layout="wide")
st.title("📈 FOREX PRO AI ANALYZER")
st.caption("Candles • Trend • Momentum • Support/Resistance • Zones • Entry • SL • TP • Chart download")

MARKETS = {"XAUUSD":"GC=F","EURUSD":"EURUSD=X","GBPUSD":"GBPUSD=X","USDJPY":"JPY=X","BTCUSD":"BTC-USD","US30":"^DJI","NAS100":"^IXIC"}
FRAMES = {"5m":("5m","5d"),"15m":("15m","1mo"),"30m":("30m","1mo"),"1H":("60m","3mo"),"4H":("1h","2y"),"1D":("1d","5y")}

@st.cache_data(ttl=60)
def load_market(symbol, interval, period):
    data=yf.download(symbol,interval=interval,period=period,auto_adjust=True,progress=False)
    if data is None or data.empty: return pd.DataFrame()
    if isinstance(data.columns,pd.MultiIndex): data.columns=data.columns.get_level_values(0)
    data=data.rename(columns=str.title)
    if not all(c in data.columns for c in ["Open","High","Low","Close"]): return pd.DataFrame()
    return data.dropna(subset=["Open","High","Low","Close"])

def indicators(df):
    d=df.copy(); c=d["Close"]
    d["EMA20"]=c.ewm(span=20,adjust=False).mean(); d["EMA50"]=c.ewm(span=50,adjust=False).mean(); d["EMA200"]=c.ewm(span=200,adjust=False).mean()
    delta=c.diff(); gain=delta.clip(lower=0).ewm(alpha=1/14,adjust=False).mean(); loss=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean()
    d["RSI"]=100-100/(1+gain/loss.replace(0,np.nan))
    d["MACD"]=c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean(); d["MACDSignal"]=d["MACD"].ewm(span=9,adjust=False).mean()
    prev=c.shift(1); tr=pd.concat([d["High"]-d["Low"],(d["High"]-prev).abs(),(d["Low"]-prev).abs()],axis=1).max(axis=1)
    d["ATR"]=tr.ewm(alpha=1/14,adjust=False).mean()
    return d.dropna()

def pivot_levels(d,atr):
    h,l=d["High"].values,d["Low"].values; raw=[]
    for i in range(2,len(d)-2):
        if h[i]>=max(h[i-2:i+3]): raw.append(float(h[i]))
        if l[i]<=min(l[i-2:i+3]): raw.append(float(l[i]))
    price=float(d["Close"].iloc[-1]); tol=max(atr*.35,price*.00015); clusters=[]
    for lev in sorted(raw):
        if clusters and abs(lev-np.mean(clusters[-1]))<=tol: clusters[-1].append(lev)
        else: clusters.append([lev])
    levels=[float(np.mean(x)) for x in clusters]
    supports=sorted([x for x in levels if x<price],reverse=True)[:3]; resistances=sorted([x for x in levels if x>price])[:3]
    return supports,resistances

def plan(d):
    last=d.iloc[-1]; p=float(last["Close"]); atr=float(last["ATR"])
    bull=int(last["EMA20"]>last["EMA50"])+int(p>last["EMA200"])+int(last["MACD"]>last["MACDSignal"])+int(50<last["RSI"]<70)
    bear=int(last["EMA20"]<last["EMA50"])+int(p<last["EMA200"])+int(last["MACD"]<last["MACDSignal"])+int(30<last["RSI"]<50)
    supports,resistances=pivot_levels(d.tail(180),atr)
    if bull>=3 and bull>bear: side="BUY"; sl=p-1.5*atr; risk=p-sl; tps=[p+risk,p+2*risk,p+3*risk]
    elif bear>=3 and bear>bull: side="SELL"; sl=p+1.5*atr; risk=sl-p; tps=[p-risk,p-2*risk,p-3*risk]
    else: side="WAIT"; sl=np.nan; tps=[]
    return side,p,sl,tps,max(bull,bear),supports,resistances

@st.cache_data(ttl=900)
def get_news(symbol):
    url=f"https://news.google.com/rss/search?q={quote(symbol+' financial market news')}&hl=en-US&gl=US&ceid=US:en"
    try:
        r=requests.get(url,timeout=12,headers={"User-Agent":"Mozilla/5.0"}); r.raise_for_status(); root=ET.fromstring(r.content)
        return [{"title":x.findtext("title",""),"link":x.findtext("link","")} for x in root.findall(".//item")[:8]]
    except Exception: return []

with st.sidebar:
    st.header("Market Settings"); pair=st.selectbox("Market",list(MARKETS.keys())); timeframe=st.selectbox("Timeframe",list(FRAMES.keys()),index=1)
    risk_pct=st.slider("Risk per trade (%)",0.25,2.0,1.0,0.25)
    st.caption("Analysis only. No broker orders are placed.")

interval,period=FRAMES[timeframe]
with st.spinner("Loading market candles and calculating analysis..."):
    raw=load_market(MARKETS[pair],interval,period)
if raw.empty or len(raw)<60:
    st.error("Data unavailable or insufficient. Try another market/timeframe.")
    st.stop()
d=indicators(raw)
if d.empty:
    st.error("Not enough candles to calculate indicators."); st.stop()
side,entry,sl,tps,score,supports,resistances=plan(d); latest=d.iloc[-1]; atr=float(latest["ATR"])

cols=st.columns(4); cols[0].metric("Last price",f"{entry:.5f}"); cols[1].metric("RSI (14)",f"{latest['RSI']:.1f}"); cols[2].metric("ATR (14)",f"{atr:.5f}"); cols[3].metric("Signal strength",f"{score}/4")
if side=="BUY": st.success("BUY BIAS — wait for a pullback/retest; do not chase price.")
elif side=="SELL": st.error("SELL BIAS — wait for a pullback/retest; do not chase price.")
else: st.warning("WAIT — indicators are not sufficiently aligned. Avoid forcing a trade.")

left,right=st.columns(2)
with left:
    st.subheader("Trade plan (indicative)"); st.write("**Direction:**",side); st.write(f"**Entry reference:** {entry:.5f}")
    if side!="WAIT":
        st.write(f"**Stop loss:** {sl:.5f}")
        for i,tp in enumerate(tps,1): st.write(f"**TP{i}:** {tp:.5f}")
    else: st.write("No entry/SL/TP plan while signal is WAIT.")
    st.caption(f"Risk setting: {risk_pct:.2f}% of account. Lot size must be calculated using broker contract/tick value and stop distance.")
with right:
    st.subheader("Key price levels")
    st.write("**Support:** "+(", ".join(f"{x:.5f}" for x in supports) if supports else "Not detected"))
    st.write("**Resistance:** "+(", ".join(f"{x:.5f}" for x in resistances) if resistances else "Not detected"))
    st.write(f"**EMA20 / EMA50 / EMA200:** {latest['EMA20']:.5f} / {latest['EMA50']:.5f} / {latest['EMA200']:.5f}")

view=d.tail(150); fig=go.Figure()
fig.add_trace(go.Candlestick(x=view.index,open=view["Open"],high=view["High"],low=view["Low"],close=view["Close"],name="Candles"))
fig.add_trace(go.Scatter(x=view.index,y=view["EMA20"],name="EMA20",line={"width":1.5}))
fig.add_trace(go.Scatter(x=view.index,y=view["EMA50"],name="EMA50",line={"width":1.5}))
fig.add_trace(go.Scatter(x=view.index,y=view["EMA200"],name="EMA200",line={"width":1.5}))
for i,level in enumerate(supports,1):
    fig.add_hline(y=level,line_dash="dot",annotation_text=f"SUPPORT {i}")
    fig.add_hrect(y0=level-atr*.15,y1=level+atr*.15,fillcolor="green",opacity=.10,line_width=0)
for i,level in enumerate(resistances,1):
    fig.add_hline(y=level,line_dash="dot",annotation_text=f"RESISTANCE {i}")
    fig.add_hrect(y0=level-atr*.15,y1=level+atr*.15,fillcolor="red",opacity=.10,line_width=0)
if side!="WAIT":
    fig.add_hline(y=entry,line_color="blue",line_width=2,annotation_text="ENTRY")
    fig.add_hline(y=sl,line_color="red",line_width=2,annotation_text="STOP LOSS")
    for i,tp in enumerate(tps,1): fig.add_hline(y=tp,line_color="green",line_dash="dash",annotation_text=f"TP{i}")
    zone_half=atr*.25
    if side=="BUY": fig.add_hrect(y0=entry-zone_half,y1=entry+zone_half,fillcolor="green",opacity=.18,line_width=0,annotation_text="BUY AREA")
    else: fig.add_hrect(y0=entry-zone_half,y1=entry+zone_half,fillcolor="red",opacity=.18,line_width=0,annotation_text="SELL AREA")
fig.update_layout(height=720,xaxis_rangeslider_visible=False,template="plotly_dark",legend_orientation="h",title=f"{pair} | {timeframe} | {side}")
st.plotly_chart(fig,use_container_width=True)
st.subheader("Save marked chart")
try:
    png=fig.to_image(format="png",width=1600,height=1000,scale=2)
    st.download_button("📥 Download marked chart PNG",data=png,file_name=f"{pair}_{timeframe}_analysis.png",mime="image/png")
except Exception:
    st.warning("PNG export needs Kaleido; use the HTML chart download for now.")
html=fig.to_html(include_plotlyjs=True)
st.download_button("📥 Download chart HTML",data=html,file_name=f"{pair}_{timeframe}_chart.html",mime="text/html")
st.subheader("Indicator table"); st.dataframe(d[["Close","EMA20","EMA50","EMA200","RSI","MACD","MACDSignal","ATR"]].tail(10).round(5),use_container_width=True)
st.subheader("Market news")
news=get_news(pair)
if news:
    for item in news: st.markdown(f"- [{item['title']}]({item['link']})")
else: st.info("News feed temporarily unavailable.")
st.caption("Yahoo Finance data may be delayed/incomplete and differs from broker prices. XAUUSD is represented by gold futures; US30/NAS100 use broad index proxies. Zones and targets are algorithmic estimates, not guaranteed predictions. Demo-test before risking money.")

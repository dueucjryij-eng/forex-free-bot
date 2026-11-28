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
st.caption("Live market data • EMA • RSI • MACD • ATR • Support/Resistance • Trade planning")

MARKETS = {
    "XAUUSD": "GC=F", "EURUSD": "EURUSD=X", "GBPUSD": "GBPUSD=X",
    "USDJPY": "JPY=X", "BTCUSD": "BTC-USD", "US30": "^DJI", "NAS100": "^IXIC"
}
FRAMES = {
    "5m": ("5m", "5d"), "15m": ("15m", "1mo"), "30m": ("30m", "1mo"),
    "1H": ("60m", "3mo"), "4H": ("1h", "2y"), "1D": ("1d", "5y")
}

@st.cache_data(ttl=60)
def load_market(symbol, interval, period):
    data = yf.download(symbol, interval=interval, period=period, auto_adjust=True, progress=False)
    if data is None or data.empty:
        return pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = data.rename(columns=str.title)
    required = ["Open", "High", "Low", "Close"]
    if not all(c in data.columns for c in required):
        return pd.DataFrame()
    return data.dropna(subset=required)

def indicators(df):
    d = df.copy()
    close = d["Close"]
    d["EMA20"] = close.ewm(span=20, adjust=False).mean()
    d["EMA50"] = close.ewm(span=50, adjust=False).mean()
    d["EMA200"] = close.ewm(span=200, adjust=False).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d["RSI"] = 100 - (100 / (1 + rs))
    fast = close.ewm(span=12, adjust=False).mean()
    slow = close.ewm(span=26, adjust=False).mean()
    d["MACD"] = fast - slow
    d["MACDSignal"] = d["MACD"].ewm(span=9, adjust=False).mean()
    prev = d["Close"].shift(1)
    tr = pd.concat([(d["High"]-d["Low"]), (d["High"]-prev).abs(), (d["Low"]-prev).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1/14, adjust=False).mean()
    return d.dropna()

def pivot_levels(d, atr):
    highs, lows = d["High"].values, d["Low"].values
    raw = []
    for i in range(2, len(d)-2):
        if highs[i] >= max(highs[i-2:i+3]):
            raw.append(float(highs[i]))
        if lows[i] <= min(lows[i-2:i+3]):
            raw.append(float(lows[i]))
    price = float(d["Close"].iloc[-1])
    tolerance = max(atr * 0.35, price * 0.00015)
    clusters = []
    for level in sorted(raw):
        if clusters and abs(level - np.mean(clusters[-1])) <= tolerance:
            clusters[-1].append(level)
        else:
            clusters.append([level])
    levels = [float(np.mean(c)) for c in clusters if len(c) >= 1]
    supports = sorted([x for x in levels if x < price], reverse=True)[:3]
    resistances = sorted([x for x in levels if x > price])[:3]
    return supports, resistances

def make_plan(d):
    last = d.iloc[-1]
    price, atr = float(last["Close"]), float(last["ATR"])
    bull = int(last["EMA20"] > last["EMA50"]) + int(price > last["EMA200"]) + int(last["MACD"] > last["MACDSignal"]) + int(50 < last["RSI"] < 70)
    bear = int(last["EMA20"] < last["EMA50"]) + int(price < last["EMA200"]) + int(last["MACD"] < last["MACDSignal"]) + int(30 < last["RSI"] < 50)
    supports, resistances = pivot_levels(d.tail(180), atr)
    if bull >= 3 and bull > bear:
        side = "BUY"
        entry = price
        sl = entry - 1.5 * atr
        risk = entry - sl
        tps = [entry + risk, entry + 2*risk, entry + 3*risk]
    elif bear >= 3 and bear > bull:
        side = "SELL"
        entry = price
        sl = entry + 1.5 * atr
        risk = sl - entry
        tps = [entry - risk, entry - 2*risk, entry - 3*risk]
    else:
        side, entry, sl, tps = "WAIT", price, np.nan, []
    score = max(bull, bear)
    return side, entry, sl, tps, score, supports, resistances

@st.cache_data(ttl=900)
def get_news(symbol):
    q = quote(symbol + " financial market news")
    url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
    try:
        r = requests.get(url, timeout=12, headers={"User-Agent":"Mozilla/5.0"})
        r.raise_for_status()
        root = ET.fromstring(r.content)
        return [{"title": x.findtext("title",""), "link": x.findtext("link","")} for x in root.findall(".//item")[:10]]
    except Exception:
        return []

with st.sidebar:
    st.header("Market Settings")
    pair = st.selectbox("Market", list(MARKETS.keys()))
    timeframe = st.selectbox("Timeframe", list(FRAMES.keys()), index=0)
    risk_pct = st.slider("Risk per trade (%)", 0.25, 2.0, 1.0, 0.25)
    st.caption("Signals are analysis only. No broker orders are placed.")

if st.button("ANALYZE MARKET", type="primary", use_container_width=True):
    interval, period = FRAMES[timeframe]
    with st.spinner("Downloading candles and calculating indicators..."):
        raw = load_market(MARKETS[pair], interval, period)
        if raw.empty or len(raw) < 60:
            st.error("Market data is unavailable or insufficient. Try another timeframe or market.")
            st.stop()
        d = indicators(raw)
        if d.empty:
            st.error("Not enough valid candles to calculate indicators.")
            st.stop()
        side, entry, sl, tps, score, supports, resistances = make_plan(d)
        latest = d.iloc[-1]

    a,b,c,dcol = st.columns(4)
    a.metric("Last price", f"{entry:.5f}")
    b.metric("RSI (14)", f"{latest['RSI']:.1f}")
    c.metric("ATR (14)", f"{latest['ATR']:.5f}")
    dcol.metric("Signal strength", f"{score}/4")

    if side == "BUY":
        st.success("BUY BIAS — trend and momentum agree. Wait for a pullback/retest; do not chase price.")
    elif side == "SELL":
        st.error("SELL BIAS — trend and momentum agree. Wait for a pullback/retest; do not chase price.")
    else:
        st.warning("WAIT — indicators do not provide sufficient agreement. No trade setup.")

    left, right = st.columns(2)
    with left:
        st.subheader("Trade plan (indicative)")
        st.write(f"**Direction:** {side}")
        st.write(f"**Entry reference:** {entry:.5f}")
        if side != "WAIT":
            st.write(f"**Stop loss:** {sl:.5f}")
            for i, tp in enumerate(tps, 1):
                st.write(f"**TP{i}:** {tp:.5f}")
            st.caption(f"Risk setting: {risk_pct:.2f}% of account. Calculate lot size using your broker's contract size, tick value and stop distance.")
        else:
            st.write("Entry / SL / TP are withheld until a valid setup appears.")
    with right:
        st.subheader("Key price levels")
        st.write("**Support:** " + (", ".join(f"{x:.5f}" for x in supports) if supports else "Not detected"))
        st.write("**Resistance:** " + (", ".join(f"{x:.5f}" for x in resistances) if resistances else "Not detected"))
        st.write(f"**EMA20 / EMA50 / EMA200:** {latest['EMA20']:.5f} / {latest['EMA50']:.5f} / {latest['EMA200']:.5f}")

    fig = go.Figure()
    view = d.tail(150)
    fig.add_trace(go.Candlestick(x=view.index, open=view["Open"], high=view["High"], low=view["Low"], close=view["Close"], name="Price"))
    fig.add_trace(go.Scatter(x=view.index, y=view["EMA20"], name="EMA 20", line={"width":1.3}))
    fig.add_trace(go.Scatter(x=view.index, y=view["EMA50"], name="EMA 50", line={"width":1.3}))
    for i, level in enumerate(supports):
        fig.add_hline(y=level, line_dash="dot", annotation_text=f"Support {i+1}")
    for i, level in enumerate(resistances):
        fig.add_hline(y=level, line_dash="dot", annotation_text=f"Resistance {i+1}")
    if side != "WAIT":
        fig.add_hline(y=entry, line_color="blue", annotation_text="Entry")
        fig.add_hline(y=sl, line_color="red", annotation_text="Stop Loss")
        for i, tp in enumerate(tps, 1):
            fig.add_hline(y=tp, line_color="green", line_dash="dash", annotation_text=f"TP{i}")
    fig.update_layout(height=650, xaxis_rangeslider_visible=False, template="plotly_dark", legend_orientation="h")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Indicator dashboard")
    st.dataframe(d[["Close","EMA20","EMA50","EMA200","RSI","MACD","MACDSignal","ATR"]].tail(8).round(5), use_container_width=True)

    st.subheader("Latest market headlines")
    news = get_news(pair)
    if news:
        for item in news:
            st.markdown(f"- [{item['title']}]({item['link']})")
    else:
        st.info("News feed is temporarily unavailable.")

    st.info("Data is supplied by Yahoo Finance and may be delayed, incomplete, or different from your broker's quote. XAUUSD uses gold futures as a proxy; US30/NAS100 use broad index proxies. Support/resistance are algorithmic estimates. This tool is not a guaranteed predictor, does not verify an economic calendar, and does not place trades. Test on demo before risking money.")
else:
    st.info("Choose a market and timeframe in the sidebar, then press ANALYZE MARKET.")
    st.markdown("**Included:** trend alignment, RSI, MACD, ATR-based stop and targets, pivot support/resistance, candlestick chart and headlines.")

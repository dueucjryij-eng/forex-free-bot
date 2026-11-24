
import streamlit as st
import requests
import numpy as np
import xml.etree.ElementTree as ET
from PIL import Image, ImageDraw
from urllib.parse import quote
from io import BytesIO

st.set_page_config(
    page_title="Forex AI Analyzer",
    page_icon="📊",
    layout="wide"
)

st.title("📊 FREE FOREX PRO ANALYZER")
st.caption("Chart Marking | Support | Resistance | News")

pair = st.selectbox(
    "Select Market",
    ["XAUUSD", "EURUSD", "GBPUSD", "USDJPY",
     "BTCUSD", "US30", "NAS100"]
)

timeframe = st.selectbox(
    "Timeframe",
    ["5m", "15m", "30m", "1H", "4H", "1D"]
)

uploaded = st.file_uploader(
    "Upload your chart screenshot",
    type=["png", "jpg", "jpeg"]
)


@st.cache_data(ttl=900)
def get_news(symbol):
    query = quote(symbol + " forex market news")
    url = (
        "https://news.google.com/rss/search?q="
        + query + "&hl=en-US&gl=US&ceid=US:en"
    )

    try:
        response = requests.get(
            url,
            timeout=15,
            headers={"User-Agent": "Mozilla/5.0"}
        )
        response.raise_for_status()

        root = ET.fromstring(response.content)
        results = []

        for item in root.findall(".//item")[:12]:
            title = item.findtext("title", "")
            link = item.findtext("link", "")

            if title:
                results.append({
                    "title": title,
                    "link": link
                })

        return results

    except Exception:
        return []


def find_levels(image):
    arr = np.array(image.convert("RGB"))
    h, w, _ = arr.shape

    # Exclude chart borders and bottom toolbar
    x1 = int(w * 0.05)
    x2 = int(w * 0.90)
    y1 = int(h * 0.08)
    y2 = int(h * 0.88)

    crop = arr[y1:y2, x1:x2]

    r = crop[:, :, 0].astype(int)
    g = crop[:, :, 1].astype(int)
    b = crop[:, :, 2].astype(int)

    # Detect green/red chart pixels
    green = (g > r * 1.20) & (g > b * 1.05) & (g > 65)
    red = (r > g * 1.20) & (r > b * 1.10) & (r > 65)

    row_activity = (green | red).sum(axis=1)

    threshold = max(3, int(crop.shape[1] * 0.008))
    active = np.where(row_activity > threshold)[0]

    groups = []

    for y in active:
        if not groups or y - groups[-1][-1] > 10:
            groups.append([y])
        else:
            groups[-1].append(y)

    levels = []

    for group in groups:
        center = int(np.mean(group))
        strength = int(np.max(row_activity[group]))
        levels.append((center, strength))

    levels.sort(key=lambda item: item[1], reverse=True)

    selected = []
    for y, strength in levels:
        if all(abs(y - old) > 15 for old in selected):
            selected.append(y)

        if len(selected) >= 6:
            break

    selected.sort()

    # Convert to full image coordinates
    selected = [y + y1 for y in selected]

    # Recent candle area color comparison
    recent = crop[:, int(crop.shape[1] * 0.65):]

    rr = recent[:, :, 0].astype(int)
    gg = recent[:, :, 1].astype(int)
    bb = recent[:, :, 2].astype(int)

    green_count = int(
        ((gg > rr * 1.20) & (gg > bb * 1.05) & (gg > 65)).sum()
    )

    red_count = int(
        ((rr > gg * 1.20) & (rr > bb * 1.10) & (rr > 65)).sum()
    )

    if green_count > red_count * 1.3 and green_count > 20:
        signal = "BUY BIAS"
        trend = "UP"
    elif red_count > green_count * 1.3 and red_count > 20:
        signal = "SELL BIAS"
        trend = "DOWN"
    else:
        signal = "WAIT"
        trend = "SIDEWAYS / UNCLEAR"

    # Screen coordinates: lower = support, upper = resistance
    support = selected[-2:] if selected else []
    resistance = selected[:2] if selected else []

    return signal, trend, support, resistance


def mark_chart(image, support, resistance, signal):
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    w, h = image.size

    for y in support:
        draw.line((0, y, w, y), fill=(0, 210, 0), width=3)
        draw.text((10, max(0, y - 18)), "SUPPORT ZONE", fill=(0, 210, 0))

    for y in resistance:
        draw.line((0, y, w, y), fill=(240, 40, 40), width=3)
        draw.text((10, max(0, y - 18)), "RESISTANCE ZONE", fill=(240, 40, 40))

    if support and resistance:
        low = max(support)
        high = min(resistance)

        if low > high:
            entry = (low + high) // 2

            draw.line(
                (0, entry, w, entry),
                fill=(0, 150, 255),
                width=2
            )
            draw.text(
                (w // 2, max(0, entry - 18)),
                "ENTRY AREA - REVIEW",
                fill=(0, 150, 255)
            )

            if signal == "BUY BIAS":
                target = high
                stop = min(h - 1, low + 35)
            elif signal == "SELL BIAS":
                target = low
                stop = max(0, high - 35)
            else:
                target = None
                stop = None

            if target is not None:
                draw.line(
                    (0, target, w, target),
                    fill=(0, 220, 220),
                    width=3
                )
                draw.text(
                    (w // 2, max(0, target - 18)),
                    "TP AREA",
                    fill=(0, 220, 220)
                )

                draw.line(
                    (0, stop, w, stop),
                    fill=(255, 150, 0),
                    width=3
                )
                draw.text(
                    (w // 2, max(0, stop - 18)),
                    "SL AREA",
                    fill=(255, 150, 0)
                )

    return image


if st.button("ANALYZE MY CHART", type="primary"):

    if uploaded is None:
        st.error("First upload your chart screenshot.")

    else:
        try:
            original = Image.open(uploaded).convert("RGB")

            with st.spinner("Analyzing chart..."):
                signal, trend, support, resistance = find_levels(original)

                news = get_news(pair)

                marked = mark_chart(
                    original,
                    support,
                    resistance,
                    signal
                )

            st.subheader("TRADING ANALYSIS")

            st.header(signal)
            st.write("Market:", pair)
            st.write("Timeframe:", timeframe)
            st.write("Visual Trend:", trend)

            if not support or not resistance:
                st.warning(
                    "Chart levels could not be reliably detected. "
                    "Try a clearer screenshot."
                )

            st.subheader("MARKED ORIGINAL CHART")
            st.image(marked, use_container_width=True)

            st.download_button(
                "DOWNLOAD MARKED CHART",
                data=(
                    lambda b: (
                        marked.save(b, format="PNG"),
                        b.getvalue()
                    )[1]
                )(BytesIO()),
                file_name="forex_marked.png",
                mime="image/png"
            )

            st.subheader("LIVE NEWS HEADLINES")

            if news:
                for item in news:
                    st.markdown(
                        f"- [{item['title']}]({item['link']})"
                    )
            else:
                st.warning("News feed is currently unavailable.")

            st.info(
                "News headlines are not a verified economic calendar. "
                "The image analysis is a basic visual estimate, not "
                "professional AI or a confirmed trading signal. "
                "Do not trade using these levels alone."
            )

        except Exception as error:
            st.error("Error: " + str(error))

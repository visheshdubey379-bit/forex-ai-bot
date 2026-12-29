
import streamlit as st
import pandas as pd
import requests
import plotly.graph_objects as go

st.set_page_config(
    page_title="Forex AI Signal Bot V3",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ FOREX AI SIGNAL BOT")
st.caption("Advanced Hybrid Strategy | 5-Minute Scalping")

API_KEY = st.secrets["TWELVE_DATA_API_KEY"]

SYMBOLS = ["EUR/USD", "GBP/USD", "XAU/USD"]


@st.cache_data(ttl=60, show_spinner=False)
def get_data(symbol):
    url = "https://api.twelvedata.com/time_series"

    params = {
        "symbol": symbol,
        "interval": "5min",
        "outputsize": 100,
        "apikey": API_KEY
    }

    response = requests.get(url, params=params, timeout=20)
    response.raise_for_status()
    data = response.json()

    if "values" not in data:
        raise ValueError(data.get("message", "Market data unavailable"))

    df = pd.DataFrame(data["values"])
    df["datetime"] = pd.to_datetime(df["datetime"])

    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = (
        df.dropna()
        .sort_values("datetime")
        .reset_index(drop=True)
    )

    if len(df) < 40:
        raise ValueError("Not enough candles received")

    # EMA indicators
    df["EMA_9"] = df["close"].ewm(
        span=9, adjust=False
    ).mean()

    df["EMA_21"] = df["close"].ewm(
        span=21, adjust=False
    ).mean()

    # RSI 14
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, 1e-10)
    df["RSI_14"] = 100 - (100 / (1 + rs))

    # MACD
    ema12 = df["close"].ewm(
        span=12, adjust=False
    ).mean()

    ema26 = df["close"].ewm(
        span=26, adjust=False
    ).mean()

    df["MACD"] = ema12 - ema26

    df["MACD_SIGNAL"] = df["MACD"].ewm(
        span=9, adjust=False
    ).mean()

    # ATR 14
    previous_close = df["close"].shift(1)

    true_range = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - previous_close).abs(),
            (df["low"] - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    df["ATR_14"] = true_range.ewm(
        alpha=1/14, adjust=False
    ).mean()

    # Recent 20-candle liquidity reference levels
    df["PRIOR_HIGH"] = (
        df["high"].shift(1).rolling(20).max()
    )

    df["PRIOR_LOW"] = (
        df["low"].shift(1).rolling(20).min()
    )

    return df


def analyze(df):
    # Use the previous candle to avoid analysing
    # the currently forming 5-minute candle.
    latest = df.iloc[-2]

    bullish_sweep = (
        latest["low"] < latest["PRIOR_LOW"]
        and latest["close"] > latest["PRIOR_LOW"]
    )

    bearish_sweep = (
        latest["high"] > latest["PRIOR_HIGH"]
        and latest["close"] < latest["PRIOR_HIGH"]
    )

    bullish_break = latest["close"] > latest["PRIOR_HIGH"]
    bearish_break = latest["close"] < latest["PRIOR_LOW"]

    bullish_checks = [
        latest["EMA_9"] > latest["EMA_21"],
        latest["close"] > latest["EMA_9"],
        50 < latest["RSI_14"] < 70,
        latest["MACD"] > latest["MACD_SIGNAL"],
        bullish_sweep or bullish_break
    ]

    bearish_checks = [
        latest["EMA_9"] < latest["EMA_21"],
        latest["close"] < latest["EMA_9"],
        30 < latest["RSI_14"] < 50,
        latest["MACD"] < latest["MACD_SIGNAL"],
        bearish_sweep or bearish_break
    ]

    buy_score = sum(bullish_checks)
    sell_score = sum(bearish_checks)

    if buy_score >= 4 and buy_score > sell_score:
        signal = "BUY"
        reasons = [
            "EMA trend bullish",
            "Price above EMA 9",
            "RSI bullish",
            "MACD bullish",
            "Liquidity sweep / structure confirmation"
        ]
        score = buy_score

    elif sell_score >= 4 and sell_score > buy_score:
        signal = "SELL"
        reasons = [
            "EMA trend bearish",
            "Price below EMA 9",
            "RSI bearish",
            "MACD bearish",
            "Liquidity sweep / structure confirmation"
        ]
        score = sell_score

    else:
        signal = "WAIT"
        reasons = ["Required confirmations not met"]
        score = max(buy_score, sell_score)

    entry = float(latest["close"])
    atr = float(latest["ATR_14"])

    if signal == "BUY":
        stop_loss = entry - (1.5 * atr)
        take_profit = entry + (2 * atr)

    elif signal == "SELL":
        stop_loss = entry + (1.5 * atr)
        take_profit = entry - (2 * atr)

    else:
        stop_loss = None
        take_profit = None

    return {
        "signal": signal,
        "score": score,
        "entry": entry,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "rsi": float(latest["RSI_14"]),
        "atr": atr,
        "candle_time": latest["datetime"],
        "ema9": float(latest["EMA_9"]),
        "ema21": float(latest["EMA_21"]),
        "macd": float(latest["MACD"]),
        "macd_signal": float(latest["MACD_SIGNAL"]),
        "reasons": reasons
    }


def price_format(symbol, value):
    if value is None:
        return "Not generated"

    if "XAU" in symbol:
        return f"{value:.2f}"

    return f"{value:.5f}"


st.info(
    "Signals use the latest completed 5-minute candle. "
    "Data refreshes when you press the button or the 60-second cache expires."
)

if st.button("🔄 Refresh All Market Data"):
    st.cache_data.clear()
    st.rerun()


# Fetch market data for all three pairs
market_data = {}
market_errors = {}

with st.spinner("Fetching market data..."):
    for symbol in SYMBOLS:
        try:
            market_data[symbol] = get_data(symbol)
        except Exception as error:
            market_errors[symbol] = str(error)


st.subheader("📊 Live Market Signals")

columns = st.columns(3)

for index, symbol in enumerate(SYMBOLS):
    with columns[index]:
        st.markdown(f"### {symbol}")

        if symbol in market_errors:
            st.error("Data unavailable")
            st.caption(market_errors[symbol])
            continue

        result = analyze(market_data[symbol])

        if result["signal"] == "BUY":
            st.success("BUY")

        elif result["signal"] == "SELL":
            st.error("SELL")

        else:
            st.warning("WAIT")

        st.metric(
            "Latest Completed Price",
            price_format(symbol, result["entry"])
        )

        st.write(f"**Strategy Score:** {result['score']}/5")
        st.write(f"**RSI:** {result['rsi']:.2f}")


st.divider()

selected = st.selectbox(
    "Select Trading Pair for Detailed Analysis",
    SYMBOLS
)

if selected in market_data:

    df = market_data[selected]
    result = analyze(df)

    st.subheader(f"📈 {selected} — 5 Minute Chart")

    chart_data = df.tail(80)

    fig = go.Figure()

    fig.add_trace(go.Candlestick(
        x=chart_data["datetime"],
        open=chart_data["open"],
        high=chart_data["high"],
        low=chart_data["low"],
        close=chart_data["close"],
        name=selected
    ))

    fig.add_trace(go.Scatter(
        x=chart_data["datetime"],
        y=chart_data["EMA_9"],
        name="EMA 9"
    ))

    fig.add_trace(go.Scatter(
        x=chart_data["datetime"],
        y=chart_data["EMA_21"],
        name="EMA 21"
    ))

    fig.update_layout(
        template="plotly_dark",
        height=500,
        xaxis_rangeslider_visible=False
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("🎯 Trade Analysis")

    st.write(f"**Signal:** {result['signal']}")
    st.write(f"**Strategy Score:** {result['score']}/5")
    st.write(f"**Completed Candle:** {result['candle_time']}")

    a, b, c = st.columns(3)

    a.metric(
        "Entry Reference",
        price_format(selected, result["entry"])
    )

    b.metric(
        "Stop Loss",
        price_format(selected, result["stop_loss"])
    )

    c.metric(
        "Take Profit",
        price_format(selected, result["take_profit"])
    )

    st.write(f"**RSI 14:** {result['rsi']:.2f}")
    st.write(f"**EMA 9:** {result['ema9']:.5f}")
    st.write(f"**EMA 21:** {result['ema21']:.5f}")
    st.write(f"**MACD:** {result['macd']:.5f}")
    st.write(f"**ATR 14:** {result['atr']:.5f}")

    st.subheader("Signal Conditions")

    for reason in result["reasons"]:
        st.write("•", reason)

else:
    st.error(
        f"Could not load {selected}. "
        "Check the API response and try refreshing."
    )


st.warning(
    "Educational experimental strategy only. "
    "Liquidity levels are estimated from recent candles, "
    "not live institutional order-book data. "
    "Spread, slippage and news events are not included. "
    "Test in demo mode before considering any real trade."
)

st.caption("Forex AI Signal Bot | Version 3.0")

"""
Stock Technical Analysis & Recommendation App (Streamlit)

ADDITIONS (WITHOUT BREAKING EXISTING FEATURES / LOGIC):
------------------------------------------------------
1) Price line is now clearly visible on every chart:
   - Price (Close) is always plotted with EMA/VWAP/MVWAP/Bollinger in LINE charts
   - Volume is shown separately as a BAR chart (so it doesn't flatten price)

2) Each chart shows its own HOLD/BUY/SELL label to make interpretation clear.

SETUP:
------
pip install streamlit yfinance pandas ta numpy
streamlit run stock_recommender_app.py
"""

import datetime
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from ta.trend import SMAIndicator, EMAIndicator, MACD
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.volatility import BollingerBands, AverageTrueRange


# ============================================================
# FETCH STOCK DATA
# ============================================================
def fetch_stock_data(ticker: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
    try:
        t = yf.Ticker(ticker)
        df = t.history(period=period, interval=interval)
        if df is None or df.empty:
            return pd.DataFrame()
        df = df[["Open", "High", "Low", "Close", "Volume"]]
        return df
    except Exception:
        return pd.DataFrame()


# ============================================================
# ADD TECHNICAL INDICATORS
# ============================================================
def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    df = df.copy()
    close = df["Close"]
    high = df["High"]
    low = df["Low"]

    # Existing indicators (unchanged)
    df["SMA_50"] = SMAIndicator(close, 50).sma_indicator()
    df["SMA_200"] = SMAIndicator(close, 200).sma_indicator()

    df["EMA_12"] = EMAIndicator(close, 12).ema_indicator()
    df["EMA_26"] = EMAIndicator(close, 26).ema_indicator()

    df["RSI_14"] = RSIIndicator(close, 14).rsi()

    macd_ind = MACD(close)
    df["MACD"] = macd_ind.macd()
    df["MACD_signal"] = macd_ind.macd_signal()
    df["MACD_hist"] = macd_ind.macd_diff()

    bb = BollingerBands(close)
    df["BB_middle"] = bb.bollinger_mavg()
    df["BB_upper"] = bb.bollinger_hband()
    df["BB_lower"] = bb.bollinger_lband()

    stoch = StochasticOscillator(high, low, close)
    df["STOCH_K"] = stoch.stoch()
    df["STOCH_D"] = stoch.stoch_signal()

    atr = AverageTrueRange(high, low, close)
    df["ATR_14"] = atr.average_true_range()

    # Added indicators (already working in your version)
    df["EMA_20"] = EMAIndicator(close, 20).ema_indicator()
    df["EMA_34"] = EMAIndicator(close, 34).ema_indicator()
    df["EMA_50"] = EMAIndicator(close, 50).ema_indicator()

    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3

    # VWAP
    df["VWAP"] = (df["Volume"] * typical_price).cumsum() / df["Volume"].cumsum()

    # MVWAP (20)
    df["MVWAP_20"] = (
        (typical_price * df["Volume"]).rolling(20).sum()
        / df["Volume"].rolling(20).sum()
    )

    return df


# ============================================================
# SAFE ACCESS
# ============================================================
def _safe(series: pd.Series, idx: int):
    try:
        v = series.iloc[idx]
        return None if pd.isna(v) else float(v)
    except Exception:
        return None


# ============================================================
# EXISTING SIGNAL LOGIC (UNCHANGED)
# ============================================================
def compute_indicator_signals(df: pd.DataFrame):
    if len(df) < 2:
        return {}, 0

    signals: Dict[str, Dict[str, Any]] = {}
    total = 0

    close_now = _safe(df["Close"], -1)

    # SMA trend
    sma50_now = _safe(df["SMA_50"], -1)
    sma200_now = _safe(df["SMA_200"], -1)
    sma50_prev = _safe(df["SMA_50"], -2)
    sma200_prev = _safe(df["SMA_200"], -2)

    t_score = 0
    if None not in (sma50_now, sma200_now, sma50_prev, sma200_prev, close_now):
        golden = sma50_prev <= sma200_prev and sma50_now > sma200_now
        death = sma50_prev >= sma200_prev and sma50_now < sma200_now
        up = sma50_now > sma200_now and close_now > sma50_now
        down = sma50_now < sma200_now and close_now < sma50_now

        if golden or up:
            t_score = 2
        elif death or down:
            t_score = -2
    signals["Trend (SMA 50/200)"] = {"score": t_score}
    total += t_score

    # EMA 12/26
    ema12 = _safe(df["EMA_12"], -1)
    ema26 = _safe(df["EMA_26"], -1)
    if ema12 is not None and ema26 is not None:
        e_score = 1 if ema12 > ema26 else -1 if ema12 < ema26 else 0
    else:
        e_score = 0
    signals["EMA 12/26"] = {"score": e_score}
    total += e_score

    # RSI
    rsi = _safe(df["RSI_14"], -1)
    if rsi is not None:
        r_score = 1 if rsi < 30 else -1 if rsi > 70 else 0
    else:
        r_score = 0
    signals["RSI"] = {"score": r_score}
    total += r_score

    # MACD
    macd = _safe(df["MACD"], -1)
    sig = _safe(df["MACD_signal"], -1)
    h_now = _safe(df["MACD_hist"], -1)
    h_prev = _safe(df["MACD_hist"], -2)

    if None not in (macd, sig, h_now, h_prev):
        m_score = 1 if (macd > sig and h_now > h_prev) else -1 if (macd < sig and h_now < h_prev) else 0
    else:
        m_score = 0
    signals["MACD"] = {"score": m_score}
    total += m_score

    # Bollinger
    bb_up = _safe(df["BB_upper"], -1)
    bb_low = _safe(df["BB_lower"], -1)
    if None not in (close_now, bb_up, bb_low):
        b_score = 1 if close_now < bb_low else -1 if close_now > bb_up else 0
    else:
        b_score = 0
    signals["Bollinger"] = {"score": b_score}
    total += b_score

    # Stochastic
    k_now = _safe(df["STOCH_K"], -1)
    d_now = _safe(df["STOCH_D"], -1)
    k_prev = _safe(df["STOCH_K"], -2)
    d_prev = _safe(df["STOCH_D"], -2)

    if None not in (k_now, d_now, k_prev, d_prev):
        s_score = 1 if (k_now < 20 and k_prev <= d_prev and k_now > d_now) else \
                  -1 if (k_now > 80 and k_prev >= d_prev and k_now < d_now) else 0
    else:
        s_score = 0
    signals["Stochastic"] = {"score": s_score}
    total += s_score

    # ATR
    atr = _safe(df["ATR_14"], -1)
    if atr is not None and close_now is not None and close_now != 0:
        pct = atr / close_now * 100
        a_score = 1 if pct < 2 else -1 if pct > 6 else 0
    else:
        a_score = 0
    signals["ATR"] = {"score": a_score}
    total += a_score

    return signals, total


def derive_final_recommendation(score: int) -> Tuple[str, str]:
    if score >= 2:
        return "BUY", f"Score {score} → bullish bias."
    elif score <= -2:
        return "SELL", f"Score {score} → bearish bias."
    return "HOLD", f"Score {score} → mixed / wait for clearer confirmation."


# ============================================================
# PER-CHART RECOMMENDATIONS (ADDITIVE)
# ============================================================
def label_box(rec: str, reason: str):
    """Show colored BUY/SELL/HOLD box."""
    if rec == "BUY":
        st.success(f"✅ **{rec}** — {reason}")
    elif rec == "SELL":
        st.error(f"❌ **{rec}** — {reason}")
    else:
        st.warning(f"⚖️ **{rec}** — {reason}")


def chart_rec_ema(df: pd.DataFrame) -> Tuple[str, str]:
    c = _safe(df["Close"], -1)
    e20 = _safe(df["EMA_20"], -1)
    e34 = _safe(df["EMA_34"], -1)
    e50 = _safe(df["EMA_50"], -1)
    if None in (c, e20, e34, e50):
        return "HOLD", "Not enough EMA data."

    if e20 > e34 > e50 and c > e20:
        return "BUY", "EMA20 > EMA34 > EMA50 and price above EMA20 (bullish stack)."
    if e20 < e34 < e50 and c < e20:
        return "SELL", "EMA20 < EMA34 < EMA50 and price below EMA20 (bearish stack)."
    return "HOLD", "EMAs not clearly stacked or price not confirming."


def chart_rec_bollinger(df: pd.DataFrame) -> Tuple[str, str]:
    c = _safe(df["Close"], -1)
    up = _safe(df["BB_upper"], -1)
    low = _safe(df["BB_lower"], -1)
    if None in (c, up, low):
        return "HOLD", "Not enough Bollinger data."

    if c < low:
        return "BUY", "Price below lower band (potential oversold bounce)."
    if c > up:
        return "SELL", "Price above upper band (potential overbought pullback)."
    return "HOLD", "Price inside bands (neutral)."


def chart_rec_vwap(df: pd.DataFrame) -> Tuple[str, str]:
    c = _safe(df["Close"], -1)
    v = _safe(df["VWAP"], -1)
    if None in (c, v):
        return "HOLD", "Not enough VWAP data."
    if c > v:
        return "BUY", "Price above VWAP (bullish intraday/period bias)."
    if c < v:
        return "SELL", "Price below VWAP (bearish intraday/period bias)."
    return "HOLD", "Price equals VWAP."


def chart_rec_mvwap(df: pd.DataFrame) -> Tuple[str, str]:
    c = _safe(df["Close"], -1)
    mv = _safe(df["MVWAP_20"], -1)
    if None in (c, mv):
        return "HOLD", "Not enough MVWAP data."
    if c > mv:
        return "BUY", "Price above MVWAP(20) (bullish bias)."
    if c < mv:
        return "SELL", "Price below MVWAP(20) (bearish bias)."
    return "HOLD", "Price equals MVWAP."


def chart_rec_macd(df: pd.DataFrame) -> Tuple[str, str]:
    m = _safe(df["MACD"], -1)
    s = _safe(df["MACD_signal"], -1)
    h_now = _safe(df["MACD_hist"], -1)
    h_prev = _safe(df["MACD_hist"], -2)
    if None in (m, s, h_now, h_prev):
        return "HOLD", "Not enough MACD data."

    if m > s and h_now > h_prev:
        return "BUY", "MACD above signal and histogram rising."
    if m < s and h_now < h_prev:
        return "SELL", "MACD below signal and histogram falling."
    return "HOLD", "MACD mixed."


def chart_rec_rsi(df: pd.DataFrame) -> Tuple[str, str]:
    r = _safe(df["RSI_14"], -1)
    if r is None:
        return "HOLD", "Not enough RSI data."
    if r < 30:
        return "BUY", f"RSI {r:.1f} oversold (<30)."
    if r > 70:
        return "SELL", f"RSI {r:.1f} overbought (>70)."
    return "HOLD", f"RSI {r:.1f} neutral (30–70)."


def chart_rec_stoch(df: pd.DataFrame) -> Tuple[str, str]:
    k_now = _safe(df["STOCH_K"], -1)
    d_now = _safe(df["STOCH_D"], -1)
    k_prev = _safe(df["STOCH_K"], -2)
    d_prev = _safe(df["STOCH_D"], -2)
    if None in (k_now, d_now, k_prev, d_prev):
        return "HOLD", "Not enough Stochastic data."

    bullish_cross = k_prev <= d_prev and k_now > d_now
    bearish_cross = k_prev >= d_prev and k_now < d_now

    if k_now < 20 and bullish_cross:
        return "BUY", "Bullish crossover in oversold zone (<20)."
    if k_now > 80 and bearish_cross:
        return "SELL", "Bearish crossover in overbought zone (>80)."
    return "HOLD", "Stochastic neutral/mixed."


def chart_rec_atr(df: pd.DataFrame) -> Tuple[str, str]:
    atr = _safe(df["ATR_14"], -1)
    c = _safe(df["Close"], -1)
    if None in (atr, c) or c == 0:
        return "HOLD", "Not enough ATR data."
    pct = atr / c * 100
    if pct > 6:
        return "HOLD", f"High volatility (ATR ~{pct:.2f}% of price) → risk elevated."
    if pct < 2:
        return "HOLD", f"Low volatility (ATR ~{pct:.2f}% of price) → stable."
    return "HOLD", f"Moderate volatility (ATR ~{pct:.2f}%)."


# ============================================================
# SIMPLE 30-DAY FORECAST (unchanged from your working version)
# ============================================================
def generate_30d_forecast(df: pd.DataFrame, horizon: int = 30) -> pd.Series:
    if df.empty or len(df) < 20:
        return pd.Series(dtype=float)

    close = df["Close"].dropna()
    if close.empty:
        return pd.Series(dtype=float)

    last_price = float(close.iloc[-1])
    returns = np.log(close / close.shift(1)).dropna()
    if len(returns) > 90:
        returns = returns[-90:]
    mu = returns.mean()

    last_date = df.index[-1]
    freq = pd.infer_freq(df.index)
    future_dates = []
    if freq and "W" in freq.upper():
        for i in range(1, horizon + 1):
            future_dates.append(last_date + pd.Timedelta(days=7 * i))
    else:
        for i in range(1, horizon + 1):
            future_dates.append(last_date + pd.Timedelta(days=i))

    forecast_prices = [last_price * np.exp(mu * i) for i in range(1, horizon + 1)]
    return pd.Series(data=forecast_prices, index=pd.to_datetime(future_dates))


# ============================================================
# STREAMLIT APP
# ============================================================
def main():
    st.set_page_config(page_title="Stock Analyzer", page_icon="📈", layout="wide")

    st.sidebar.title("ℹ️ App Info")
    st.sidebar.markdown(
        """
        **Stock Technical Analyzer**

        **FinRL Reference**
        - https://medium.com/@zeyneptufekci.etu/reinforcement-learning-in-stock-prediction-with-finrl-8df9769b60dd

        **Disclaimer**
        Educational use only. Not financial advice.
        """
    )

    st.title("📈 Stock Technical Analysis & Recommendation")

    col1, col2, col3 = st.columns([2, 1, 1])
    ticker = col1.text_input("Ticker", "AAPL").upper().strip()
    period = col2.selectbox("Period", ["1y", "5y", "max"], index=0)
    interval_map = {"Daily": "1d", "Weekly": "1wk"}
    interval_label = col3.selectbox("Interval", list(interval_map.keys()), index=0)
    interval = interval_map[interval_label]

    st.markdown("---")

    if not ticker:
        st.info("Enter a ticker to begin.")
        return

    df = fetch_stock_data(ticker, period, interval)
    if df.empty:
        st.error("Invalid ticker or no data available for the selected period/interval.")
        return

    df = add_technical_indicators(df)

    st.subheader(f"{ticker} – Latest Indicator Snapshot")
    st.dataframe(df.tail(1))

    # Global recommendation (unchanged)
    signals, score = compute_indicator_signals(df)
    rec, expl = derive_final_recommendation(score)

    if rec == "BUY":
        st.success(f"Recommendation: **{rec}**")
    elif rec == "SELL":
        st.error(f"Recommendation: **{rec}**")
    else:
        st.warning(f"Recommendation: **{rec}**")
    st.write(expl)

    st.subheader("Indicator Signal Breakdown")
    sig_table = pd.DataFrame([{"Indicator": k, "Score": v["score"]} for k, v in signals.items()])
    st.dataframe(sig_table)

    st.markdown("---")
    st.header("📊 Charts")

    # 1) Price + EMA 20/34/50
    st.subheader("Price + EMA 20 / 34 / 50")
    ema_rec, ema_reason = chart_rec_ema(df)
    label_box(ema_rec, ema_reason)
    st.line_chart(df[["Close", "EMA_20", "EMA_34", "EMA_50"]])

    # 2) Bollinger Bands (with price)
    st.subheader("Bollinger Bands (with Price)")
    bb_rec, bb_reason = chart_rec_bollinger(df)
    label_box(bb_rec, bb_reason)
    st.line_chart(df[["Close", "BB_upper", "BB_lower"]])

    # 3) VWAP with Price (line) + Volume (bar) => price visible
    st.subheader("VWAP with Price + Volume")
    vwap_rec, vwap_reason = chart_rec_vwap(df)
    label_box(vwap_rec, vwap_reason)
    st.line_chart(df[["Close", "VWAP"]])
    st.caption("Volume (separate scale):")
    st.bar_chart(df[["Volume"]])

    # 4) MVWAP with Price (line) + Volume (bar) => price visible
    st.subheader("MVWAP (20) with Price + Volume")
    mvwap_rec, mvwap_reason = chart_rec_mvwap(df)
    label_box(mvwap_rec, mvwap_reason)
    st.line_chart(df[["Close", "MVWAP_20"]])
    st.caption("Volume (separate scale):")
    st.bar_chart(df[["Volume"]])

    # MACD
    st.subheader("MACD (12, 26, 9)")
    macd_rec, macd_reason = chart_rec_macd(df)
    label_box(macd_rec, macd_reason)
    st.line_chart(df[["MACD", "MACD_signal"]])
    st.bar_chart(df[["MACD_hist"]])

    # RSI
    st.subheader("RSI (14)")
    rsi_rec, rsi_reason = chart_rec_rsi(df)
    label_box(rsi_rec, rsi_reason)
    st.line_chart(df[["RSI_14"]])

    # Stochastic
    st.subheader("Stochastic Oscillator (14, 3)")
    stoch_rec, stoch_reason = chart_rec_stoch(df)
    label_box(stoch_rec, stoch_reason)
    st.line_chart(df[["STOCH_K", "STOCH_D"]])

    # ATR
    st.subheader("ATR (14)")
    atr_rec, atr_reason = chart_rec_atr(df)
    label_box(atr_rec, atr_reason)
    st.line_chart(df[["ATR_14"]])

    # Forecast
    st.markdown("---")
    st.header("🔮 30-Day Price Forecast (FinRL-Inspired)")
    forecast_series = generate_30d_forecast(df, horizon=30)
    if forecast_series.empty:
        st.info("Not enough data to generate a 30-day forecast.")
    else:
        combined = pd.concat([df["Close"], forecast_series.rename("Forecast_Close")], axis=0)
        st.line_chart(combined.to_frame())

    st.caption(f"Data updated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()

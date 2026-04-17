"""
Phase 4 -- Streamlit Dashboard
================================
An interactive web app that lets users explore stock price history,
engineered features, and the ML model's next-day direction prediction.

How to run:
    streamlit run dashboard/app.py

Streamlit basics
-----------------
Streamlit re-runs this entire script top-to-bottom every time the user
interacts with a widget (changes a slider, picks a ticker, etc.).
That's why we use @st.cache_data -- it caches expensive operations like
reading CSVs and loading model files so they don't re-execute on every
widget interaction. Without caching, the app would reload the 5 MB CSV
on every slider move, making it feel sluggish.
"""

import os
import sys

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")   # Non-interactive backend: Streamlit renders figures itself.
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import joblib
import streamlit as st

# ---------------------------------------------------------------------------
# PATHS  (resolve relative to this file so the app works from any directory)
# ---------------------------------------------------------------------------

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE_DIR, "..", "data")
MODEL_DIR = os.path.join(BASE_DIR, "..", "models")

TICKERS      = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]
FEATURE_COLS = ["Daily_Return", "MA20", "MA50", "Volatility20", "RSI14"]

sns.set_theme(style="whitegrid")

# ---------------------------------------------------------------------------
# PAGE CONFIG  (must be the FIRST Streamlit call in the script)
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Stock ML Dashboard",
    page_icon="📈",
    layout="wide",          # Use the full browser width — more room for charts.
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CACHED DATA & MODEL LOADERS
# ---------------------------------------------------------------------------

@st.cache_data
def load_data(ticker: str) -> pd.DataFrame:
    """
    Reads the feature-engineered CSV for one ticker and returns a DataFrame.

    @st.cache_data stores the result after the first call. Subsequent calls
    with the same `ticker` argument return the cached copy instantly.
    The cache is keyed by the function arguments, so each ticker gets its
    own cached entry.
    """
    path = os.path.join(DATA_DIR, f"{ticker}_features.csv")
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    # Add the Target column the same way Phase 3 did, so we can show
    # actual vs. predicted labels in the dashboard.
    df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
    df.dropna(subset=["Target"], inplace=True)
    return df


@st.cache_resource
def load_models(ticker: str):
    """
    Loads the two trained models and the fitted scaler from disk.

    @st.cache_resource is for objects that shouldn't be serialised/copied
    (like sklearn models) -- it caches the live Python object in memory.
    @st.cache_data (used above) is for data that CAN be serialised (DataFrames).
    """
    lr     = joblib.load(os.path.join(MODEL_DIR, f"{ticker}_logistic.pkl"))
    rf     = joblib.load(os.path.join(MODEL_DIR, f"{ticker}_rf.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, f"{ticker}_scaler.pkl"))
    return lr, rf, scaler


# ---------------------------------------------------------------------------
# HELPER: run prediction on a date-filtered slice
# ---------------------------------------------------------------------------

def predict_on_slice(df: pd.DataFrame, scaler, model) -> np.ndarray:
    """
    Scales the feature slice and returns predicted UP-probabilities.
    Returns an array of floats in [0, 1], one per row.
    """
    X = df[FEATURE_COLS].values
    X_scaled = scaler.transform(X)
    return model.predict_proba(X_scaled)[:, 1]   # Probability of class 1 (UP)


# ---------------------------------------------------------------------------
# CHART HELPERS  (each returns a matplotlib Figure)
# ---------------------------------------------------------------------------

def fig_price_chart(df: pd.DataFrame, ticker: str) -> plt.Figure:
    """
    Candlestick-style price chart with MA20 and MA50 overlay.
    We use a line chart here (not true candlesticks) to keep dependencies
    minimal -- adding mplfinance is an optional extension.
    """
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(df.index, df["Close"], label="Close",  linewidth=1,   color="#1f77b4")
    ax.plot(df.index, df["MA20"],  label="MA 20",  linewidth=1.5, linestyle="--", color="orange")
    ax.plot(df.index, df["MA50"],  label="MA 50",  linewidth=1.5, linestyle=":",  color="green")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.xticks(rotation=45, fontsize=7)
    ax.set_title(f"{ticker} — Close Price with Moving Averages", fontsize=12)
    ax.set_ylabel("Price (USD, adjusted)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_returns(df: pd.DataFrame, ticker: str) -> plt.Figure:
    """
    Bar chart of daily returns, coloured green/red by sign.
    Shows volatility clustering visually — calm vs. wild periods.
    """
    fig, ax = plt.subplots(figsize=(12, 3))
    colors = ["#2ecc71" if r >= 0 else "#e74c3c" for r in df["Daily_Return"]]
    ax.bar(df.index, df["Daily_Return"], color=colors, width=1, alpha=0.7)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.xticks(rotation=45, fontsize=7)
    ax.set_title(f"{ticker} — Daily Returns (%)", fontsize=12)
    ax.set_ylabel("Return (%)")
    fig.tight_layout()
    return fig


def fig_volatility(df: pd.DataFrame, ticker: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.fill_between(df.index, df["Volatility20"], alpha=0.4, color="orange")
    ax.plot(df.index, df["Volatility20"], linewidth=0.8, color="darkorange")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.xticks(rotation=45, fontsize=7)
    ax.set_title(f"{ticker} — 20-Day Rolling Volatility", fontsize=12)
    ax.set_ylabel("Volatility (%)")
    fig.tight_layout()
    return fig


def fig_rsi(df: pd.DataFrame, ticker: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(df.index, df["RSI14"], linewidth=0.8, color="purple")
    ax.axhline(70, color="red",   linestyle="--", linewidth=1, label="Overbought (70)")
    ax.axhline(30, color="green", linestyle="--", linewidth=1, label="Oversold (30)")
    ax.axhline(50, color="gray",  linestyle=":",  linewidth=0.8)
    ax.fill_between(df.index, df["RSI14"], 70,
                    where=(df["RSI14"] >= 70), alpha=0.15, color="red")
    ax.fill_between(df.index, df["RSI14"], 30,
                    where=(df["RSI14"] <= 30), alpha=0.15, color="green")
    ax.set_ylim(0, 100)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.xticks(rotation=45, fontsize=7)
    ax.set_title(f"{ticker} — RSI (14-day)", fontsize=12)
    ax.set_ylabel("RSI")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_prediction_signal(df: pd.DataFrame, y_prob: np.ndarray,
                           ticker: str, model_name: str) -> plt.Figure:
    """
    Two-panel chart: Close price on top, model's UP-probability below.
    The green/red shading makes it easy to see where the model is confident.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    ax1.plot(df.index, df["Close"], color="#1f77b4", linewidth=1)
    ax1.set_title(f"{ticker} — Price & Model Signal ({model_name})", fontsize=12)
    ax1.set_ylabel("Close Price")

    ax2.plot(df.index, y_prob, color="darkorange", linewidth=0.8, alpha=0.9)
    ax2.axhline(0.5, color="black", linestyle="--", linewidth=1)
    ax2.fill_between(df.index, y_prob, 0.5,
                     where=(y_prob > 0.5), alpha=0.25, color="green", label="Predicted UP")
    ax2.fill_between(df.index, y_prob, 0.5,
                     where=(y_prob < 0.5), alpha=0.25, color="red",   label="Predicted DOWN")
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("P(next day UP)")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.xticks(rotation=45, fontsize=7)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_return_distribution(df: pd.DataFrame, ticker: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(df["Daily_Return"], bins=80, kde=True, ax=ax, color="steelblue")
    ax.axvline(0, color="red", linestyle="--", linewidth=1)
    mean, std = df["Daily_Return"].mean(), df["Daily_Return"].std()
    ax.set_title(
        f"{ticker} — Return Distribution\nmean={mean:.3f}%  std={std:.3f}%",
        fontsize=11
    )
    ax.set_xlabel("Daily Return (%)")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# MAIN APP LAYOUT
# ---------------------------------------------------------------------------

def main():

    # ── Header ────────────────────────────────────────────────────────────
    st.title("📈 Stock Market ML Dashboard")
    st.markdown(
        "Explore 20 years of stock data, engineered features, and a trained "
        "ML model's next-day direction signal. Built with yfinance, pandas, "
        "scikit-learn, and Streamlit."
    )
    st.divider()

    # ── Sidebar controls ──────────────────────────────────────────────────
    with st.sidebar:
        st.header("Controls")

        ticker = st.selectbox(
            "Select Ticker",
            options=TICKERS,
            index=0,    # Default to AAPL
        )
        # st.selectbox renders a dropdown. The selected string is returned.

        model_choice = st.radio(
            "Prediction Model",
            options=["Logistic Regression", "Random Forest"],
            index=1,
        )
        # st.radio renders radio buttons for mutually exclusive choices.

        st.subheader("Date Range")
        # Load data first so we can set sensible slider bounds.
        df_full = load_data(ticker)

        min_date = df_full.index.min().date()
        max_date = df_full.index.max().date()

        date_range = st.slider(
            "Select date range",
            min_value=min_date,
            max_value=max_date,
            value=(min_date, max_date),
            # value= sets the initial position of both handles.
            format="YYYY-MM-DD",
        )
        # st.slider with a tuple value creates a range slider (two handles).
        # Returns a tuple: (start_date, end_date).

        start_date, end_date = date_range

        st.divider()
        st.caption(
            "Models trained on first 80% of dates (time-ordered split). "
            "Prediction signal uses features only — no future data."
        )

    # ── Filter data to selected date range ────────────────────────────────
    df = df_full.loc[start_date:end_date]

    if len(df) < 20:
        st.warning("Selected date range is too short (fewer than 20 trading days). "
                   "Please widen the range.")
        return
    # Returning early from main() stops Streamlit from rendering the rest.

    # ── Load models ───────────────────────────────────────────────────────
    lr, rf, scaler = load_models(ticker)
    model      = lr if model_choice == "Logistic Regression" else rf
    model_name = model_choice

    # ── Run prediction on the filtered slice ──────────────────────────────
    y_prob = predict_on_slice(df, scaler, model)

    # ── KPI metrics row ───────────────────────────────────────────────────
    # st.columns splits the page into equal-width columns side by side.
    col1, col2, col3, col4, col5 = st.columns(5)

    latest_close   = df["Close"].iloc[-1]
    prev_close     = df["Close"].iloc[-2] if len(df) > 1 else latest_close
    pct_change     = (latest_close - prev_close) / prev_close * 100
    latest_rsi     = df["RSI14"].iloc[-1]
    latest_vol     = df["Volatility20"].iloc[-1]
    latest_signal  = y_prob[-1]

    col1.metric("Last Close",   f"${latest_close:.2f}", f"{pct_change:+.2f}%")
    col2.metric("RSI (14-day)", f"{latest_rsi:.1f}",
                "Overbought" if latest_rsi > 70 else ("Oversold" if latest_rsi < 30 else "Neutral"))
    col3.metric("Volatility",   f"{latest_vol:.2f}%")
    col4.metric("Trading Days", f"{len(df):,}")
    col5.metric(
        "Model Signal",
        f"{'UP' if latest_signal >= 0.5 else 'DOWN'}  ({latest_signal:.0%})",
        f"Confidence: {abs(latest_signal - 0.5) / 0.5:.0%}",
    )
    # st.metric shows a label, a big value, and a smaller delta underneath.
    # The delta is automatically coloured green (positive) or red (negative).

    st.divider()

    # ── Tab layout ────────────────────────────────────────────────────────
    # Tabs keep the page clean: each section is one click away instead of
    # requiring the user to scroll through a very long page.
    tab_price, tab_features, tab_signal, tab_about = st.tabs([
        "📊 Price & MAs",
        "🔬 Feature Analysis",
        "🤖 Model Signal",
        "ℹ️  About",
    ])

    # ── Tab 1: Price & Moving Averages ────────────────────────────────────
    with tab_price:
        st.subheader(f"{ticker} — Price Chart ({start_date} to {end_date})")
        st.pyplot(fig_price_chart(df, ticker))
        # st.pyplot renders a matplotlib Figure object.

        st.subheader("Daily Returns")
        st.pyplot(fig_returns(df, ticker))

        # Summary stats table
        st.subheader("Summary Statistics")
        stats = df[["Close", "Daily_Return", "Volume"]].describe().round(3)
        st.dataframe(stats, use_container_width=True)
        # st.dataframe renders an interactive scrollable table.
        # use_container_width=True makes it stretch to fill the column.

    # ── Tab 2: Feature Analysis ───────────────────────────────────────────
    with tab_features:
        left, right = st.columns(2)

        with left:
            st.subheader("Volatility (20-day rolling)")
            st.pyplot(fig_volatility(df, ticker))

            st.subheader("RSI (14-day)")
            st.pyplot(fig_rsi(df, ticker))

        with right:
            st.subheader("Return Distribution")
            st.pyplot(fig_return_distribution(df, ticker))

            st.subheader("Feature Statistics")
            feat_stats = df[FEATURE_COLS].describe().round(3)
            st.dataframe(feat_stats, use_container_width=True)

        # Correlation heatmap for the selected window
        st.subheader("Feature Correlation (selected window)")
        corr = df[FEATURE_COLS].corr()
        fig_corr, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                    center=0, linewidths=0.5, ax=ax)
        fig_corr.tight_layout()
        st.pyplot(fig_corr)

    # ── Tab 3: Model Signal ───────────────────────────────────────────────
    with tab_signal:
        st.subheader(f"Next-Day Direction Signal — {model_name}")

        # Big signal callout
        signal_pct = latest_signal * 100
        if latest_signal >= 0.65:
            st.success(f"Strong UP signal: {signal_pct:.1f}% confidence")
        elif latest_signal >= 0.5:
            st.info(f"Mild UP signal: {signal_pct:.1f}% confidence")
        elif latest_signal >= 0.35:
            st.warning(f"Mild DOWN signal: {100 - signal_pct:.1f}% confidence")
        else:
            st.error(f"Strong DOWN signal: {100 - signal_pct:.1f}% confidence")

        st.pyplot(fig_prediction_signal(df, y_prob, ticker, model_name))

        # Last 10 predictions table
        st.subheader("Last 10 Predictions")
        last10 = df.tail(10)[["Close", "Daily_Return", "RSI14", "Target"]].copy()
        last10["Signal_Prob"] = y_prob[-10:]
        last10["Predicted"]   = (last10["Signal_Prob"] >= 0.5).astype(int)
        last10["Correct"]     = (last10["Predicted"] == last10["Target"]).map(
                                    {True: "Yes", False: "No"})
        last10 = last10.round(4)
        st.dataframe(last10, use_container_width=True)

        st.caption(
            "Signal is the model's estimated probability that the NEXT trading "
            "day's close will be higher than today's. This is for educational "
            "purposes only — not financial advice."
        )

    # ── Tab 4: About ──────────────────────────────────────────────────────
    with tab_about:
        st.subheader("Project Overview")
        st.markdown("""
This dashboard is the final deliverable of a 4-phase stock market data science project.

**Phase 1 — Data Collection**
Downloaded 20+ years of daily OHLCV data for 5 tickers (AAPL, MSFT, GOOGL, AMZN, TSLA)
using `yfinance`. Prices are split/dividend-adjusted.

**Phase 2 — Feature Engineering**
Engineered 5 features from raw price data:
| Feature | Description |
|---|---|
| `Daily_Return` | % change in Close price day-over-day |
| `MA20` | 20-day simple moving average of Close |
| `MA50` | 50-day simple moving average of Close |
| `Volatility20` | 20-day rolling standard deviation of daily returns |
| `RSI14` | 14-day Relative Strength Index (momentum oscillator, 0–100) |

**Phase 3 — ML Modeling**
Trained two binary classifiers (Logistic Regression and Random Forest) to predict
whether the next trading day's Close will be higher or lower than today's.
Key design decision: **chronological 80/20 train/test split** — no data leakage.

**Results**
Test-set AUC ranges from 0.48–0.55 across tickers and models.
This is consistent with the Efficient Market Hypothesis: technical indicators
alone provide only marginal predictive power. The TSLA Random Forest model
achieved the highest AUC (0.545), reflecting that more volatile stocks may
have slightly more exploitable short-term patterns.

**Stack**: Python · yfinance · pandas · NumPy · scikit-learn · matplotlib · seaborn · Streamlit

**Source code**: `src/phase1_data_collection.py` · `phase2_features_eda.py` · `phase3_modeling.py` · `dashboard/app.py`
        """)


if __name__ == "__main__":
    main()

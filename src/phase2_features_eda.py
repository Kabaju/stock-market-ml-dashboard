"""
Phase 2 -- Feature Engineering & Exploratory Data Analysis (EDA)
=================================================================
Goal: Load the CSVs from Phase 1, engineer five financially meaningful
features, then produce a set of plots that let us understand the data
before we hand it to a machine-learning model.

Features we will build
----------------------
1. Daily Return         -- how much the stock moved today (%)
2. MA20                 -- 20-day moving average of Close price
3. MA50                 -- 50-day moving average of Close price
4. Rolling Volatility   -- 20-day rolling standard deviation of daily returns
5. RSI (14)             -- Relative Strength Index, a momentum indicator

Why engineer features at all?
-------------------------------
Raw OHLCV prices are hard for a model to learn from directly because:
  - Prices are non-stationary (they trend up over decades), so absolute
    levels mislead the model.
  - Features like returns and volatility ARE stationary and capture the
    signal the model actually needs: "is this stock showing momentum?",
    "is it overbought?", "how risky is it right now?"
"""

# ---------------------------------------------------------------------------
# IMPORTS
# ---------------------------------------------------------------------------

import os
import pandas as pd
import numpy as np           # Numerical operations (square roots, means, etc.)
                             # numpy is the foundation that pandas is built on.
import matplotlib
matplotlib.use("Agg")        # Non-interactive backend -- saves to file instead of
                             # opening a window. Safe for scripts run from the terminal.
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns        # Higher-level plotting library built on matplotlib.
                             # Makes correlation heatmaps and distribution plots easy.

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

TICKERS  = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]
DATA_DIR  = os.path.join(os.path.dirname(__file__), "..", "data")
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "..", "plots")

# Seaborn theme: gives all plots a clean, publication-ready look.
# "whitegrid" adds horizontal guide lines which help read chart values.
sns.set_theme(style="whitegrid", palette="tab10")

# ---------------------------------------------------------------------------
# FEATURE ENGINEERING FUNCTIONS
# ---------------------------------------------------------------------------

def compute_daily_return(df: pd.DataFrame) -> pd.Series:
    """
    Daily return = (Close_today - Close_yesterday) / Close_yesterday * 100

    This is also called a 'percentage change' or 'simple return'.
    It answers: "If I owned this stock yesterday, what % did I gain or lose today?"

    WHY FOR ML: Raw price levels drift upward over years, which confuses models.
    Returns are stationary (they don't trend) and comparable across tickers --
    a 2% return means the same thing for AAPL in 2005 as for TSLA in 2020.

    pandas has a built-in method for this: pct_change().
    Multiplying by 100 converts the decimal (0.02) to a percentage (2.0).
    """
    return df["Close"].pct_change() * 100
    # The very first row will be NaN because there's no "yesterday" for day 1.
    # We'll drop all NaN rows at the end of feature engineering.


def compute_moving_average(df: pd.DataFrame, window: int) -> pd.Series:
    """
    A Simple Moving Average (SMA) smooths out day-to-day noise.
    It's the mean of the last `window` closing prices.

    MA20 (20-day) ~ one trading month. Captures short-term trend.
    MA50 (50-day) ~ two trading months. Captures medium-term trend.

    WHY FOR ML:
      - "Is Close > MA20?" is a classic trend signal. When the price is above
        its recent average, momentum traders see an uptrend.
      - "MA20 crossing above MA50" is the famous 'Golden Cross' buy signal.
        We won't hard-code that rule; the model will learn it (or something
        more subtle) from the features directly.

    rolling(window) creates a sliding window of that many rows.
    .mean() computes the average inside each window.
    The first (window - 1) rows are NaN because there aren't enough past days.
    """
    return df["Close"].rolling(window=window).mean()


def compute_rolling_volatility(daily_return: pd.Series, window: int = 20) -> pd.Series:
    """
    Volatility = standard deviation of returns over a rolling window.

    Standard deviation measures how spread out the returns are.
    High volatility means big swings (risky); low volatility means steady moves.

    Example: TSLA routinely has 3-5% daily swings; utilities might have 0.3%.

    WHY FOR ML:
      - Volatility is predictive of near-term volatility (a property called
        'volatility clustering' -- calm periods cluster, wild periods cluster).
      - A model trained without volatility might confuse a big move in a calm
        period with the same move in an already-turbulent period.

    .rolling(window).std() computes the standard deviation inside each window.
    ddof=1 means we use the 'sample' standard deviation (divide by N-1),
    which is the statistically correct choice for a rolling window sample.
    pandas uses ddof=1 by default for .std().
    """
    return daily_return.rolling(window=window).std()


def compute_rsi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Relative Strength Index (RSI) -- a momentum oscillator, range 0 to 100.

    Created by J. Welles Wilder in 1978; still one of the most-used indicators.

    INTUITION:
      RSI measures whether a stock has been going up or down MORE on average
      over the last `period` days.
      - RSI > 70  --> 'overbought': the stock has risen a lot, may pull back.
      - RSI < 30  --> 'oversold':   the stock has fallen a lot, may bounce.
      - RSI ~ 50  --> neutral, no strong signal either way.

    FORMULA:
      1. Compute daily change:   delta = Close.diff()
      2. Separate gains (up) and losses (down):
           gain = delta when positive, else 0
           loss = abs(delta) when negative, else 0
      3. Average gain and average loss over `period` days (Wilder uses EMA).
      4. RS = avg_gain / avg_loss
      5. RSI = 100 - (100 / (1 + RS))

    WHY FOR ML:
      - RSI captures a non-linear relationship: the stock has been pushed up
        a lot recently (high RSI) vs. beaten down (low RSI).
      - Linear models cannot infer this from raw prices, so encoding it as a
        feature gives the model a meaningful head start.
    """
    delta = df["Close"].diff()
    # .diff() computes Close_today - Close_yesterday (first row becomes NaN).

    gain = delta.clip(lower=0)
    # .clip(lower=0) keeps positive values, replaces negatives with 0.
    # So gain is: "how much did the price rise today? (0 if it fell)"

    loss = -delta.clip(upper=0)
    # .clip(upper=0) keeps negative values, replaces positives with 0.
    # We negate it so loss is always a positive number.
    # So loss is: "how much did the price fall today? (0 if it rose)"

    # Exponential Moving Average (EMA) -- gives more weight to recent days.
    # span=period, adjust=False matches Wilder's original smoothing method.
    avg_gain = gain.ewm(span=period, adjust=False).mean()
    avg_loss = loss.ewm(span=period, adjust=False).mean()

    rs = avg_gain / avg_loss
    # RS = Relative Strength. If avg_gain >> avg_loss, RS is large.

    rsi = 100 - (100 / (1 + rs))
    # When RS is very large (lots of gains), RSI approaches 100.
    # When RS is near 0 (lots of losses), RSI approaches 0.

    return rsi


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Master function: receives a single-ticker OHLCV DataFrame and returns
    the same DataFrame with all five engineered feature columns added.
    """
    df = df.copy()
    # .copy() prevents pandas from modifying the original DataFrame.
    # This is a best practice: never mutate the raw data in-place.

    df["Daily_Return"]  = compute_daily_return(df)
    df["MA20"]          = compute_moving_average(df, window=20)
    df["MA50"]          = compute_moving_average(df, window=50)
    df["Volatility20"]  = compute_rolling_volatility(df["Daily_Return"], window=20)
    df["RSI14"]         = compute_rsi(df, period=14)

    # Drop rows where ANY feature is NaN.
    # The worst offender is MA50: the first 49 rows are NaN by design.
    # Keeping NaN rows would corrupt our ML model later.
    df.dropna(inplace=True)

    return df


# ---------------------------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------------------------

def load_all_tickers() -> dict[str, pd.DataFrame]:
    """
    Reads each ticker's CSV, engineers features, and returns a dictionary:
      { "AAPL": DataFrame, "MSFT": DataFrame, ... }

    Using a dictionary (instead of one big DataFrame) makes it easy to
    work with one ticker at a time in the plotting functions below.
    """
    data = {}
    for ticker in TICKERS:
        path = os.path.join(DATA_DIR, f"{ticker}.csv")
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        # index_col=0   --> use the Date column as the row index
        # parse_dates=True --> convert "2004-01-02" string -> datetime object
        #   This is critical: without it, date comparisons and resampling break.

        df = engineer_features(df)
        data[ticker] = df
        print(f"  {ticker}: {len(df):,} rows after feature engineering")

    return data


# ---------------------------------------------------------------------------
# PLOTTING FUNCTIONS
# ---------------------------------------------------------------------------

def plot_price_and_mas(data: dict, ticker: str):
    """
    Plot 1 -- Close price with MA20 and MA50 overlaid.

    This is the most classic chart in technical analysis.
    When MA20 is above MA50, short-term trend is stronger than medium-term
    (bullish). When they cross the other way, it can signal a reversal.
    """
    df = data[ticker]
    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(df.index, df["Close"],  label="Close Price", linewidth=1,   alpha=0.8)
    ax.plot(df.index, df["MA20"],   label="MA 20-day",   linewidth=1.5, linestyle="--")
    ax.plot(df.index, df["MA50"],   label="MA 50-day",   linewidth=1.5, linestyle=":")

    # Format the x-axis to show years cleanly (not a wall of dates).
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.xticks(rotation=45)

    ax.set_title(f"{ticker} -- Close Price with 20 & 50-Day Moving Averages", fontsize=14)
    ax.set_ylabel("Price (USD, adjusted)")
    ax.legend()
    fig.tight_layout()

    path = os.path.join(PLOTS_DIR, f"{ticker}_price_mas.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)   # Free memory -- never skip this in a loop.
    print(f"    Saved: {path}")


def plot_daily_returns_distribution(data: dict, ticker: str):
    """
    Plot 2 -- Distribution of daily returns for one ticker.

    WHY THIS PLOT MATTERS:
      Stock returns are often assumed to be 'normally distributed' in
      academic finance, but in reality they have 'fat tails' -- extreme
      moves happen far more often than a normal curve predicts.
      (This is called kurtosis or leptokurtosis.)

      Seeing this helps us understand: our ML model will encounter days
      with +/-10% moves, and it needs to handle them without breaking.

    seaborn's histplot with kde=True draws both the histogram bars
    AND a smooth Kernel Density Estimate curve on top.
    """
    df = data[ticker]
    fig, ax = plt.subplots(figsize=(8, 5))

    sns.histplot(df["Daily_Return"], bins=100, kde=True, ax=ax, color="steelblue")

    # Mark zero with a vertical dashed line for reference.
    ax.axvline(0, color="red", linestyle="--", linewidth=1, label="0% return")

    # Annotate with summary statistics directly on the chart.
    mean = df["Daily_Return"].mean()
    std  = df["Daily_Return"].std()
    ax.set_title(
        f"{ticker} -- Daily Return Distribution\n"
        f"mean={mean:.3f}%  std={std:.3f}%",
        fontsize=13
    )
    ax.set_xlabel("Daily Return (%)")
    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout()

    path = os.path.join(PLOTS_DIR, f"{ticker}_return_dist.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"    Saved: {path}")


def plot_rolling_volatility(data: dict, ticker: str):
    """
    Plot 3 -- Rolling 20-day volatility over time.

    Great for seeing market regimes: calm periods vs. crises.
    You'll clearly see spikes around:
      - 2008 financial crisis
      - 2020 COVID crash (March 2020 had historic volatility)
      - 2022 interest rate shock

    For ML: volatility is a 'regime indicator'. Models often perform
    differently in high-volatility vs. low-volatility environments,
    so having it as a feature lets the model adjust.
    """
    df = data[ticker]
    fig, ax = plt.subplots(figsize=(14, 4))

    ax.fill_between(df.index, df["Volatility20"], alpha=0.4, color="orange")
    ax.plot(df.index, df["Volatility20"], linewidth=0.8, color="darkorange")

    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.xticks(rotation=45)

    ax.set_title(f"{ticker} -- 20-Day Rolling Volatility (std of daily returns)", fontsize=13)
    ax.set_ylabel("Volatility (%)")
    fig.tight_layout()

    path = os.path.join(PLOTS_DIR, f"{ticker}_volatility.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"    Saved: {path}")


def plot_rsi(data: dict, ticker: str):
    """
    Plot 4 -- RSI over time with overbought/oversold bands.

    The horizontal lines at 70 and 30 are the classic thresholds.
    A good RSI plot should show RSI oscillating between ~20 and ~80,
    rarely staying above 70 or below 30 for long -- those extremes tend
    to revert (but not always!). This is exactly the kind of non-linear
    pattern we want the model to capture.
    """
    df = data[ticker]
    fig, ax = plt.subplots(figsize=(14, 3))

    ax.plot(df.index, df["RSI14"], linewidth=0.8, color="purple")

    # Shade the overbought zone (>70) red and oversold zone (<30) green.
    ax.axhline(70, color="red",   linestyle="--", linewidth=1, label="Overbought (70)")
    ax.axhline(30, color="green", linestyle="--", linewidth=1, label="Oversold (30)")
    ax.axhline(50, color="gray",  linestyle=":",  linewidth=0.8)

    ax.fill_between(df.index, df["RSI14"], 70, where=(df["RSI14"] >= 70), alpha=0.2, color="red")
    ax.fill_between(df.index, df["RSI14"], 30, where=(df["RSI14"] <= 30), alpha=0.2, color="green")

    ax.set_ylim(0, 100)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.xticks(rotation=45)

    ax.set_title(f"{ticker} -- RSI (14-day)", fontsize=13)
    ax.set_ylabel("RSI")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()

    path = os.path.join(PLOTS_DIR, f"{ticker}_rsi.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"    Saved: {path}")


def plot_correlation_heatmap(data: dict):
    """
    Plot 5 -- Correlation heatmap of features across all tickers combined.

    Correlation ranges from -1 (perfectly opposite) to +1 (perfectly aligned).

    WHY THIS PLOT MATTERS FOR ML:
      - Highly correlated features (e.g. MA20 and MA50 both track Close)
        don't add new information -- they're redundant. This is called
        multicollinearity, and it can make models less stable.
      - A heatmap lets us spot that before training so we can make
        informed decisions about which features to keep.
    """
    # Stack all tickers into one DataFrame for the correlation calculation.
    combined = pd.concat(data.values())

    feature_cols = ["Daily_Return", "MA20", "MA50", "Volatility20", "RSI14"]
    corr = combined[feature_cols].corr()
    # .corr() computes the Pearson correlation matrix: a feature_cols x feature_cols
    # table where entry [i,j] is the correlation between feature i and feature j.
    # Diagonal is always 1.0 (a feature is perfectly correlated with itself).

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        corr,
        annot=True,        # Print the correlation number inside each cell.
        fmt=".2f",         # Two decimal places.
        cmap="coolwarm",   # Blue = negative correlation, red = positive.
        center=0,          # Center the colormap at 0.
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap (all tickers)", fontsize=13)
    fig.tight_layout()

    path = os.path.join(PLOTS_DIR, "correlation_heatmap.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"    Saved: {path}")


def plot_all_returns_boxplot(data: dict):
    """
    Plot 6 -- Side-by-side boxplot of daily returns for all five tickers.

    A boxplot shows:
      - The box: middle 50% of values (IQR -- interquartile range)
      - The line inside: median
      - Whiskers: ~95% of data
      - Dots beyond whiskers: outliers (extreme days)

    WHY THIS PLOT MATTERS:
      - It's the quickest way to compare risk across tickers.
      - TSLA's box will be much wider than MSFT's -- that is volatility.
      - Outlier dots represent crashes and moonshots.
    """
    rows = []
    for ticker, df in data.items():
        for ret in df["Daily_Return"]:
            rows.append({"Ticker": ticker, "Daily_Return": ret})
    plot_df = pd.DataFrame(rows)
    # We could use pd.concat and melt here, but this explicit loop is
    # easier to follow for a beginner.

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=plot_df, x="Ticker", y="Daily_Return", hue="Ticker",
                ax=ax, palette="tab10", legend=False)
    ax.axhline(0, color="red", linestyle="--", linewidth=1)
    ax.set_title("Daily Return Distribution by Ticker (2004-2024)", fontsize=13)
    ax.set_ylabel("Daily Return (%)")
    fig.tight_layout()

    path = os.path.join(PLOTS_DIR, "all_tickers_returns_boxplot.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"    Saved: {path}")


def print_feature_summary(data: dict):
    """
    Print a statistical summary of all engineered features for each ticker.
    This is the first thing you'd include in a Jupyter notebook or project report.
    """
    feature_cols = ["Daily_Return", "MA20", "MA50", "Volatility20", "RSI14"]
    print("\n" + "=" * 70)
    print("Feature Summary Statistics")
    print("=" * 70)
    for ticker, df in data.items():
        print(f"\n--- {ticker} ---")
        # .describe() gives count, mean, std, min, 25th/50th/75th percentile, max.
        print(df[feature_cols].describe().round(3).to_string())


# ---------------------------------------------------------------------------
# SAVE ENGINEERED DATA
# ---------------------------------------------------------------------------

def save_engineered_data(data: dict):
    """
    Save each ticker's feature-engineered DataFrame back to CSV.
    These are the files Phase 3 (ML) will load -- NOT the raw OHLCV files.
    Naming them *_features.csv makes it clear they're processed.
    """
    for ticker, df in data.items():
        path = os.path.join(DATA_DIR, f"{ticker}_features.csv")
        df.to_csv(path)
        print(f"  Saved features -> {path}")


# ---------------------------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Phase 2 -- Feature Engineering & EDA")
    print("=" * 60)

    os.makedirs(PLOTS_DIR, exist_ok=True)

    # Step 1: Load and engineer features
    print("\n[1] Loading data and engineering features...")
    data = load_all_tickers()

    # Step 2: Print summary statistics
    print_feature_summary(data)

    # Step 3: Generate all plots
    print("\n[2] Generating plots...")

    for ticker in TICKERS:
        print(f"\n  {ticker}:")
        plot_price_and_mas(data, ticker)
        plot_daily_returns_distribution(data, ticker)
        plot_rolling_volatility(data, ticker)
        plot_rsi(data, ticker)

    print("\n  Cross-ticker plots:")
    plot_correlation_heatmap(data)
    plot_all_returns_boxplot(data)

    # Step 4: Save feature-engineered CSVs for Phase 3
    print("\n[3] Saving feature-engineered data...")
    save_engineered_data(data)

    print("\nPhase 2 complete. Plots saved to /plots.  Ready for Phase 3 -- ML Modeling.")


if __name__ == "__main__":
    main()

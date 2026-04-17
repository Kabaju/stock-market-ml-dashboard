"""
Phase 1 — Data Collection
=========================
Goal: Download 20+ years of daily OHLCV stock data for 5 tickers using yfinance,
then save each ticker's data to its own CSV file in the /data folder.

OHLCV = Open, High, Low, Close, Volume — the standard five columns in daily stock data.
"""

# ---------------------------------------------------------------------------
# IMPORTS
# ---------------------------------------------------------------------------

import yfinance as yf   # Third-party library that wraps Yahoo Finance's API.
                        # Lets us download historical price data with one function call.

import pandas as pd     # The core data-manipulation library in Python.
                        # A "DataFrame" is like a spreadsheet in memory — rows × columns.

import os               # Built-in module for file-system operations (checking if folders
                        # exist, building file paths in a cross-platform way, etc.)

from datetime import datetime  # We'll use this to print a human-readable timestamp
                               # so we know exactly when the data was fetched.

# ---------------------------------------------------------------------------
# CONFIGURATION  (change these to explore other tickers or date ranges)
# ---------------------------------------------------------------------------

TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]
# Why these five?
#   AAPL  — Apple:   one of the most liquid, closely-watched stocks in the world.
#   MSFT  — Microsoft: similar profile; great for comparing two big-tech names.
#   GOOGL — Alphabet: search/ad revenue model, very different from hardware-first AAPL.
#   AMZN  — Amazon:  e-commerce + cloud (AWS); high-growth, high-volatility history.
#   TSLA  — Tesla:   extreme volatility, sentiment-driven — tests model edge cases.

START_DATE = "2004-01-01"   # 20+ years of data. More history = more training examples
END_DATE   = "2024-12-31"   # for our ML model later and more robust feature statistics.

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
# os.path.dirname(__file__)  → folder where THIS script lives  (src/)
# ".."                       → one level up                    (YFinance/)
# "data"                     → into the data sub-folder        (YFinance/data/)
# os.path.join handles the slashes correctly on Windows, Mac, and Linux.

# ---------------------------------------------------------------------------
# HELPER FUNCTION — download one ticker and return a cleaned DataFrame
# ---------------------------------------------------------------------------

def download_ticker(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    Downloads daily OHLCV data for a single ticker symbol.

    Parameters
    ----------
    ticker : str   — e.g. "AAPL"
    start  : str   — start date in "YYYY-MM-DD" format
    end    : str   — end date   in "YYYY-MM-DD" format

    Returns
    -------
    pd.DataFrame with columns: Open, High, Low, Close, Volume
    Index: DatetimeIndex (one row per trading day)
    """

    print(f"  Downloading {ticker} …", end=" ", flush=True)

    # yf.download is the main entry point.
    # auto_adjust=True  → prices are already adjusted for stock splits and dividends.
    #   WHY THIS MATTERS: Apple did a 4-for-1 split in 2020. Without adjustment,
    #   the price chart would show a fake 75% drop overnight. Adjusted prices
    #   give us a continuous, comparable series across time.
    # progress=False    → suppresses yfinance's own progress bar (we print our own).
    raw: pd.DataFrame = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
    )

    # ── Sanity check ──────────────────────────────────────────────────────
    if raw.empty:
        print("WARNING: no data returned!")
        return raw

    # yfinance sometimes returns a MultiIndex column header when downloading
    # a single ticker (a quirk of the library). Flatten it if needed.
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    # Keep only the five standard OHLCV columns.
    # Dropping extras (like "Dividends", "Stock Splits") keeps our CSVs lean.
    ohlcv_cols = ["Open", "High", "Low", "Close", "Volume"]
    df = raw[ohlcv_cols].copy()

    # Add the ticker symbol as a column so we know where each row came from
    # when we later merge all tickers into one DataFrame for ML.
    df["Ticker"] = ticker

    # Drop any rows where ALL price columns are NaN.
    # This can happen for days the exchange was closed but yfinance still included.
    df.dropna(subset=ohlcv_cols, inplace=True)

    print(f"OK {len(df):,} trading days  ({df.index[0].date()} to {df.index[-1].date()})")
    return df


# ---------------------------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Phase 1 — Stock Data Collection")
    print(f"Run at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # Make sure the /data directory exists before we try to write into it.
    os.makedirs(DATA_DIR, exist_ok=True)
    # exist_ok=True → don't raise an error if the folder is already there.

    all_dataframes = []   # We'll collect each ticker's DataFrame here,
                          # then concatenate them into one big "master" file.

    for ticker in TICKERS:
        df = download_ticker(ticker, START_DATE, END_DATE)

        if df.empty:
            continue   # Skip this ticker if download failed; don't crash the whole run.

        # ── Save individual CSV ────────────────────────────────────────────
        csv_path = os.path.join(DATA_DIR, f"{ticker}.csv")
        df.to_csv(csv_path)
        # to_csv() writes the DataFrame to disk.
        # The index (dates) is included by default — that's what we want.
        # Each row = one trading day; each column = a price/volume field.
        print(f"    Saved -> {csv_path}")

        all_dataframes.append(df)

    # ── Save combined CSV ──────────────────────────────────────────────────
    if all_dataframes:
        combined = pd.concat(all_dataframes)
        # pd.concat stacks DataFrames vertically (row-wise).
        # Result: one big table with all tickers, each row tagged with "Ticker".

        combined_path = os.path.join(DATA_DIR, "all_tickers.csv")
        combined.to_csv(combined_path)
        print(f"\n  Combined file saved -> {combined_path}")
        print(f"  Total rows: {len(combined):,}  |  Columns: {list(combined.columns)}")

    # ── Quick data-quality report ──────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Data Quality Summary")
    print("=" * 60)
    for ticker in TICKERS:
        csv_path = os.path.join(DATA_DIR, f"{ticker}.csv")
        if not os.path.exists(csv_path):
            print(f"  {ticker}: FILE MISSING")
            continue

        df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
        # index_col=0  → use the first column (Date) as the row index.
        # parse_dates=True → convert date strings back into proper datetime objects.

        missing = df[["Open","High","Low","Close","Volume"]].isnull().sum().sum()
        print(
            f"  {ticker:5s} | rows: {len(df):,} | "
            f"missing values: {missing} | "
            f"date range: {df.index[0].date()} to {df.index[-1].date()}"
        )

    print("\nPhase 1 complete. Ready for Phase 2 — Feature Engineering & EDA.")


# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # This guard means: only run main() when this script is executed directly.
    # If another script does `import phase1_data_collection`, main() won't fire.
    main()

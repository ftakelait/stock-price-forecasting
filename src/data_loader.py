"""
data_loader.py

Handles downloading, cleaning, and saving stock market data for specific tickers
using Yahoo Finance (via yfinance). Designed for reproducible use inside notebooks.
"""

import os
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime

# ---------------------------------------
# Configuration
# ---------------------------------------
TICKERS = ["GOOGL", "META", "AAPL", "NVDA"]
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
CLEAN_DIR = os.path.join(DATA_DIR, "cleaned")

# ---------------------------------------
# Utilities
# ---------------------------------------
def ensure_directories():
    """Ensure data directories exist."""
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(CLEAN_DIR, exist_ok=True)


def download_stock_data(start="2021-10-30", end="2024-10-30", tickers=None):
    """
    Download daily OHLCV data from Yahoo Finance.
    """
    if tickers is None:
        tickers = TICKERS
    ensure_directories()

    for ticker in tickers:
        print(f"⬇️  Downloading {ticker}...")
        df = yf.download(ticker, start=start, end=end, progress=False)
        df.reset_index(inplace=True)
        raw_path = os.path.join(RAW_DIR, f"{ticker}_stock_data.csv")
        df.to_csv(raw_path, index=False)
        print(f"✅ Saved raw data to {raw_path}")


def remove_outliers_iqr(df, column="Close", threshold=1.5):
    """
    Remove outliers from a DataFrame column using the IQR rule.
    Returns the cleaned DataFrame.
    """
    q1, q3 = df[column].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower = q1 - threshold * iqr
    upper = q3 + threshold * iqr
    cleaned = df[(df[column] >= lower) & (df[column] <= upper)].copy()
    return cleaned


def clean_and_save(tickers=None):
    """
    Load each downloaded file, remove outliers, and save to 'cleaned' folder.
    """
    if tickers is None:
        tickers = TICKERS
    ensure_directories()

    for ticker in tickers:
        raw_path = os.path.join(RAW_DIR, f"{ticker}_stock_data.csv")
        if not os.path.exists(raw_path):
            print(f"⚠️ Raw data for {ticker} not found. Run download_stock_data() first.")
            continue

        df = pd.read_csv(raw_path)
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"])

        cleaned = remove_outliers_iqr(df, column="Close", threshold=1.5)
        cleaned_path = os.path.join(CLEAN_DIR, f"{ticker}_stock_cleaned.csv")
        cleaned.to_csv(cleaned_path, index=False)
        print(f"✨ Cleaned data saved → {cleaned_path}")


def load_cleaned(ticker):
    """Load cleaned CSV for a given ticker."""
    path = os.path.join(CLEAN_DIR, f"{ticker}_stock_cleaned.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No cleaned data found for {ticker}")
    return pd.read_csv(path, parse_dates=["Date"])


if __name__ == "__main__":
    # Optional: quick run from terminal
    download_stock_data()
    clean_and_save()

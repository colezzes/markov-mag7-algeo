"""
Get the daily adjusted close prices from Yahoo Finance and save them to
data/mag7_adjclose.csv. Run this once before run_experiment.py, since the
price data is not included in the repo.

    pip install yfinance
    python fetch_data.py
"""

from pathlib import Path

import yfinance as yf

TICKERS = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA"]
START, END = "2021-01-01", "2026-12-03"  # END is exclusive in yfinance

out = Path(__file__).parent / "data" / "mag7_adjclose.csv"
out.parent.mkdir(exist_ok=True)

# auto_adjust=True gives prices already corrected for splits and dividends
prices = yf.download(TICKERS, start=START, end=END, auto_adjust=True, progress=False)["Close"]
# rounded to 3 decimals because that is the precision of the file used in the paper;
# a few returns sit very close to the +/-0.5% cut points, so keep it the same
prices = prices[TICKERS].dropna().round(3)
prices.index.name = "date"
prices.to_csv(out)

print(f"saved {len(prices)} rows to {out}")

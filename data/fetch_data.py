import os
import argparse
from datetime import date

import pandas as pd
import yfinance as yf


def fetch_prices(tickers, start, end, interval="1d"):
    """Download adjusted close prices for `tickers` between start and end."""
    data = yf.download(
        tickers,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=True,
    )["Close"]
    return data


def main():
    parser = argparse.ArgumentParser(description="Fetch price data via yfinance")
    parser.add_argument("--start", default="2020-01-01", help="Start date (YYYY-MM-DD)")
    # Default end is today's date so the data set stays current instead of the
    # old hard-coded 2024-01-01 cutoff.
    parser.add_argument("--end", default=date.today().isoformat(), help="End date (YYYY-MM-DD)")
    parser.add_argument("--tickers", default="data/tickers.csv", help="Path to tickers CSV")
    parser.add_argument("--output", default="data/price_data.csv", help="Output CSV path")
    args = parser.parse_args()

    try:
        print("Script started")
        print("Working directory:", os.getcwd())

        if not os.path.exists(args.tickers):
            raise FileNotFoundError(f"{args.tickers} not found")

        tickers = (
            pd.read_csv(args.tickers, header=None)[0]
            .str.strip()
            .tolist()
        )
        print("Loaded tickers:", tickers)
        print(f"Fetching {args.start} -> {args.end}")

        data = fetch_prices(tickers, args.start, args.end)
        print("Downloaded data for:", data.columns.tolist())

        data.to_csv(args.output)
        print(f"✅ Data successfully fetched and saved to {args.output}")

    except Exception as e:
        print("❌ ERROR:", e)


if __name__ == "__main__":
    main()

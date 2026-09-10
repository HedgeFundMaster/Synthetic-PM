"""Download adjusted daily prices and reject incomplete downloads."""

import argparse
from datetime import date
from pathlib import Path
import sys

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.data_utils import DATA_DIR, save_csv, validate_prices


def read_tickers(path):
    entries = pd.read_csv(path, header=None)
    if entries.shape[1] != 1 or entries.empty or entries.iloc[:, 0].isna().any():
        raise ValueError("Tickers CSV must have one nonempty ticker per line, without a header")
    tickers = entries.iloc[:, 0].astype(str).str.strip().str.upper().tolist()
    if not all(tickers) or len(tickers) != len(set(tickers)):
        raise ValueError("Tickers must be nonempty and unique")
    return tickers


def fetch_prices(tickers, start, end, interval="1d", *, downloader=None):
    if isinstance(tickers, str):
        tickers = [tickers]
    tickers = [str(t).strip().upper() for t in tickers]
    if not tickers or not all(tickers) or len(tickers) != len(set(tickers)):
        raise ValueError("Supply unique, nonempty tickers")
    if pd.Timestamp(start) >= pd.Timestamp(end):
        raise ValueError("start must be earlier than end (end is exclusive)")
    if interval != "1d":
        raise ValueError("The analytics currently require daily prices (interval='1d')")
    if downloader is None:
        import yfinance as yf
        downloader = yf.download
    raw = downloader(tickers, start=start, end=end, interval=interval,
                     auto_adjust=True, group_by="column", progress=False)
    if raw is None or raw.empty or "Close" not in raw:
        raise ValueError("No adjusted close prices returned by the provider")
    prices = raw["Close"]
    if isinstance(prices, pd.Series):
        if len(tickers) != 1:
            raise ValueError("Provider returned a single series for multiple tickers")
        prices = prices.to_frame(tickers[0])
    missing = set(tickers) - set(prices.columns)
    if missing:
        raise ValueError(f"Download is missing requested tickers: {sorted(missing)}")
    prices = prices.loc[:, tickers].sort_index()
    prices.index.name = "Date"
    return validate_prices(prices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default=date.today().isoformat(), help="Exclusive end date")
    parser.add_argument("--tickers", default=DATA_DIR / "tickers.csv")
    parser.add_argument("--output", default=DATA_DIR / "price_data.csv")
    args = parser.parse_args()
    prices = fetch_prices(read_tickers(args.tickers), args.start, args.end)
    save_csv(prices, args.output)
    print(f"Saved {len(prices)} prices for {len(prices.columns)} tickers to {args.output}")


if __name__ == "__main__":
    main()

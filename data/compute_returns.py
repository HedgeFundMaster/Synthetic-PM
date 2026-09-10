"""Build matching simple/log returns without imputing missing prices."""

import argparse
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.data_utils import DATA_DIR, load_prices, save_csv, validate_prices


def compute_returns(prices):
    prices = validate_prices(prices)
    simple = prices.pct_change(fill_method=None).iloc[1:]
    return simple, np.log1p(simple)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", default=DATA_DIR / "price_data.csv")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    simple, logarithmic = compute_returns(load_prices(args.prices))
    save_csv(simple, args.output_dir / "simple_returns.csv")
    save_csv(logarithmic, args.output_dir / "log_returns.csv")
    print(f"Saved {len(simple)} return observations for {len(simple.columns)} tickers")


if __name__ == "__main__":
    main()

"""Create explicitly synthetic fixtures to try the pipeline without market-data access."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.data_utils import DATA_DIR, save_csv
from engine.regime_classifier import build_sample_macro_indicators


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "demo")
    args = parser.parse_args()
    price_path = args.output_dir / "price_data.csv"
    macro_path = args.output_dir / "macro_indicators.csv"
    if price_path.exists() or macro_path.exists():
        raise FileExistsError("Choose an empty demo directory; existing price/macro data is preserved")
    rng = np.random.default_rng(18)
    returns = rng.normal(.0005, .01, (799, 7))
    prices = pd.DataFrame(100 * np.vstack([np.ones(7), np.cumprod(1 + returns, axis=0)]),
                          index=pd.bdate_range("2020-01-01", periods=800),
                          columns=["AAPL", "MSFT", "META", "AVGO", "COP", "CLX", "SPY"])
    prices.index.name = "Date"
    save_csv(prices, price_path)
    save_csv(build_sample_macro_indicators(price_path), macro_path)
    (args.output_dir / "SYNTHETIC_DATA.txt").write_text(
        "All prices and macro observations in this directory are simulated test fixtures. "
        "Ticker labels do not represent actual security returns. No investment conclusions.\n")
    print(f"Created SYNTHETIC prices and macro data in {args.output_dir}")


if __name__ == "__main__":
    main()

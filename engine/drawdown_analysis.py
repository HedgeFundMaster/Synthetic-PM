"""Compute drawdown for the exact supplied portfolio, including its initial capital."""

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.analytics import drawdown_series
from engine.data_utils import DATA_DIR, load_weights, portfolio_returns, read_frame, save_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--returns", default=DATA_DIR / "simple_returns.csv")
    parser.add_argument("--weights", default=DATA_DIR / "optimized_weights.csv")
    parser.add_argument("--output", default=DATA_DIR / "portfolio_drawdown.csv")
    args = parser.parse_args()
    returns = portfolio_returns(read_frame(args.returns), load_weights(args.weights))
    drawdown = drawdown_series(returns)
    save_csv(drawdown, args.output)
    print(f"Max drawdown: {drawdown.min():.2%}")


if __name__ == "__main__":
    main()

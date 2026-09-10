"""Asset alpha/beta using a supplied, dated benchmark series."""

import argparse
from pathlib import Path
import sys

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.analytics import summarize_returns
from engine.data_utils import DATA_DIR, read_frame, save_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--returns", default=DATA_DIR / "simple_returns.csv")
    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument("--benchmark-returns")
    parser.add_argument("--risk-free-rate", type=float, default=0.0)
    parser.add_argument("--output", default=DATA_DIR / "asset_alpha_beta.csv")
    args = parser.parse_args()
    returns = read_frame(args.returns)
    source = read_frame(args.benchmark_returns) if args.benchmark_returns else returns
    if args.benchmark not in source:
        raise ValueError(f"Missing benchmark {args.benchmark}; supply --benchmark-returns")
    results = {}
    for ticker in returns:
        metrics = summarize_returns(returns[ticker], source[args.benchmark], args.risk_free_rate)
        results[ticker] = {"beta": metrics["Beta"], "alpha_daily": metrics["Daily Alpha"],
                           "alpha_annual": metrics["Annual Alpha"],
                           "observations": metrics["Benchmark Observations"]}
    report = pd.DataFrame.from_dict(results, orient="index")
    report.index.name = "Ticker"
    save_csv(report, args.output)
    print(report.to_string())


if __name__ == "__main__":
    main()

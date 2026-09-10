"""Stress the actual weighted portfolio with explicit daily shock assumptions."""

import argparse
from pathlib import Path
import sys

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.data_utils import DATA_DIR, load_weights, portfolio_returns, read_frame, save_csv
from engine.murphy_risk_model import simulate_murphy_risk, murphy_summary_stats, plot_murphy_simulations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--returns", default=DATA_DIR / "simple_returns.csv")
    parser.add_argument("--weights", default=DATA_DIR / "optimized_weights.csv")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--simulations", type=int, default=5000)
    parser.add_argument("--days", type=int, default=252)
    parser.add_argument("--shock-probability", type=float, default=0.02, help="Probability per trading day")
    parser.add_argument("--shock-magnitude", type=float, default=-0.20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    returns = portfolio_returns(read_frame(args.returns), load_weights(args.weights))
    paths = simulate_murphy_risk(returns, args.simulations, args.days,
                                 args.shock_probability, args.shock_magnitude, args.seed)
    stats = murphy_summary_stats(paths)
    save_csv(pd.Series(stats, name="Value"), args.output_dir / "murphy_summary.csv")
    save_csv(pd.Series(paths.attrs, name="Value"), args.output_dir / "murphy_assumptions.csv")
    plot_murphy_simulations(paths, save_path=args.output_dir / "murphy_simulations.png")
    print("STRESS SCENARIO, not a calibrated market forecast.")
    print(pd.Series(paths.attrs).to_string())
    print(pd.Series(stats).to_string())


if __name__ == "__main__":
    main()

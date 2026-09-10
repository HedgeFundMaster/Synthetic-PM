"""Historical portfolio replay. Use walk_forward for evaluation on unseen returns."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.analytics import drawdown_series, summarize_returns
from engine.data_utils import DATA_DIR, load_weights, portfolio_returns, read_frame, save_csv


def load_data(returns_path, weights_path, drawdown_path=None):
    returns = read_frame(returns_path, "returns")
    weights = load_weights(weights_path)
    computed = drawdown_series(portfolio_returns(returns, weights))
    if drawdown_path is not None:
        supplied = read_frame(drawdown_path, "drawdown").iloc[:, 0]
        if not supplied.index.equals(computed.index) or not np.allclose(supplied, computed):
            raise ValueError("Drawdown CSV does not match these weights and returns")
    return returns, weights, computed


def compute_metrics(rets, weights, drawdown=None, *, benchmark=None, risk_free_rate=0.0):
    port = portfolio_returns(rets, weights)
    actual = drawdown_series(port)
    if drawdown is not None and (not drawdown.index.equals(actual.index)
                                or not np.allclose(drawdown, actual)):
        raise ValueError("Drawdown does not match the supplied portfolio")
    if benchmark is None and "SPY" in rets.columns:
        benchmark = rets["SPY"]
    return summarize_returns(port, benchmark, risk_free_rate)


def save_metrics(metrics, output_path):
    save_csv(pd.Series(metrics, name="Value"), output_path)


def run_murphy(port_ret, output_dir=DATA_DIR):
    from engine.murphy_risk_model import simulate_murphy_risk, murphy_summary_stats, plot_murphy_simulations
    sims = simulate_murphy_risk(port_ret)
    output_dir = Path(output_dir)
    plot_murphy_simulations(sims, save_path=output_dir / "murphy_simulations.png")
    save_metrics(murphy_summary_stats(sims), output_dir / "murphy_summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--returns", default=DATA_DIR / "simple_returns.csv")
    parser.add_argument("--weights", default=DATA_DIR / "optimized_weights.csv")
    parser.add_argument("--drawdown", help="Optional drawdown CSV to verify, never a separate source of truth")
    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument("--benchmark-returns", help="Optional daily returns CSV containing the benchmark")
    parser.add_argument("--risk-free-rate", type=float, default=0.0)
    parser.add_argument("--output", default=DATA_DIR / "metrics_summary.csv")
    parser.add_argument("--murphy", action="store_true")
    args = parser.parse_args()
    returns, weights, drawdown = load_data(args.returns, args.weights, args.drawdown)
    benchmark_data = read_frame(args.benchmark_returns) if args.benchmark_returns else returns
    if args.benchmark not in benchmark_data:
        raise ValueError(f"Benchmark {args.benchmark} missing; supply --benchmark-returns")
    metrics = compute_metrics(returns, weights, drawdown,
                              benchmark=benchmark_data[args.benchmark], risk_free_rate=args.risk_free_rate)
    save_metrics(metrics, args.output)
    print("STATIC HISTORICAL REPLAY: constant daily weights, before costs; not an out-of-sample backtest.")
    print(pd.Series(metrics).to_string())
    if args.murphy:
        run_murphy(portfolio_returns(returns, weights), Path(args.output).parent)


if __name__ == "__main__":
    main()

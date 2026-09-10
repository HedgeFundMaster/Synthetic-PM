"""Run SPMM from any working directory. Stop immediately when any stage fails."""

import argparse
from datetime import date
from pathlib import Path
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from engine.data_utils import DATA_DIR, ROOT, load_prices
from engine.regime_classifier import validate_macro_history


def step(title, args):
    print(f"\n{title}", flush=True)
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--murphy", action="store_true")
    parser.add_argument("--overlay", action="store_true")
    parser.add_argument("--backtest", action="store_true")
    parser.add_argument("--all", action="store_true", help="Fetch, reports, overlay, walk-forward and stress")
    parser.add_argument("--demo-macro", action="store_true", help="Explicitly allow/create synthetic macro data")
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default=date.today().isoformat())
    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument("--lookback", type=int, default=252)
    parser.add_argument("--rebalance-every", type=int, default=21)
    parser.add_argument("--cost-bps", type=float, default=10)
    parser.add_argument("--risk-free-rate", type=float, default=0.0)
    parser.add_argument("--max-weight", type=float, default=0.20)
    parser.add_argument("--objective", choices=["max_sharpe", "min_volatility"], default="max_sharpe")
    args = parser.parse_args()
    directory = args.data_dir.resolve()
    prices = directory / "price_data.csv"
    returns = directory / "simple_returns.csv"
    weights = directory / "optimized_weights.csv"
    macro = directory / "macro_indicators.csv"
    overlay = args.overlay or args.all
    stress = args.murphy or args.all
    optimization = ["--max-weight", args.max_weight, "--risk-free-rate", args.risk_free_rate,
                    "--objective", args.objective]
    if args.fetch or args.all:
        step("Fetch adjusted prices", ["-m", "data.fetch_data", "--tickers", directory / "tickers.csv",
                                       "--output", prices, "--start", args.start, "--end", args.end])
    # Always recompute: an old returns CSV must never be paired with new prices.
    step("Compute returns", ["-m", "data.compute_returns", "--prices", prices, "--output-dir", directory])
    if args.benchmark not in load_prices(prices):
        raise ValueError(f"Include benchmark {args.benchmark} in price_data.csv")
    if overlay:
        if not macro.exists() and not args.demo_macro:
            raise FileNotFoundError("Supply macro_indicators.csv, or explicitly use --demo-macro")
        if not macro.exists():
            step("Create demo macro data", ["-m", "engine.regime_classifier", "--bootstrap",
                                            "--prices", prices, "--macro", macro,
                                            "--output", directory / "regime_labels.csv"])
        validate_macro_history(pd.read_csv(macro, index_col=0, parse_dates=True),
                               allow_synthetic=args.demo_macro)
    step("Fit portfolio weights", ["-m", "engine.optimize_portfolio", "--prices", prices,
                                  "--output", weights, "--benchmark", args.benchmark, *optimization])
    portfolios = [("base", weights)]
    if overlay:
        step("Classify macro regimes", ["-m", "engine.regime_classifier", "--macro", macro,
                                        "--output", directory / "regime_labels.csv"])
        overlay_weights = directory / "overlay_weights.csv"
        as_of = min(load_prices(prices).index[-1], pd.Timestamp.now().normalize()).date().isoformat()
        step("Apply latest known overlay", ["-m", "engine.macro_overlay", "--weights", weights,
                                            "--macro", macro, "--output", overlay_weights,
                                            "--as-of", as_of, "--max-weight", args.max_weight])
        portfolios.append(("overlay", overlay_weights))
    for name, weight_path in portfolios:
        prefix = "" if name == "base" else "overlay_"
        step(f"{name}: historical drawdown", ["-m", "engine.drawdown_analysis", "--returns", returns,
                                             "--weights", weight_path,
                                             "--output", directory / f"{prefix}portfolio_drawdown.csv"])
        step(f"{name}: static historical replay", ["-m", "engine.metrics_report", "--returns", returns,
                                                   "--weights", weight_path,
                                                   "--benchmark", args.benchmark,
                                                   "--risk-free-rate", args.risk_free_rate,
                                                   "--output", directory / f"{prefix}metrics_summary.csv"])
        if stress:
            step(f"{name}: weighted stress scenario", ["-m", "engine.murphy_report", "--returns", returns,
                                                       "--weights", weight_path,
                                                       "--output-dir", directory / f"{name}_stress"])
    if args.backtest or args.all:
        command = ["-m", "engine.walk_forward", "--prices", prices, "--output-dir", directory,
                   "--benchmark", args.benchmark, "--lookback", args.lookback,
                   "--rebalance-every", args.rebalance_every, "--cost-bps", args.cost_bps, *optimization]
        if overlay:
            command += ["--macro", macro]
        if args.demo_macro:
            command.append("--demo-macro")
        step("Walk-forward comparison", command)
    print("\nPipeline complete.")
    if overlay and args.demo_macro:
        print("Demo macro inputs were allowed. Check Source before interpreting any output.")


if __name__ == "__main__":
    main()

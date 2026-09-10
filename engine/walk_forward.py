"""Evaluate rolling fits on later returns with an execution lag and trading costs."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.analytics import summarize_returns
from engine.data_utils import DATA_DIR, load_prices, save_csv, validate_prices, validate_weights
from engine.macro_overlay import apply_overlay
from engine.optimize_portfolio import optimize_portfolio
from engine.regime_classifier import classify_frame, validate_macro_history


@dataclass
class WalkForwardResult:
    returns: pd.DataFrame
    weights: pd.DataFrame
    costs: pd.DataFrame
    summary: pd.DataFrame
    assumptions: dict


def walk_forward(prices, *, lookback=252, rebalance_every=21, benchmark="SPY",
                 cost_bps=10.0, max_weight=0.20, risk_free_rate=0.0,
                 objective="max_sharpe", macro=None, allow_synthetic=False,
                 optimizer=optimize_portfolio):
    """Fit through close t, execute at close t+1, first earn return t+1 to t+2.

    Hold shares between rebalances so weights drift. Charge cost_bps per unit
    of gross risky-asset notional bought/sold, including the initial purchase.
    The benchmark is buy-and-hold without transaction costs. No final liquidation.
    """
    prices = validate_prices(prices)
    for name, value, minimum in [("lookback", lookback, 2), ("rebalance_every", rebalance_every, 1)]:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if not np.isfinite(cost_bps) or not 0 <= cost_bps < 5000:
        raise ValueError("cost_bps must be finite and in [0, 5000)")
    if benchmark not in prices:
        raise ValueError(f"Missing benchmark: {benchmark}")
    assets = prices.columns.drop(benchmark)
    if not 0 < max_weight <= 1 or len(assets) * max_weight < 1 - 1e-12:
        raise ValueError("Too few investable assets for the weight cap (benchmark excluded)")
    start = lookback + 2
    if len(prices) - start < 2:
        raise ValueError("Need lookback + 4 prices for a fit, execution lag and at least two test returns")
    labels = availability = None
    synthetic = False
    if macro is not None:
        availability = validate_macro_history(macro, allow_synthetic=allow_synthetic)
        labels = classify_frame(macro)
        synthetic = macro["Source"].astype(str).str.strip().str.lower().eq("synthetic").any()
    daily = prices.pct_change(fill_method=None)
    names = ["Base", "EqualWeight"] + (["Overlay"] if macro is not None else [])
    holdings = {name: pd.Series(0.0, index=assets) for name in names}
    rows, cost_rows, decisions = [], [], []
    for position in range(start, len(prices)):
        date = prices.index[position]
        costs = {name: 0.0 for name in names}
        turnovers = {name: 0.0 for name in names}
        if (position - start) % rebalance_every == 0:
            history = prices.iloc[position - lookback - 2:position - 1].loc[:, assets]
            signal_date = history.index[-1]
            base = optimizer(history, max_weight=max_weight,
                             risk_free_rate=risk_free_rate, objective=objective)
            base = validate_weights(base.reindex(assets), max_weight=max_weight)
            targets = {"Base": base, "EqualWeight": pd.Series(1 / len(assets), index=assets)}
            regime = "None"
            if macro is not None:
                known = labels.loc[availability <= signal_date]
                if known.empty:
                    raise ValueError(f"No macro data available by signal date {signal_date.date()}")
                regime = known.iloc[-1]
                targets["Overlay"] = apply_overlay(base, regime, max_weight)
            for name, target in targets.items():
                turnovers[name] = float((target - holdings[name]).abs().sum())
                costs[name] = turnovers[name] * cost_bps / 10000
                holdings[name] = target
                for ticker, weight in target.items():
                    decisions.append({"SignalDate": signal_date, "ExecutionDate": prices.index[position - 1],
                                      "FirstReturnDate": date, "Portfolio": name, "Ticker": ticker,
                                      "weight": weight, "Regime": regime if name == "Overlay" else "None"})
        row = {"Date": date, "Benchmark": float(daily.loc[date, benchmark])}
        cost_row = {"Date": date}
        for name in names:
            weights = holdings[name]
            asset_returns = daily.loc[date, assets]
            gross_return = float(weights @ asset_returns)
            row[name] = (1 - costs[name]) * (1 + gross_return) - 1
            holdings[name] = weights * (1 + asset_returns) / (1 + gross_return)
            cost_row[f"{name} Turnover"] = turnovers[name]
            cost_row[f"{name} Cost Fraction"] = costs[name]
        rows.append(row)
        cost_rows.append(cost_row)
    returns = pd.DataFrame(rows).set_index("Date")
    costs = pd.DataFrame(cost_rows).set_index("Date")
    summary = pd.DataFrame({name: summarize_returns(returns[name], returns["Benchmark"], risk_free_rate)
                            for name in returns})
    assumptions = {
        "evaluation": "synthetic demonstration" if synthetic else "walk-forward research",
        "lookback_return_observations": lookback,
        "rebalance_every_trading_days": rebalance_every,
        "signal_timing": "fit through close t; execute close t+1; first return close t+1 to t+2",
        "cost_bps_per_gross_notional": cost_bps,
        "initial_entry_cost": True,
        "final_liquidation_cost": False,
        "benchmark": benchmark,
        "benchmark_costs": 0,
        "annual_risk_free_rate": risk_free_rate,
        "objective": objective,
        "maximum_target_weight": max_weight,
        "between_rebalances": "hold shares; weights can drift beyond target cap",
        "test_start": str(returns.index[0].date()),
        "test_end": str(returns.index[-1].date()),
        "macro_source_verification": "caller must verify release dates and historical vintages",
        "universe": list(assets),
        "universe_limitation": "fixed supplied universe; delisted securities and survivorship not reconstructed",
    }
    return WalkForwardResult(returns, pd.DataFrame(decisions), costs, summary, assumptions)


def save_result(result, output_dir):
    output_dir = Path(output_dir)
    save_csv(result.returns, output_dir / "walk_forward_returns.csv")
    save_csv(result.weights, output_dir / "walk_forward_weights.csv", index=False)
    save_csv(result.costs, output_dir / "walk_forward_costs.csv")
    save_csv(result.summary, output_dir / "walk_forward_summary.csv")
    (output_dir / "walk_forward_assumptions.json").write_text(json.dumps(result.assumptions, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", default=DATA_DIR / "price_data.csv")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument("--lookback", type=int, default=252)
    parser.add_argument("--rebalance-every", type=int, default=21)
    parser.add_argument("--cost-bps", type=float, default=10)
    parser.add_argument("--max-weight", type=float, default=0.20)
    parser.add_argument("--risk-free-rate", type=float, default=0.0)
    parser.add_argument("--objective", choices=["max_sharpe", "min_volatility"], default="max_sharpe")
    parser.add_argument("--macro", help="Optional macro CSV with AvailableAt and Source")
    parser.add_argument("--demo-macro", action="store_true", help="Allow explicitly synthetic macro inputs")
    args = parser.parse_args()
    macro = pd.read_csv(args.macro, index_col=0, parse_dates=True) if args.macro else None
    result = walk_forward(load_prices(args.prices), lookback=args.lookback,
                          rebalance_every=args.rebalance_every, benchmark=args.benchmark,
                          cost_bps=args.cost_bps, max_weight=args.max_weight,
                          risk_free_rate=args.risk_free_rate, objective=args.objective,
                          macro=macro, allow_synthetic=args.demo_macro)
    save_result(result, args.output_dir)
    print(result.assumptions["evaluation"].upper())
    print(result.summary.to_string())


if __name__ == "__main__":
    main()

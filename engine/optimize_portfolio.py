"""Long-only mean/variance optimization with explicit feasibility checks."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.analytics import daily_risk_free
from engine.data_utils import DATA_DIR, capped_weights, load_prices, save_csv, validate_prices


def solve_weights(mean_returns, covariance, *, max_weight=0.20, risk_free_rate=0.0,
                  objective="max_sharpe"):
    """Solve the positive-excess tangency portfolio or explicit minimum variance.

    Inputs are DAILY arithmetic moments. For max Sharpe, set e'y=1 and
    minimize y'Sy with y>=0 and y_i<=cap*sum(y); recover w=y/sum(y).
    This convex transformation avoids adding an unscaled L2 objective to a
    transformed max-Sharpe problem. SLSQP uses exact objective/constraint gradients.
    """
    mean = pd.to_numeric(mean_returns, errors="raise").astype(float)
    n = len(mean)
    if (n == 0 or not mean.index.is_unique or not np.isfinite(mean).all()
            or not np.isfinite(max_weight) or not 0 < max_weight <= 1
            or n * max_weight < 1 - 1e-12):
        raise ValueError("Invalid moments or too few assets for the weight cap")
    if objective not in {"max_sharpe", "min_volatility"}:
        raise ValueError("objective must be max_sharpe or min_volatility")
    if not covariance.index.equals(mean.index) or not covariance.columns.equals(mean.index):
        raise ValueError("Covariance labels must match expected returns in order")
    cov = covariance.to_numpy(dtype=float)
    if (not np.isfinite(cov).all() or not np.allclose(cov, cov.T)
            or np.linalg.eigvalsh(cov).min() < -1e-12):
        raise ValueError("Covariance must be finite, symmetric and positive semidefinite")
    scale = np.diag(cov).max()
    if scale <= 1e-20:
        raise ValueError("Cannot optimize a portfolio with zero estimated variance")
    scaled_cov = cov / scale
    if objective == "max_sharpe":
        excess = mean.to_numpy() - daily_risk_free(risk_free_rate)
        # Highest-return feasible portfolio also provides a feasible starting point.
        best = np.zeros(n)
        remaining = 1.0
        for i in np.argsort(-excess):
            best[i] = min(remaining, max_weight)
            remaining -= best[i]
        if excess @ best <= 1e-12:
            raise ValueError("No feasible positive-excess portfolio; choose min_volatility explicitly")
        excess = excess / np.max(np.abs(excess))
        start = best / (excess @ best)
        cap_matrix = max_weight * np.ones((n, n)) - np.eye(n)
        constraints = [
            {"type": "eq", "fun": lambda y: excess @ y - 1, "jac": lambda y: excess},
            {"type": "ineq", "fun": lambda y: cap_matrix @ y, "jac": lambda y: cap_matrix},
        ]
        bounds = [(0, None)] * n
    else:
        daily_risk_free(risk_free_rate)
        start = np.full(n, 1 / n)
        constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1,
                        "jac": lambda w: np.ones(n)}]
        bounds = [(0, max_weight)] * n
    solution = minimize(lambda w: w @ scaled_cov @ w, start,
                        jac=lambda w: 2 * scaled_cov @ w,
                        method="SLSQP", bounds=bounds, constraints=constraints,
                        options={"ftol": 1e-12, "maxiter": 2000})
    if not solution.success or not np.isfinite(solution.x).all():
        raise RuntimeError(f"Portfolio optimizer failed: {solution.message}")
    for constraint in constraints:
        residual = np.asarray(constraint["fun"](solution.x))
        if (constraint["type"] == "eq" and np.abs(residual).max() > 1e-7
                or constraint["type"] == "ineq" and residual.min() < -1e-7):
            raise RuntimeError("Optimizer returned an infeasible solution")
    raw = pd.Series(np.maximum(solution.x, 0), index=mean.index)
    raw /= raw.sum()
    weights = capped_weights(raw, max_weight)
    if (weights - raw).abs().max() > 1e-6:
        raise RuntimeError("Optimizer requires a material correction to meet its constraints")
    if weights.to_numpy() @ cov @ weights.to_numpy() <= 1e-20:
        raise ValueError("Optimized variance is zero; Sharpe is undefined")
    weights.index.name = "Ticker"
    return weights


def optimize_portfolio(prices, *, max_weight=0.20, risk_free_rate=0.0, objective="max_sharpe"):
    prices = validate_prices(prices)
    returns = prices.pct_change(fill_method=None).iloc[1:]
    if len(returns) < 2:
        raise ValueError("Need at least three price observations for covariance estimation")
    return solve_weights(returns.mean(), returns.cov(), max_weight=max_weight,
                         risk_free_rate=risk_free_rate, objective=objective)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", default=DATA_DIR / "price_data.csv")
    parser.add_argument("--benchmark", default="SPY", help="Exclude this comparison asset from optimization")
    parser.add_argument("--output", default=DATA_DIR / "optimized_weights.csv")
    parser.add_argument("--max-weight", type=float, default=0.20)
    parser.add_argument("--risk-free-rate", type=float, default=0.0)
    parser.add_argument("--objective", choices=["max_sharpe", "min_volatility"], default="max_sharpe")
    args = parser.parse_args()
    prices = load_prices(args.prices).drop(columns=[args.benchmark], errors="ignore")
    weights = optimize_portfolio(prices, max_weight=args.max_weight,
                                 risk_free_rate=args.risk_free_rate, objective=args.objective)
    save_csv(weights, args.output)
    print(weights.to_string(float_format=lambda x: f"{x:.2%}"))
    print("Weights fitted to the supplied history. Historical replay is in-sample, before costs.")


if __name__ == "__main__":
    main()

"""Performance definitions shared by historical reports and forward tests."""

import numpy as np
import pandas as pd

from engine.data_utils import validate_frame

TRADING_DAYS = 252


def daily_risk_free(rate):
    if not np.isfinite(rate) or rate <= -1:
        raise ValueError("Annual risk-free rate must be finite and greater than -100%")
    return (1 + rate) ** (1 / TRADING_DAYS) - 1


def valid_returns(series):
    series = validate_frame(series.to_frame("return"), "returns").iloc[:, 0]
    if (series < -1).any():
        raise ValueError("Simple returns cannot be below -100%")
    return series


def drawdown_series(returns):
    returns = valid_returns(returns)
    wealth = (1 + returns).cumprod()
    # Initial capital is a high-water mark even if day one loses money.
    peaks = wealth.cummax().clip(lower=1.0)
    return (wealth / peaks - 1).rename("Drawdown")


def summarize_returns(returns, benchmark=None, risk_free_rate=0.0):
    returns = valid_returns(returns)
    rf = daily_risk_free(risk_free_rate)
    volatility = returns.std(ddof=1) * np.sqrt(TRADING_DAYS)
    result = {
        "Observations": len(returns),
        "Total Return": (1 + returns).prod() - 1,
        "Annualized Return": (1 + returns).prod() ** (TRADING_DAYS / len(returns)) - 1,
        "Annualized Volatility": volatility,
        "Sharpe Ratio": ((returns.mean() - rf) * TRADING_DAYS / volatility
                         if volatility > 1e-14 else np.nan),
        "Beta": np.nan,
        "Daily Alpha": np.nan,
        "Annual Alpha": np.nan,
        "Benchmark Observations": 0,
        "Max Drawdown": drawdown_series(returns).min(),
    }
    if benchmark is not None:
        benchmark = valid_returns(benchmark)
        paired = pd.concat([returns.rename("portfolio"), benchmark.rename("benchmark")],
                           axis=1, join="inner")
        if len(paired) < 2:
            raise ValueError("Need at least two overlapping benchmark observations")
        result["Benchmark Observations"] = len(paired)
        variance = paired["benchmark"].var(ddof=1)
        if variance > 1e-20:
            beta = paired["portfolio"].cov(paired["benchmark"]) / variance
            alpha = (paired["portfolio"].mean() - rf) - beta * (paired["benchmark"].mean() - rf)
            result.update({"Beta": beta, "Daily Alpha": alpha, "Annual Alpha": alpha * TRADING_DAYS})
    return result

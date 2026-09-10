"""Shared input contracts. Invalid data must stop a run, not change its portfolio."""

import csv
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def validate_frame(frame, name="data", *, min_rows=2):
    if not isinstance(frame, pd.DataFrame) or frame.empty or len(frame) < min_rows:
        raise ValueError(f"{name} needs at least {min_rows} observations and one column")
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.hasnans:
        raise ValueError(f"{name} must have valid dates")
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError(f"{name} dates must be unique and sorted oldest first")
    if not frame.columns.is_unique or any(not str(c).strip() for c in frame.columns):
        raise ValueError(f"{name} column names must be nonempty and unique")
    values = frame.apply(pd.to_numeric, errors="raise").astype(float)
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError(f"{name} contains missing or non-finite values; repair the source data")
    return values


def read_frame(path, name="data", *, min_rows=2):
    # pandas mangles duplicate CSV headers, which would otherwise hide bad tickers.
    with open(path, newline="", encoding="utf-8-sig") as source:
        header = next(csv.reader(source), [])
    if len(header) < 2 or len(header[1:]) != len(set(header[1:])):
        raise ValueError(f"{name} must have a date column and unique value columns")
    return validate_frame(
        pd.read_csv(path, index_col=0, parse_dates=True), name, min_rows=min_rows
    )


def validate_prices(prices):
    prices = validate_frame(prices, "prices")
    if (prices <= 0).any().any():
        raise ValueError("Adjusted prices must be strictly positive")
    return prices


def load_prices(path):
    return validate_prices(read_frame(path, "prices"))


def validate_weights(weights, *, max_weight=None):
    if not isinstance(weights, pd.Series) or weights.empty or not weights.index.is_unique:
        raise ValueError("Weights must be a nonempty Series with unique tickers")
    if weights.index.hasnans or any(not str(t).strip() for t in weights.index):
        raise ValueError("Weights must have nonempty tickers")
    weights = pd.to_numeric(weights, errors="raise").astype(float)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Weights must be finite and nonnegative")
    if not np.isclose(weights.sum(), 1.0, rtol=0, atol=1e-6):
        raise ValueError(f"Weights must sum to 1, got {weights.sum():.10f}")
    if max_weight is not None and (weights > max_weight + 1e-8).any():
        raise ValueError("Weights exceed the per-asset cap")
    return weights


def load_weights(path):
    # Accept the original pandas Series CSV header (',0') and 'Ticker,weight'.
    frame = pd.read_csv(path, index_col=0)
    if frame.shape[1] != 1:
        raise ValueError("Weights CSV must contain a ticker column and one weight column")
    return validate_weights(frame.iloc[:, 0])


def capped_weights(values, max_weight=0.20):
    """Proportional allocation with exact cap redistribution; preserve zero positions."""
    values = pd.to_numeric(values, errors="raise").astype(float)
    if values.empty or not values.index.is_unique or not np.isfinite(values).all():
        raise ValueError("Allocation inputs must be finite, nonempty and unique")
    if (values < 0).any() or values.sum() <= 0:
        raise ValueError("Allocation inputs must be nonnegative with a positive total")
    if not np.isfinite(max_weight) or not 0 < max_weight <= 1:
        raise ValueError("max_weight must be in (0, 1]")
    active = values > 0
    if active.sum() * max_weight < 1 - 1e-12:
        raise ValueError("Too few positive positions to satisfy the weight cap")
    result = pd.Series(0.0, index=values.index, name="weight")
    remaining = 1.0
    while active.any():
        proposed = values[active] / values[active].sum() * remaining
        capped = proposed > max_weight
        if not capped.any():
            result.loc[proposed.index] = proposed
            break
        fixed = proposed.index[capped]
        result.loc[fixed] = max_weight
        active.loc[fixed] = False
        remaining = 1.0 - result.sum()
    return validate_weights(result, max_weight=max_weight)


def portfolio_returns(returns, weights):
    weights = validate_weights(weights)
    held = weights[weights > 0]
    missing = held.index.difference(returns.columns)
    if len(missing):
        raise ValueError(f"Missing return data for held tickers: {list(missing)}")
    aligned = validate_frame(returns.loc[:, held.index], "held-asset returns")
    if (aligned < -1).any().any():
        raise ValueError("Simple asset returns cannot be below -100%")
    return aligned.dot(held).rename("Portfolio")


def save_csv(data, path, **kwargs):
    """Replace an output only after a complete write."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        data.to_csv(temporary, **kwargs)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)

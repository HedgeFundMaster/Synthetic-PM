"""Reproducible stress scenarios. Parameters are assumptions, not tail forecasts."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.analytics import valid_returns
from engine.data_utils import DATA_DIR


def simulate_murphy_risk(portfolio_returns, n_simulations=5000, n_days=252,
                         shock_probability=0.02, shock_magnitude=-0.20, seed=42):
    """Return day 0 plus n_days returns, with independent additive daily shocks.

    The default 2% probability is PER DAY: 5.04 expected shocks in 252 days,
    about 99.4% chance of at least one. It is a severe stress scenario.
    Gaussian simple returns are floored at -100%, so wealth cannot go negative.
    """
    returns = valid_returns(portfolio_returns)
    for name, value in [("n_days", n_days), ("n_simulations", n_simulations)]:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if not np.isfinite(shock_probability) or not 0 <= shock_probability <= 1:
        raise ValueError("shock_probability must be in [0, 1]")
    if not np.isfinite(shock_magnitude) or not -1 <= shock_magnitude <= 0:
        raise ValueError("shock_magnitude must be in [-1, 0]")
    rng = np.random.default_rng(seed)
    simulated = rng.normal(returns.mean(), returns.std(ddof=1), (n_days, n_simulations))
    shocks = rng.random(simulated.shape) < shock_probability
    simulated = np.maximum(simulated + shocks * shock_magnitude, -1)
    wealth = np.vstack([np.ones(n_simulations), np.cumprod(1 + simulated, axis=0)])
    paths = pd.DataFrame(wealth, index=pd.RangeIndex(n_days + 1, name="Day"))
    paths.attrs.update({"shock_probability_per_day": shock_probability,
                        "shock_magnitude": shock_magnitude, "seed": seed,
                        "expected_shocks_per_path": n_days * shock_probability,
                        "probability_at_least_one_shock": 1 - (1 - shock_probability) ** n_days})
    return paths


def murphy_summary_stats(simulated_paths):
    if (simulated_paths.empty or len(simulated_paths) < 2
            or not np.isfinite(simulated_paths.to_numpy()).all()
            or (simulated_paths < 0).any().any()
            or not np.allclose(simulated_paths.iloc[0], 1)):
        raise ValueError("Paths must start at 1 and contain finite, nonnegative wealth")
    terminal = simulated_paths.iloc[-1]
    returns = terminal - 1
    cutoff = returns.quantile(0.05)
    drawdowns = 1 - simulated_paths / simulated_paths.cummax()
    return {
        "Expected Terminal Value": terminal.mean(),
        "Expected Terminal Return": returns.mean(),
        "5th Percentile Terminal Value": terminal.quantile(0.05),
        "95% VaR (loss)": -cutoff,
        "95% Expected Shortfall (loss)": -returns[returns <= cutoff].mean(),
        "Worst Drawdown": drawdowns.max().max(),
        "Mean Maximum Drawdown": drawdowns.max().mean(),
        "Probability of Terminal Loss": (returns < 0).mean(),
    }


def plot_murphy_simulations(simulated_paths, n_show=100, figsize=(12, 6),
                            save_path=DATA_DIR / "murphy_simulations.png", show=False):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(simulated_paths.iloc[:, :n_show], alpha=0.1, color="#2062a0")
    ax.set(title=f"Stress scenarios: {simulated_paths.shape[1]:,} paths",
           xlabel="Trading days", ylabel="Wealth / initial capital")
    ax.axhline(1, color="#333333", linewidth=0.7)
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

#!/usr/bin/env python3
# engine/macro_overlay.py
"""
Macro Overlay  —  SPMM Level 2 (scaffold)
=========================================

Takes the base max-Sharpe weights from `optimize_portfolio.py` and tilts them
according to the current historical regime (from `regime_classifier.py`).

The thesis: markets are efficient at processing data but inefficient at
*interpreting history*. When the macro environment rhymes with a known regime,
we lean the book toward the categories that historically did well in it and
away from those that historically suffered.

Design
------
1. Each ticker is assigned a coarse CATEGORY (tech / defensive / energy /
   financial / industrial). See TICKER_CATEGORY below.
2. Each regime has a set of category MULTIPLIERS (REGIME_TILTS). >1 overweights,
   <1 underweights.
3. `apply_overlay` multiplies base weights by their category multiplier,
   re-applies the long-only + max-weight cap, and renormalizes to sum to 1.

This is a transparent, fully rules-based first draft — easy to inspect and
argue with, which is the point at this stage.

TODO (Level 2 research):
    * Replace the hand-mapped TICKER_CATEGORY with a real sector/factor
      classification (GICS sector, or factor loadings from performance_metrics).
    * Calibrate REGIME_TILTS against historical regime returns instead of priors.
    * Tilt at the factor level (momentum/value/quality) rather than sector.
"""

import argparse

import numpy as np
import pandas as pd

from regime_classifier import Regime, latest_regime


# ---------------------------------------------------------------------------
# Ticker -> coarse category map (first-draft; refine with real GICS sectors)
# ---------------------------------------------------------------------------
TICKER_CATEGORY = {
    "AAPL": "tech",
    "MSFT": "tech",
    "META": "tech",
    "AVGO": "tech",
    "PANW": "tech",
    "MU": "tech",
    "MSCI": "financial",
    "BX": "financial",
    "UNP": "industrial",
    "COP": "energy",
    "PSX": "energy",
    "LMT": "industrial",
    "ROST": "consumer",
    "CLX": "defensive",
}

CATEGORIES = sorted(set(TICKER_CATEGORY.values()))


# ---------------------------------------------------------------------------
# Regime -> category multipliers. 1.0 == neutral. Tune these.
# ---------------------------------------------------------------------------
REGIME_TILTS = {
    Regime.STAGFLATION: {  # real assets win, long-duration growth hurts
        "energy": 1.6, "defensive": 1.3, "industrial": 1.1,
        "tech": 0.6, "financial": 0.9, "consumer": 0.8,
    },
    Regime.CRISIS: {       # flight to quality / defensives
        "defensive": 1.6, "tech": 0.7, "energy": 0.8,
        "financial": 0.6, "industrial": 0.8, "consumer": 0.9,
    },
    Regime.TECH_BUBBLE: {  # ride momentum but trim the most stretched growth
        "tech": 0.85, "financial": 1.1, "defensive": 1.1,
        "energy": 1.0, "industrial": 1.0, "consumer": 1.0,
    },
    Regime.GOLDILOCKS: {   # risk-on, growth leadership
        "tech": 1.25, "consumer": 1.1, "financial": 1.1,
        "defensive": 0.85, "energy": 0.95, "industrial": 1.0,
    },
    Regime.REFLATION: {    # cyclicals and energy lead
        "energy": 1.4, "financial": 1.3, "industrial": 1.2,
        "tech": 0.9, "defensive": 0.8, "consumer": 1.0,
    },
    Regime.NEUTRAL: {c: 1.0 for c in CATEGORIES},
}


def apply_overlay(
    base_weights: pd.Series,
    regime: str,
    max_weight: float = 0.20,
) -> pd.Series:
    """
    Tilt `base_weights` for the given regime and return renormalized weights.

    Steps: multiply by category tilt -> cap at max_weight -> renormalize to 1.
    The cap then renormalize is iterated a few times so the final vector both
    sums to 1 and respects the cap (mirrors the optimizer's constraints).
    """
    tilts = REGIME_TILTS.get(regime, REGIME_TILTS[Regime.NEUTRAL])

    mult = base_weights.index.map(
        lambda tk: tilts.get(TICKER_CATEGORY.get(tk, ""), 1.0)
    )
    w = base_weights * pd.Series(mult, index=base_weights.index)
    w = w.clip(lower=0.0)

    # Iteratively enforce sum==1 and the per-name cap.
    for _ in range(10):
        w = w / w.sum()
        if (w <= max_weight + 1e-9).all():
            break
        w = w.clip(upper=max_weight)
    return w.round(5)


def main():
    parser = argparse.ArgumentParser(description="Apply regime overlay to weights")
    parser.add_argument("--weights", default="data/optimized_weights.csv",
                        help="Base optimizer weights CSV")
    parser.add_argument("--macro", default="data/macro_indicators.csv",
                        help="Macro indicators CSV (for current regime)")
    parser.add_argument("--regime", default=None,
                        help="Force a regime instead of reading macro (e.g. Crisis)")
    parser.add_argument("--output", default="data/overlay_weights.csv",
                        help="Output CSV for tilted weights")
    args = parser.parse_args()

    base = pd.read_csv(args.weights, index_col=0).iloc[:, 0].dropna()

    if args.regime:
        regime = args.regime
    else:
        macro = pd.read_csv(args.macro, index_col=0, parse_dates=True)
        regime = latest_regime(macro)

    tilted = apply_overlay(base, regime)

    comparison = pd.DataFrame({"base": base, "overlay": tilted}).fillna(0.0)
    comparison["delta"] = comparison["overlay"] - comparison["base"]
    comparison = comparison.sort_values("delta", ascending=False)

    print(f"Active regime: {regime}")
    print("\nWeight changes (base -> overlay):")
    for tk, row in comparison.iterrows():
        if abs(row["delta"]) > 1e-4:
            cat = TICKER_CATEGORY.get(tk, "?")
            print(f"  {tk:<6} [{cat:<10}] {row['base']:.2%} -> {row['overlay']:.2%} "
                  f"({row['delta']:+.2%})")

    tilted.to_csv(args.output, header=["weight"])
    print(f"\n✅ Saved overlay weights to {args.output}")


if __name__ == "__main__":
    main()

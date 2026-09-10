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
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from engine.regime_classifier import Regime, REGIMES, latest_regime
from engine.data_utils import DATA_DIR, capped_weights, load_weights, save_csv, validate_weights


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
    """Tilt by category and redistribute capped excess without losing portfolio mass."""
    base_weights = validate_weights(base_weights, max_weight=max_weight)
    if regime not in REGIME_TILTS:
        raise ValueError(f"Unknown regime: {regime}")
    tilts = REGIME_TILTS[regime]
    multipliers = pd.Series(
        [tilts.get(TICKER_CATEGORY.get(ticker, ""), 1.0) for ticker in base_weights.index],
        index=base_weights.index,
    )
    return capped_weights(base_weights * multipliers, max_weight)


def main():
    parser = argparse.ArgumentParser(description="Apply regime overlay to weights")
    parser.add_argument("--weights", default=DATA_DIR / "optimized_weights.csv",
                        help="Base optimizer weights CSV")
    parser.add_argument("--macro", default=DATA_DIR / "macro_indicators.csv",
                        help="Macro indicators CSV (for current regime)")
    parser.add_argument("--regime", default=None, choices=REGIMES,
                        help="Force a regime instead of reading macro (e.g. Crisis)")
    parser.add_argument("--output", default=DATA_DIR / "overlay_weights.csv",
                        help="Output CSV for tilted weights")
    parser.add_argument("--max-weight", type=float, default=0.20)
    parser.add_argument("--as-of", default=None)
    args = parser.parse_args()

    base = load_weights(args.weights)

    if args.regime:
        regime = args.regime
    else:
        macro = pd.read_csv(args.macro, index_col=0, parse_dates=True)
        regime = latest_regime(macro, as_of=args.as_of)

    tilted = apply_overlay(base, regime, args.max_weight)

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

    save_csv(tilted, args.output, header=["weight"])
    print(f"\n✅ Saved overlay weights to {args.output}")


if __name__ == "__main__":
    main()

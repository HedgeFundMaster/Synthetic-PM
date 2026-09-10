#!/usr/bin/env python3
# engine/regime_classifier.py
"""
Historical Regime Classifier  —  SPMM Level 2 (scaffold)
========================================================

Tags each date with a historical *regime archetype* from a small set of
macro indicators. This is the "historian's lens" layer of the Synthetic PM
Model: rather than treating markets as purely stochastic, we classify the
current environment by analogy to recognizable historical regimes, then let
`macro_overlay.py` tilt the portfolio accordingly.

This is intentionally a RULES-BASED scaffold. The rules below are first-draft,
deliberately simple, and meant to be argued with and refined — that is the
research work of Level 2. Next steps are noted in TODOs.

Input
-----
data/macro_indicators.csv  — one row per date, columns (at minimum):
    Date, CPI_YoY, VIX, GROWTH (real GDP YoY or PMI proxy), UNEMP

If that file is missing, `--bootstrap` writes a synthetic placeholder so the
rest of the pipeline is runnable end-to-end before real macro data is wired in.

Output
------
data/regime_labels.csv  — Date, Regime  (one label per date)

TODO (Level 2 research):
    * Replace synthetic indicators with real data (FRED: CPIAUCSL, UNRATE,
      GDPC1; CBOE: VIX). A fetch_macro.py companion can pull these.
    * Add a continuous "Regime Similarity Index" (distance to each archetype's
      centroid) instead of hard categorical tags.
    * Add hysteresis / minimum-dwell so the portfolio doesn't whipsaw on
      single-day threshold crossings.
"""

import argparse
import os
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.data_utils import DATA_DIR, load_prices, save_csv, validate_frame

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Regime archetypes
# ---------------------------------------------------------------------------
class Regime:
    STAGFLATION = "Stagflation"     # high inflation + weak growth (1970s)
    CRISIS = "Crisis"               # risk-off, vol spike, growth collapse (2008, 2020)
    TECH_BUBBLE = "TechBubble"      # euphoric growth, rich multiples (1999, 2021)
    GOLDILOCKS = "Goldilocks"       # steady growth, low inflation, calm vol (mid-2010s)
    REFLATION = "Reflation"         # recovering growth + rising inflation (2003-04, 2021)
    NEUTRAL = "Neutral"             # nothing decisive — default


REGIMES = [
    Regime.STAGFLATION,
    Regime.CRISIS,
    Regime.TECH_BUBBLE,
    Regime.GOLDILOCKS,
    Regime.REFLATION,
    Regime.NEUTRAL,
]


# ---------------------------------------------------------------------------
# Classification rules
# ---------------------------------------------------------------------------
def classify_row(cpi_yoy: float, vix: float, growth: float, unemp: float) -> str:
    """
    Map a single date's macro readings to a regime archetype.

    Parameters (all as plain floats):
        cpi_yoy : headline CPI year-over-year, in percent (e.g. 4.2)
        vix     : CBOE VIX level
        growth  : real growth proxy YoY, in percent (GDP or PMI-centered)
        unemp   : unemployment rate, in percent

    Rules are evaluated most-severe first. This ordering matters: a crisis
    reading should dominate a coincident inflation reading.
    """
    values = np.asarray([cpi_yoy, vix, growth, unemp], dtype=float)
    if not np.isfinite(values).all() or vix < 0 or not 0 <= unemp <= 100:
        raise ValueError("Macro inputs must be finite, VIX nonnegative and UNEMP in [0, 100]")
    # 1. Crisis — fear dominates everything else.
    if vix >= 35 or growth <= -1.0:
        return Regime.CRISIS

    # 2. Stagflation — inflation hot AND growth soft.
    if cpi_yoy >= 4.0 and growth <= 1.5:
        return Regime.STAGFLATION

    # 3. Reflation — growth recovering with rising-but-not-extreme inflation.
    if growth >= 2.0 and 2.5 <= cpi_yoy < 5.0:
        return Regime.REFLATION

    # 4. Tech bubble — strong growth, calm vol, low unemployment (euphoria).
    if growth >= 3.0 and vix < 18 and unemp < 4.5:
        return Regime.TECH_BUBBLE

    # 5. Goldilocks — decent growth, tame inflation, calm markets.
    if growth >= 1.5 and cpi_yoy < 2.5 and vix < 22:
        return Regime.GOLDILOCKS

    return Regime.NEUTRAL


def classify_frame(macro: pd.DataFrame) -> pd.Series:
    """Apply `classify_row` to every row of a macro-indicators DataFrame."""
    required = {"CPI_YoY", "VIX", "GROWTH", "UNEMP"}
    missing = required - set(macro.columns)
    if missing:
        raise ValueError(f"macro_indicators missing columns: {sorted(missing)}")

    validate_frame(macro[["CPI_YoY", "VIX", "GROWTH", "UNEMP"]], "macro indicators", min_rows=1)
    labels = macro.apply(
        lambda r: classify_row(r["CPI_YoY"], r["VIX"], r["GROWTH"], r["UNEMP"]),
        axis=1,
    )
    labels.name = "Regime"
    return labels


def validate_macro_history(macro, *, allow_synthetic=False):
    """Require explicit data provenance and release availability for historical use."""
    classify_frame(macro)
    if "AvailableAt" not in macro or "Source" not in macro:
        raise ValueError("Historical macro data requires AvailableAt and Source columns")
    available = pd.to_datetime(macro["AvailableAt"], errors="raise")
    if available.isna().any() or (available.to_numpy() < macro.index.to_numpy()).any():
        raise ValueError("AvailableAt cannot precede the observation date or be missing")
    if not available.is_monotonic_increasing or available.duplicated().any():
        raise ValueError("Macro availability dates must be sorted and unique")
    if macro["Source"].isna().any() or macro["Source"].astype(str).str.strip().eq("").any():
        raise ValueError("Every macro row needs a data source")
    synthetic = macro["Source"].astype(str).str.strip().str.lower().eq("synthetic")
    if synthetic.any() and not allow_synthetic:
        raise ValueError("Synthetic macro data requires explicit demo mode")
    return available


def latest_regime(macro, as_of=None):
    """Use only information available by the requested date, defaulting to today."""
    classify_frame(macro)
    as_of = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.now().normalize()
    available = (pd.to_datetime(macro["AvailableAt"], errors="raise")
                 if "AvailableAt" in macro else pd.Series(macro.index, index=macro.index))
    known = macro.loc[available <= as_of]
    if known.empty:
        raise ValueError(f"No macro observations available as of {as_of.date()}")
    if "Source" in known and known["Source"].astype(str).str.strip().str.lower().eq("synthetic").any():
        import warnings
        warnings.warn("SYNTHETIC macro data: demonstration only", UserWarning, stacklevel=2)
    latest = available.loc[known.index].idxmax()
    return classify_frame(known.loc[[latest]]).iloc[0]


# ---------------------------------------------------------------------------
# Bootstrap placeholder macro data (so the pipeline runs before real data)
# ---------------------------------------------------------------------------
def build_sample_macro_indicators(price_path=DATA_DIR / "price_data.csv") -> pd.DataFrame:
    """
    Generate a *placeholder* macro_indicators frame aligned to the price index.

    This is NOT real macro data — it is a smooth synthetic series purely so the
    Level 2 plumbing can be exercised end-to-end. Replace with real FRED/CBOE
    pulls (see module TODO) before drawing any research conclusions.
    """
    idx = load_prices(price_path).index
    n = len(idx)
    t = np.linspace(0, 6 * np.pi, n)

    macro = pd.DataFrame(index=idx)
    macro["CPI_YoY"] = 2.5 + 2.5 * np.sin(t)            # oscillates ~0–5%
    macro["VIX"] = 18 + 12 * np.abs(np.sin(t / 2))      # ~18–30, occasional spikes
    macro["GROWTH"] = 2.0 + 1.8 * np.cos(t / 1.5)       # ~0.2–3.8%
    macro["UNEMP"] = 4.5 - 1.0 * np.cos(t / 2)          # ~3.5–5.5%
    macro["AvailableAt"] = idx
    macro["Source"] = "synthetic"
    macro.index.name = "Date"
    return macro


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Classify macro regimes")
    parser.add_argument("--macro", default=DATA_DIR / "macro_indicators.csv",
                        help="Path to macro indicators CSV")
    parser.add_argument("--output", default=DATA_DIR / "regime_labels.csv",
                        help="Output CSV for regime labels")
    parser.add_argument("--bootstrap", action="store_true",
                        help="Write a synthetic placeholder macro_indicators.csv if missing")
    parser.add_argument("--prices", default=DATA_DIR / "price_data.csv")
    args = parser.parse_args()

    if not os.path.exists(args.macro):
        if args.bootstrap:
            print(f"⚠️  {args.macro} not found — bootstrapping SYNTHETIC placeholder.")
            sample = build_sample_macro_indicators(args.prices)
            save_csv(sample, args.macro)
            print(f"   Wrote {args.macro} ({len(sample)} rows). REPLACE with real data.")
        else:
            raise FileNotFoundError(
                f"{args.macro} not found. Re-run with --bootstrap to generate a "
                "synthetic placeholder, or supply real macro data."
            )

    macro = pd.read_csv(args.macro, index_col=0, parse_dates=True)
    labels = classify_frame(macro)
    report = labels.to_frame()
    for column in ["AvailableAt", "Source"]:
        if column in macro:
            report[column] = macro[column]
    save_csv(report, args.output)
    if "Source" in macro and macro["Source"].astype(str).str.strip().str.lower().eq("synthetic").any():
        print("SYNTHETIC DATA: these labels are only a demonstration.")

    counts = labels.value_counts()
    print(f"Regime classification complete ({len(labels)} dates):")
    for regime, c in counts.items():
        print(f"  {regime:<12} {c:>5}  ({c / len(labels):.1%})")
    print(f"Most recent regime ({macro.index[-1].date()}): {labels.iloc[-1]}")
    print(f"✅ Saved regime labels to {args.output}")


if __name__ == "__main__":
    main()

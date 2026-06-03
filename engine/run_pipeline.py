#!/usr/bin/env python3
# engine/run_pipeline.py
"""
SPMM Pipeline Orchestrator
==========================

Runs the full Synthetic PM Model chain end-to-end with one command, so you
don't have to remember the order or run each script by hand.

    python engine/run_pipeline.py                # Level 1 (optimize -> metrics)
    python engine/run_pipeline.py --murphy       # + Monte Carlo risk
    python engine/run_pipeline.py --overlay      # + Level 2 regime overlay
    python engine/run_pipeline.py --fetch        # also re-pull fresh price data
    python engine/run_pipeline.py --all          # everything

Run from the repository root (paths are relative to it). Each step shells out
to the existing scripts using the SAME interpreter that launched this one, so
it works inside the project venv without extra setup.
"""

import argparse
import subprocess
import sys


def step(title: str, args: list[str]) -> None:
    """Run one pipeline step and stop the whole run if it fails."""
    print("\n" + "=" * 70)
    print(f"▶  {title}")
    print("=" * 70)
    result = subprocess.run([sys.executable, *args])
    if result.returncode != 0:
        print(f"❌ Step failed: {title} (exit {result.returncode})")
        sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser(description="Run the SPMM pipeline")
    parser.add_argument("--fetch", action="store_true", help="Re-fetch price data first")
    parser.add_argument("--murphy", action="store_true", help="Run Monte Carlo Murphy risk")
    parser.add_argument("--overlay", action="store_true", help="Run Level 2 regime overlay")
    parser.add_argument("--all", action="store_true", help="Run every stage")
    args = parser.parse_args()

    do_fetch = args.fetch or args.all
    do_murphy = args.murphy or args.all
    do_overlay = args.overlay or args.all

    # --- Data layer ---------------------------------------------------------
    if do_fetch:
        step("Fetch price data", ["data/fetch_data.py"])
        step("Compute returns", ["data/compute_returns.py"])

    # --- Level 1: quant core ------------------------------------------------
    step("Optimize portfolio (max Sharpe)", ["engine/optimize_portfolio.py"])
    step("Drawdown analysis", ["engine/drawdown_analysis.py"])

    metrics_args = ["engine/metrics_report.py"]
    if do_murphy:
        metrics_args.append("--murphy")
    step("Metrics report", metrics_args)

    # --- Level 2: regime overlay (scaffold) ---------------------------------
    if do_overlay:
        # --bootstrap writes a synthetic placeholder if real macro data is absent.
        step("Classify macro regimes", ["engine/regime_classifier.py", "--bootstrap"])
        step("Apply regime overlay", ["engine/macro_overlay.py"])

    print("\n✅ Pipeline complete.")


if __name__ == "__main__":
    main()

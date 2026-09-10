# SPMM functional specification

Version 2.3, reviewed September 10, 2026.

## Purpose

Provide a reproducible environment for testing whether historical regime interpretation adds value to a constrained portfolio. The model is a research system, with no live order execution or established alpha claim.

## Implemented modules

| Module | Contract |
| --- | --- |
| `data/fetch_data.py` | Adjusted daily closes; validates requested symbols, provider shapes, dates and completeness |
| `data/compute_returns.py` | Matching simple and log returns; never forward-fills a missing price |
| `engine/data_utils.py` | Shared dated-data, allocation and weight validation; atomic CSV replacement |
| `engine/optimize_portfolio.py` | Fully invested long-only maximum-Sharpe or explicit minimum-variance targets with per-name caps |
| `engine/analytics.py` | Shared CAGR, arithmetic-excess Sharpe, regression alpha/beta and initial-capital drawdown definitions |
| `engine/metrics_report.py` | Static historical replay with a separately retained benchmark; optional stale-drawdown verification |
| `engine/drawdown_analysis.py` | Drawdown for the exact supplied holdings |
| `engine/performance_metrics.py` | Asset alpha/beta against an explicitly supplied benchmark over overlapping dates |
| `engine/murphy_risk_model.py` | Seeded daily stress simulation and correctly scaled loss/drawdown metrics |
| `engine/murphy_report.py` | Weighted-portfolio stress report, assumptions and headless plot |
| `engine/regime_classifier.py` | Uncalibrated rules; validates macro inputs, provenance and availability for historical use |
| `engine/macro_overlay.py` | Category multipliers with deterministic cap redistribution and full precision |
| `engine/walk_forward.py` | Rolling fit, delayed execution, share drift, entry/rebalance costs and synchronized comparisons |
| `engine/run_pipeline.py` | One-command execution from any working directory; always refreshes returns and stops on failures |
| `data/make_demo_data.py` | Explicit synthetic fixtures, with no overwrite of existing price/macro files |

## Optimization contract

Input: a complete adjusted-price matrix for the selected universe. Daily arithmetic sample means and sample covariance are estimated from the supplied window. An effective annual risk-free assumption is converted to a daily equivalent.

Maximum-Sharpe optimization solves a positive-excess tangency formulation: minimize transformed portfolio variance with unit excess return and scaled long-only/cap constraints, then normalize the transformed solution. SciPy's SLSQP uses analytical gradients. Every result is checked for solver success, feasibility, finite values, positive variance, nonnegative weights, the position cap and a total weight of one.

The prior implementation used PyPortfolioOpt with an additional L2 term on transformed weights. That term and geometric-return estimates were not consistent with the reported arithmetic-excess Sharpe objective. The current optimizer explicitly uses the unregularized tangency objective. This intentionally changes allocations. It is checked against a closed-form two-asset solution and a binding-cap case. More robust return/covariance estimators remain research choices.

A 20% cap requires at least five investable assets. The benchmark is excluded by the CLI and walk-forward runner. No positive-excess feasible portfolio causes a clear error; minimum variance must be selected explicitly.

## Evaluation contract

- Static reports are labeled historical replays, with constant daily weights before costs.
- Walk-forward uses only prices available through signal close t, executes at t+1 close, and first earns t+1 to t+2 returns.
- Macro snapshots are eligible only when AvailableAt is no later than signal date.
- Strategies share evaluation dates and cost rules; the benchmark is frictionless buy-and-hold.
- Shares are held between rebalances. Target caps do not imply intraperiod caps.
- Trading cost equals basis-point rate times gross risky-asset turnover, deducted from capital before the next return.
- The supplied universe is fixed. Delisted assets and point-in-time membership are not reconstructed.
- Output assumptions identify synthetic macro demonstrations. Users must verify actual price provenance and macro vintages.

## Not implemented or validated

Real macro ingestion with historical vintages; a measured narrative-lag signal; calibrated category tilts; HMM/GMM regimes; confidence-based sizing; Black-Litterman; live execution; a dashboard; a development notebook; a validated source of excess returns.

The earlier specification described a scaffolded macro file and notebook that were absent on main. The feature branch supplies the rules-based macro layer, and this document describes only files actually present.

## Validation

Run `python -m unittest discover -s tests -v`. Tests cover numerical identities, input failures, holdings/benchmark alignment, constraint feasibility, shock semantics, time ordering, future-data invariance and the complete offline pipeline. Live Yahoo downloads and actual historical macro vintages require separate integration validation with data access.

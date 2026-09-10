# SPMM reliability review

September 10, 2026. Reviewed main at `15de51a` and the open Level 2 branch at `46933e7`. The changes are based on the Level 2 branch, preserving its classifier and category-tilt framework.

## Findings and remediation

| Finding | Why it matters | Change |
| --- | --- | --- |
| Benchmark lost while intersecting returns with held tickers | Beta/alpha could silently use an equal-weight proxy instead of SPY | Preserve benchmark data independently; require the selected benchmark in CLI reports |
| Missing holdings silently discarded | Reports could measure only part of the intended portfolio | Validate all positive holdings and require a weight total of one |
| First-day loss omitted from the drawdown high-water mark | A -10% initial loss followed by +5% could report no drawdown | Include initial capital; the correct series is -10%, -5.5% |
| Stale drawdown accepted as an unrelated input | Risk could describe different holdings or dates | Compute drawdown from the supplied portfolio; verify any optional existing series |
| CAGR used as Sharpe's numerator; no consistent risk-free input | The reported metric differed from arithmetic-excess Sharpe | Separate CAGR and Sharpe, and share risk-free conventions across reports and optimization |
| Separate Murphy report used equal weights | Stress results did not describe the optimized portfolio | Both stress paths use the supplied validated weight file |
| Murphy drawdown used absolute wealth differences | A 1 to 2 to 1 path returned 100% instead of 50% drawdown | Measure each loss relative to that path's running peak |
| Murphy VaR was a terminal wealth quantile | Labels confused capital remaining with capital lost | Report the wealth quantile separately from 95% loss VaR and expected shortfall |
| Requested 252 days generated only 251 returns | Simulation horizon was off by one | Include day zero plus exactly n_days stochastic returns |
| Global random seed reset by the simulator | A risk call could alter other experiments | Local reproducible random generator; nonnegative wealth |
| Ten overlay clipping iterations plus rounding | Allocation could drift from one or fail to converge within the iteration budget | Deterministic redistribution until all target caps and the budget hold; no weight rounding |
| Data scripts swallowed exceptions | Pipeline could continue with stale files after a failed fetch or return calculation | Let failures return nonzero; stop downstream processing |
| Returns refreshed only with --fetch | A new local price file could be paired with old returns | Recompute returns for every pipeline run |
| Automatic synthetic macro bootstrap | A normal overlay run could silently depend on invented indicators | Require explicit demo mode; store source and availability fields |
| Missing macro values could map to a default regime | Data failure could look like a legitimate signal | Validate the required numeric inputs, dates and ranges |
| Latest weights replayed through their own fitting history | In-sample results cannot establish an investable historical strategy | Clearly label static replay; add delayed-execution walk-forward comparisons |
| Overlay weights saved without their own evaluation | The pipeline did not compare the portfolios it produced | Produce base/overlay static reports and optional synchronized walk-forward comparisons |
| Hard-coded benchmark download interval in the asset report | Benchmark dates could disagree with the research window | Use a supplied benchmark return series, with explicit overlap counts |
| Documentation claimed modules absent from the repository | Project completion was overstated | Replace stale status claims with the actual file/feature inventory |

## Numerical and implementation choices

The optimizer now uses SciPy to solve the constrained tangency transformation, with analytical gradients and post-solve checks. This removes the separate PyPortfolioOpt/CVXPY dependency chain. SciPy was already a repository dependency. The original additional L2 term was not a neutral implementation detail under max-Sharpe variable substitution, so it has been removed rather than represented as plain maximum Sharpe. Sample arithmetic moments now match the reporting convention. This is an intentional allocation change, not a promise to reproduce previous weights.

The required packages could not be installed through the session's network installation path. The numerical core was therefore implemented and validated using the available NumPy/pandas/SciPy stack. The existing yfinance version remains pinned and optional at import time. Live provider downloads were not exercised; both single-ticker and MultiIndex provider responses were tested with controlled fixtures.

Supporting API references: [PyPortfolioOpt's max-Sharpe implementation](https://pyportfolioopt.readthedocs.io/en/latest/_modules/pypfopt/efficient_frontier/efficient_frontier.html), [SciPy's SLSQP interface](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html), [pandas percentage changes](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.pct_change.html), and [yfinance downloads](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html).

## Verification

- 32 regression and integration tests passed on Python 3.12 with NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0 and Matplotlib 3.10.8.
- Closed-form tangency, binding-cap and minimum-variance portfolio solutions match calculated expectations.
- Future price shocks and unreleased macro changes do not alter earlier decisions.
- Signal dates precede execution dates, which precede first realized returns.
- Share drift, initial entry costs, later turnover, first-day losses, loss VaR and peak-relative drawdowns are checked independently.
- The complete pipeline runs from a different working directory with synthetic prices/macros and produces base/overlay reports, stress metrics/charts and walk-forward artifacts.
- Reusing synthetic macro files without explicit demo mode fails, and a data failure stops before optimization.

All numerical verification used synthetic fixtures. No live-market performance results were produced or endorsed in this review.

## Remaining work, in priority order

1. **Actual data provenance and vintage history.** Connect a macro source and verify when every observation was first available. Revision-aware snapshots are essential. A Source string alone is not verification. Validate live price downloads, market calendars, splits/dividends and missing-data policy on the intended universe.
2. **An operational narrative-lag hypothesis.** Specify a measurable signal, expected direction, timing, economic mechanism and falsification test. The existing macro thresholds and sector multipliers are priors, not a measured narrative signal.
3. **Untouched evaluation and fair controls.** Freeze research choices, evaluate across several regimes, and compare against simple allocations and standard factor exposures after costs. Walk-forward execution removes one form of leakage; it does not prevent selecting a winning specification after repeatedly examining the same history.
4. **Portfolio realism and robustness.** Reconstruct point-in-time universe membership and delisted returns; test sensitivity to lookback, costs, rebalance frequency, estimation error, mapping changes and concentration. Add liquidity/slippage and other implementation assumptions only with evidence.
5. **More complex models after validation.** Probabilistic regimes, hysteresis, confidence calibration, Black-Litterman and Kelly-style sizing can be explored after a simpler signal survives evaluation. There is currently no evidence supporting aggressive confidence-based sizing.

The central gap is empirical validation of the investment thesis. The repaired software provides a more reliable way to investigate it.

# Synthetic-PM

Synthetic Portfolio Management Model (SPMM) is a research project combining portfolio optimization with historical and macroeconomic interpretation.

The central hypothesis, **Narrative Lag Arbitrage**, is that institutional memory and historical analogies can influence how investors interpret a changing regime. The project asks whether measurable signals based on that idea improve investment outcomes. It has not established a persistent source of alpha.

## Current status

The repository contains a runnable research foundation: validated adjusted-price inputs, constrained optimization, historical reporting, stress scenarios, a rules-based regime overlay, and a walk-forward comparison. The regime thresholds and category tilts are research assumptions. They are not calibrated or validated trading signals.

The reliability update builds on the existing `feature/level2-regime-framework` branch. See [the audit and remaining priorities](docs/AUDIT.md) and [the functional specification](FSD.md).

## Setup

Use Python 3.12 or 3.13. Validation was performed on Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The numerical core uses NumPy, pandas and SciPy. Matplotlib renders risk charts. yfinance is imported only when live downloads are requested. Tests use Python's standard `unittest` and do not need network access.

## Try it with synthetic data

```bash
python -m data.make_demo_data
python -m engine.run_pipeline --data-dir data/demo --overlay --demo-macro --backtest --murphy --objective min_volatility
```

All prices and macro inputs in this demo are synthetic. The explicit minimum-variance objective lets the demonstration run even in windows with no positive estimated excess return. The demo generator refuses to overwrite an existing price or macro file.

## Use actual adjusted prices

Put one ticker per line, without a header, in `data/tickers.csv`. Include SPY as the comparison benchmark and at least five other assets for the default 20% position cap. The benchmark is excluded from portfolio optimization. `examples/tickers.csv` illustrates the existing overlay's ticker mapping; it is not an investment recommendation.

```bash
cp examples/tickers.csv data/tickers.csv
python -m engine.run_pipeline --fetch --backtest
```

Downloads start at 2020-01-01 by default and end before today's date. Set `--start` and `--end` to change the interval. Existing price files can be used without `--fetch`:

```bash
python -m engine.run_pipeline --backtest --lookback 252 --rebalance-every 21 --cost-bps 10
```

The maximum-Sharpe objective fails explicitly if no capped portfolio has positive estimated excess return. Use `--objective min_volatility` only when that is the intended strategy; the pipeline never silently changes objectives. Set `--risk-free-rate 0.04` for a 4% effective annual rate. The default zero rate is a modeling assumption, not a statement about current interest rates.

All scripts also support direct invocation, such as `python engine/run_pipeline.py`. Defaults resolve from the repository directory. A supplied `--data-dir` is resolved from the caller's current directory.

## Add macro inputs

Supply `data/macro_indicators.csv` with this schema:

| Column | Meaning |
| --- | --- |
| Date | Snapshot observation date, sorted and unique |
| CPI_YoY | Headline CPI year-over-year change, in percentage points |
| VIX | VIX index level |
| GROWTH | Real GDP year-over-year growth, in percentage points; use a consistent definition |
| UNEMP | Unemployment rate, in percentage points |
| AvailableAt | Date when every value in the snapshot was available to an investor |
| Source | Provenance for the snapshot, or exactly `synthetic` for generated fixtures |

Use a new snapshot when information becomes available. Do not assign revised GDP or CPI history to its original observation date and call it historical knowledge. Availability dates must be unique, sorted, and no earlier than the observation date. The code enforces timing and required provenance fields; it cannot independently verify a claimed source or historical vintage.

```bash
python -m engine.run_pipeline --overlay --backtest --murphy
```

Missing macro data stops an overlay run. Creating or using synthetic macro data requires `--demo-macro`; `--all` does not enable it. Unlabeled files from the earlier automatic bootstrap must be identified and replaced or explicitly labeled before use. Avoid interpreting the current `TechBubble` tag as evidence of a bubble: its rule is only a macro proxy and contains no valuation data.

Unknown tickers receive a neutral multiplier. All category mappings and tilts in `engine/macro_overlay.py` remain provisional. Five positive holdings at a 20% cap must each weigh 20%, so a sector tilt cannot change that portfolio without expanding its supported holdings or changing constraints.

## Read the results correctly

| Output | Interpretation |
| --- | --- |
| `metrics_summary.csv`, `portfolio_drawdown.csv` | Static replay of the latest base weights through the supplied history; assumes daily rebalancing, before costs |
| `overlay_metrics_summary.csv`, `overlay_portfolio_drawdown.csv` | Same static replay with the latest known regime weights; not a historical regime strategy test |
| `optimized_weights.csv`, `overlay_weights.csv` | Current fitted target weights with full precision |
| `walk_forward_summary.csv` | Comparison of Base, EqualWeight, Benchmark and optional Overlay on identical test dates |
| `walk_forward_returns.csv` | Daily returns after modeled trading costs for the strategies |
| `walk_forward_weights.csv` | Every target with its signal, execution and first-return dates |
| `walk_forward_costs.csv` | Gross traded notional and cost fractions |
| `walk_forward_assumptions.json` | Parameters, universe, date window, timing and limitations |
| `base_stress/`, `overlay_stress/` | Stress metrics, assumptions and PNG charts for the actual weighted portfolios |

Walk-forward timing is deliberately explicit: fit through close **t**, execute at close **t+1**, and first earn the return from **t+1 to t+2**. Shares are held between rebalances, so weights drift. The 20% limit applies to target weights, not continuous exposure. Costs are charged on gross risky-asset purchases plus sales, including initial entry. Ten basis points means 0.1% per unit of gross notional traded. The buy-and-hold benchmark has no modeled costs. No final liquidation cost, taxes, market impact, financing, or bid/ask model is included.

Sharpe uses the arithmetic mean of daily excess returns divided by daily sample volatility, annualized by the square root of 252. CAGR is reported separately. Alpha is the excess-return regression intercept, annualized by multiplying by 252. Missing/constant benchmarks produce no meaningful regression estimate; there is no substitute equal-weight benchmark. Historical drawdown includes initial capital.

Murphy's default shock probability is **2% each trading day**, with a -20% additive shock: 5.04 expected shocks per 252-day path and approximately 99.4% probability of at least one. This is a severe scenario, not a calibrated forecast. The simulation includes day zero plus the requested number of returns. VaR and expected shortfall are signed losses relative to initial capital; a negative value means a gain at that quantile. Worst drawdown is a positive fraction of each path's own peak.

## Research priorities

1. Connect and verify release-aware macro history and historical vintages.
2. Define a measurable narrative-lag signal and specify what would falsify it.
3. Freeze hypotheses, thresholds and the universe before testing an untouched period.
4. Compare against simpler explanations: equal weighting, standard factors and benchmark exposure, after costs.
5. Evaluate survivorship, delistings, regime stability, turnover, parameter sensitivity and realistic trading assumptions.
6. Consider probabilistic regimes, confidence calibration and position sizing only after a signal survives those tests.

There is no HMM/GMM, Kelly sizing, live execution, Black-Litterman implementation, or dashboard in this branch. Those are future work, not completed modules.

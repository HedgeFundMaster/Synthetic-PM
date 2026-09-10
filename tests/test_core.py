import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal

from data.compute_returns import compute_returns
from data.fetch_data import fetch_prices
from engine.analytics import daily_risk_free, drawdown_series, summarize_returns
from engine.data_utils import capped_weights, load_weights, portfolio_returns, read_frame, save_csv
from engine.macro_overlay import apply_overlay
from engine.metrics_report import compute_metrics, load_data
from engine.murphy_risk_model import murphy_summary_stats, simulate_murphy_risk
from engine.optimize_portfolio import solve_weights
from engine.regime_classifier import classify_frame, latest_regime, validate_macro_history
from engine.walk_forward import walk_forward


def dates(n):
    return pd.bdate_range("2023-01-02", periods=n)


def equal_optimizer(prices, **kwargs):
    return pd.Series(1 / prices.shape[1], index=prices.columns)


def price_fixture(n=90):
    rng = np.random.default_rng(18)
    returns = rng.normal(0.003, 0.008, (n - 1, 7))
    values = 100 * np.vstack([np.ones(7), np.cumprod(1 + returns, axis=0)])
    return pd.DataFrame(values, index=dates(n), columns=["AAPL", "MSFT", "META", "AVGO", "COP", "CLX", "SPY"])


class DataTests(unittest.TestCase):
    def test_simple_and_log_returns_agree(self):
        prices = pd.DataFrame({"A": [100., 110., 99.]}, index=dates(3))
        simple, logs = compute_returns(prices)
        np.testing.assert_allclose(simple["A"], [.1, -.1])
        np.testing.assert_allclose(np.expm1(logs), simple)

    def test_missing_prices_are_not_filled_or_dropped(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            compute_returns(pd.DataFrame({"A": [100., np.nan, 101.]}, index=dates(3)))

    def test_dates_must_be_unique_and_ordered(self):
        for index in [dates(3)[::-1], pd.DatetimeIndex([dates(3)[0]] * 3)]:
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "unique and sorted"):
                compute_returns(pd.DataFrame({"A": [100., 101., 102.]}, index=index))

    def test_duplicate_csv_header_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "bad.csv"
            file.write_text("Date,A,A\n2024-01-01,1,1\n2024-01-02,2,2\n")
            with self.assertRaisesRegex(ValueError, "unique"):
                read_frame(file)

    def test_legacy_and_new_weights_headers_round_trip(self):
        weights = pd.Series([.7, .3], index=["A", "B"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "w.csv"
            for series in [weights, weights.rename("weight").rename_axis("Ticker")]:
                save_csv(series, path)
                np.testing.assert_allclose(load_weights(path), [.7, .3])

    def test_missing_held_asset_rejected(self):
        returns = pd.DataFrame({"A": [.01, .02]}, index=dates(2))
        with self.assertRaisesRegex(ValueError, "held tickers"):
            portfolio_returns(returns, pd.Series({"A": .5, "MISSING": .5}))
        assert_series_equal(portfolio_returns(returns, pd.Series({"A": 1., "MISSING": 0.})),
                            returns["A"].rename("Portfolio"))

    def test_yahoo_single_and_multi_column_shapes(self):
        flat = pd.DataFrame({"Close": [100., 110., 99.]}, index=dates(3))
        multi = flat.copy()
        multi.columns = pd.MultiIndex.from_tuples([("Close", "A")])
        for raw in [flat, multi]:
            with self.subTest(columns=raw.columns):
                result = fetch_prices(["A"], "2023-01-01", "2024-01-01", downloader=lambda *a, **k: raw)
                self.assertEqual(list(result), ["A"])
                np.testing.assert_allclose(result["A"], [100, 110, 99])

    def test_yahoo_partial_download_fails(self):
        raw = pd.DataFrame({("Close", "A"): [100., 101.]}, index=dates(2))
        with self.assertRaisesRegex(ValueError, "missing requested"):
            fetch_prices(["A", "B"], "2023-01-01", "2024-01-01", downloader=lambda *a, **k: raw)


class AnalyticsTests(unittest.TestCase):
    def test_first_day_loss_and_initial_capital(self):
        result = drawdown_series(pd.Series([-.1, .05], index=dates(2)))
        np.testing.assert_allclose(result, [-.1, -.055])

    def test_total_loss_stays_at_minus_one(self):
        result = drawdown_series(pd.Series([-.1, -1., .5], index=dates(3)))
        np.testing.assert_allclose(result, [-.1, -1., -1.])

    def test_sharpe_uses_arithmetic_excess_returns(self):
        returns = pd.Series([.10, -.05, .02, .01], index=dates(4))
        actual = summarize_returns(returns, risk_free_rate=.05)
        expected = (returns.mean() - daily_risk_free(.05)) / returns.std() * np.sqrt(252)
        self.assertAlmostEqual(actual["Sharpe Ratio"], expected)
        self.assertAlmostEqual(actual["Annualized Return"], (1 + returns).prod() ** 63 - 1)

    def test_beta_and_alpha_keep_benchmark_outside_holdings(self):
        benchmark = pd.Series([-.02, .01, .03, -.01], index=dates(4))
        frame = pd.DataFrame({"A": 2 * benchmark + .001, "SPY": benchmark})
        metrics = compute_metrics(frame, pd.Series({"A": 1.}))
        self.assertAlmostEqual(metrics["Beta"], 2)
        self.assertAlmostEqual(metrics["Daily Alpha"], .001)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            frame.to_csv(p / "r.csv")
            pd.Series({"A": 1.}).to_csv(p / "w.csv")
            loaded, weights, _ = load_data(p / "r.csv", p / "w.csv")
            self.assertIn("SPY", loaded)
            self.assertEqual(list(weights.index), ["A"])

    def test_stale_drawdown_is_rejected(self):
        returns = pd.DataFrame({"A": [-.1, .05]}, index=dates(2))
        with self.assertRaisesRegex(ValueError, "Drawdown"):
            compute_metrics(returns, pd.Series({"A": 1.}), pd.Series([0., 0.], index=dates(2)))

    def test_undefined_ratios_are_nan(self):
        flat = pd.Series([0., 0., 0.], index=dates(3))
        metrics = summarize_returns(flat, flat)
        self.assertTrue(np.isnan(metrics["Sharpe Ratio"]))
        self.assertTrue(np.isnan(metrics["Beta"]))
        self.assertTrue(np.isnan(metrics["Daily Alpha"]))


class AllocationTests(unittest.TestCase):
    def test_overlay_conserves_capital_at_tight_cap(self):
        weights = pd.Series([.19, .19, .19, .19, .19, .05],
                            index=["AAPL", "MSFT", "META", "AVGO", "COP", "CLX"])
        tilted = apply_overlay(weights, "Stagflation")
        self.assertAlmostEqual(tilted.sum(), 1., places=12)
        self.assertLessEqual(tilted.max(), .20 + 1e-12)
        self.assertTrue((tilted >= 0).all())

    def test_five_positive_names_cannot_tilt_under_twenty_percent_cap(self):
        weights = pd.Series([.2] * 5 + [0.], index=["AAPL", "MSFT", "META", "COP", "CLX", "OTHER"])
        np.testing.assert_allclose(apply_overlay(weights, "Crisis"), weights)

    def test_invalid_overlay_or_infeasible_support_fails(self):
        with self.assertRaisesRegex(ValueError, "Too few positive"):
            capped_weights(pd.Series([1., 1., 1., 1., 0.]))
        with self.assertRaisesRegex(ValueError, "Unknown regime"):
            apply_overlay(pd.Series(np.full(5, .2)), "Typo")

    def test_tangency_matches_analytic_solution(self):
        mean = pd.Series([.001, .002], index=["A", "B"])
        covariance = pd.DataFrame(np.diag([.0001, .0004]), index=mean.index, columns=mean.index)
        np.testing.assert_allclose(solve_weights(mean, covariance, max_weight=1), [2 / 3, 1 / 3], atol=1e-6)
        np.testing.assert_allclose(solve_weights(mean, covariance, max_weight=.6), [.6, .4], atol=1e-6)
        np.testing.assert_allclose(solve_weights(mean, covariance, max_weight=1, objective="min_volatility"),
                                   [.8, .2], atol=1e-6)

    def test_no_feasible_positive_excess_is_explicit(self):
        mean = pd.Series([.01, -.1, -.1, -.1, -.1])
        cov = pd.DataFrame(np.eye(5) * .01)
        with self.assertRaisesRegex(ValueError, "No feasible positive-excess"):
            solve_weights(mean, cov)


class StressTests(unittest.TestCase):
    def test_horizon_and_daily_shock_probability(self):
        zero = pd.Series([0., 0.], index=dates(2))
        paths = simulate_murphy_risk(zero, n_simulations=3, n_days=2,
                                     shock_probability=1, shock_magnitude=-.2)
        self.assertEqual(paths.shape, (3, 3))
        np.testing.assert_allclose(paths.iloc[:, 0], [1., .8, .64])
        self.assertEqual(paths.attrs["expected_shocks_per_path"], 2)

    def test_var_is_loss_and_drawdown_is_peak_relative(self):
        paths = pd.DataFrame({"A": [1., 2., 1.], "B": [1., 1., .8], "C": [1., .5, .2]})
        stats = murphy_summary_stats(paths)
        self.assertAlmostEqual(stats["Worst Drawdown"], .8)
        self.assertAlmostEqual(stats["95% VaR (loss)"], .74)
        self.assertAlmostEqual(stats["95% Expected Shortfall (loss)"], .8)
        self.assertAlmostEqual(murphy_summary_stats(paths[["A"]])["Worst Drawdown"], .5)

    def test_seed_reproduces_without_mutating_global_rng(self):
        returns = pd.Series([-.01, .02, .01], index=dates(3))
        np.random.seed(991)
        expected = np.random.random(3)
        np.random.seed(991)
        a = simulate_murphy_risk(returns, 10, 5, seed=7)
        np.testing.assert_array_equal(np.random.random(3), expected)
        assert_frame_equal(a, simulate_murphy_risk(returns, 10, 5, seed=7))

    def test_stress_cannot_produce_negative_wealth(self):
        returns = pd.Series([-.9, 3., -.9, 3.], index=dates(4))
        paths = simulate_murphy_risk(returns, 100, 10)
        self.assertTrue((paths >= 0).all().all())


class RegimeAndBacktestTests(unittest.TestCase):
    def test_invalid_macro_is_not_neutral(self):
        macro = pd.DataFrame({"CPI_YoY": [np.nan], "VIX": [20], "GROWTH": [2], "UNEMP": [4]}, index=dates(1))
        with self.assertRaisesRegex(ValueError, "missing"):
            classify_frame(macro)

    def test_macro_release_date_controls_eligibility(self):
        macro = pd.DataFrame({"CPI_YoY": [2., 2.], "VIX": [20., 40.], "GROWTH": [2., -2.],
                              "UNEMP": [4., 8.], "AvailableAt": [dates(10)[0], dates(10)[8]],
                              "Source": ["test fixture"] * 2}, index=dates(2))
        self.assertEqual(latest_regime(macro, as_of=dates(10)[7]), "Goldilocks")
        self.assertEqual(latest_regime(macro, as_of=dates(10)[8]), "Crisis")
        with self.assertRaisesRegex(ValueError, "AvailableAt and Source"):
            validate_macro_history(macro.drop(columns="AvailableAt"))
        macro["Source"] = "synthetic"
        with self.assertRaisesRegex(ValueError, "explicit demo"):
            validate_macro_history(macro)

    def test_future_prices_cannot_change_earlier_results(self):
        prices = price_fixture()
        first = walk_forward(prices, lookback=20, rebalance_every=10)
        altered = prices.copy()
        altered.iloc[65:, 0] *= 2
        second = walk_forward(altered, lookback=20, rebalance_every=10)
        assert_frame_equal(first.returns.loc[:prices.index[64]], second.returns.loc[:prices.index[64]])
        early_a = first.weights.loc[first.weights.SignalDate < prices.index[65]].reset_index(drop=True)
        early_b = second.weights.loc[second.weights.SignalDate < prices.index[65]].reset_index(drop=True)
        assert_frame_equal(early_a, early_b)
        self.assertTrue((first.weights.SignalDate < first.weights.ExecutionDate).all())
        self.assertTrue((first.weights.ExecutionDate < first.weights.FirstReturnDate).all())

    def test_holdings_drift_and_initial_trading_cost(self):
        values = np.array([[100 * 1.1 ** i, 100., 100.] for i in range(10)])
        prices = pd.DataFrame(values, index=dates(10), columns=["A", "B", "SPY"])
        result = walk_forward(prices, lookback=2, rebalance_every=3, max_weight=1,
                              cost_bps=10, optimizer=equal_optimizer)
        self.assertAlmostEqual(result.returns.Base.iloc[0], .999 * 1.05 - 1)
        self.assertAlmostEqual(result.returns.Base.iloc[1], (.55 / 1.05) * .1)
        self.assertEqual(result.costs["Base Turnover"].iloc[0], 1.)
        self.assertEqual(result.costs["Base Turnover"].iloc[1], 0.)
        self.assertGreater(result.costs["Base Turnover"].iloc[3], 0.)

    def test_training_stops_before_execution_close(self):
        prices = price_fixture(40)
        histories = []
        def capture(frame, **kwargs):
            histories.append(frame.index)
            return equal_optimizer(frame)
        result = walk_forward(prices, lookback=10, rebalance_every=5, optimizer=capture)
        self.assertEqual(len(histories[0]), 11)
        self.assertEqual(histories[0][-1], prices.index[10])
        self.assertEqual(result.returns.index[0], prices.index[12])

    def test_future_macro_release_does_not_change_earlier_weights(self):
        prices = price_fixture(50)
        macro = pd.DataFrame({"CPI_YoY": [2., 2.], "VIX": [20., 40.], "GROWTH": [2., -2.],
                              "UNEMP": [4., 8.], "AvailableAt": [prices.index[0], prices.index[35]],
                              "Source": ["test fixture"] * 2}, index=prices.index[[0, 1]])
        first = walk_forward(prices, lookback=10, rebalance_every=5, macro=macro)
        changed = macro.copy()
        changed.iloc[1, changed.columns.get_loc("VIX")] = 15
        changed.iloc[1, changed.columns.get_loc("GROWTH")] = 2
        second = walk_forward(prices, lookback=10, rebalance_every=5, macro=changed)
        left = first.weights.loc[first.weights.SignalDate < prices.index[35]]
        right = second.weights.loc[second.weights.SignalDate < prices.index[35]]
        assert_frame_equal(left, right)


if __name__ == "__main__":
    unittest.main()

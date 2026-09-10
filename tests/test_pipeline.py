import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pandas as pd

from test_core import price_fixture

ROOT = Path(__file__).resolve().parents[1]


class PipelineTests(unittest.TestCase):
    def test_pipeline_without_network_from_another_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "outputs"
            folder.mkdir()
            prices = price_fixture(90)
            prices.to_csv(folder / "price_data.csv")
            # A stale CSV must be replaced even without --fetch.
            prices.iloc[:2].to_csv(folder / "simple_returns.csv")
            result = subprocess.run(
                [sys.executable, str(ROOT / "engine/run_pipeline.py"), "--data-dir", str(folder),
                 "--overlay", "--demo-macro", "--backtest", "--murphy", "--lookback", "20"],
                cwd=tmp, text=True, capture_output=True, timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            expected = ["simple_returns.csv", "log_returns.csv", "optimized_weights.csv",
                        "overlay_weights.csv", "portfolio_drawdown.csv", "overlay_portfolio_drawdown.csv",
                        "metrics_summary.csv", "overlay_metrics_summary.csv", "regime_labels.csv",
                        "walk_forward_returns.csv", "walk_forward_weights.csv", "walk_forward_costs.csv",
                        "walk_forward_summary.csv", "walk_forward_assumptions.json",
                        "base_stress/murphy_summary.csv", "overlay_stress/murphy_summary.csv",
                        "base_stress/murphy_simulations.png", "overlay_stress/murphy_simulations.png"]
            for name in expected:
                self.assertTrue((folder / name).is_file(), name)
            self.assertEqual(len(pd.read_csv(folder / "simple_returns.csv")), 89)
            summary = pd.read_csv(folder / "walk_forward_summary.csv", index_col=0)
            self.assertEqual(set(summary.columns), {"Benchmark", "Base", "EqualWeight", "Overlay"})
            assumptions = json.loads((folder / "walk_forward_assumptions.json").read_text())
            self.assertEqual(assumptions["evaluation"], "synthetic demonstration")
            # Reusing a synthetic file without explicit permission must fail too.
            rejected = subprocess.run(
                [sys.executable, str(ROOT / "engine/run_pipeline.py"), "--data-dir", str(folder), "--overlay"],
                cwd=tmp, text=True, capture_output=True, timeout=30,
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("explicit demo mode", rejected.stderr)

    def test_data_failure_stops_before_optimization(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            stale = folder / "optimized_weights.csv"
            stale.write_text("existing result must not be replaced")
            result = subprocess.run(
                [sys.executable, str(ROOT / "engine/run_pipeline.py"), "--data-dir", tmp],
                cwd=tmp, text=True, capture_output=True, timeout=30,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn("Pipeline complete", result.stdout)
            self.assertEqual(stale.read_text(), "existing result must not be replaced")

    def test_importing_data_modules_has_no_side_effects(self):
        result = subprocess.run(
            [sys.executable, "-c", "import data.compute_returns, data.fetch_data"],
            cwd=ROOT, text=True, capture_output=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()

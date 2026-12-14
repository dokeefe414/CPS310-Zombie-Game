"""Regression tests for post-course research tools (no GUI or PostgreSQL)."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from research_lab import score_history, summarize, paired_seed_bootstrap, run
from policy_lab import compare_policies
from benchmark_simulation import benchmark
from dashboard import build


class PostCoursePlatformTests(TestCase):
    def test_model_lab_no_lookahead_and_baseline(self):
        series = [100 + i for i in range(35)]
        rows = score_history(series, horizons=(5, 10), window=5, capacity=500)
        self.assertTrue(rows)
        self.assertTrue(all(r["target"] == r["origin"] + r["horizon"] for r in rows))
        self.assertTrue(all(r["target"] < len(series) for r in rows))
        naive = [r for r in rows if r["model"] == "naive"]
        self.assertEqual(len(naive), 30 + 25)
        self.assertTrue(all(r["abs_error"] == r["horizon"] for r in naive))
        self.assertTrue(any(r["model"] == "adaptive_kalman" for r in rows))

    def test_model_lab_seed_level_pairing(self):
        rows = [
            {"seed": 1, "model": "naive", "horizon": 10, "mae": 3},
            {"seed": 1, "model": "adaptive_kalman", "horizon": 10, "mae": 2},
            {"seed": 2, "model": "naive", "horizon": 10, "mae": 4},
            {"seed": 2, "model": "adaptive_kalman", "horizon": 10, "mae": 2}
        ]
        confidence = paired_seed_bootstrap(rows, samples=100, seed=5)
        self.assertEqual(confidence[0]["paired_seeds"], 2)
        self.assertAlmostEqual(confidence[0]["mean_mae_advantage"], 1.5)
        self.assertLessEqual(confidence[0]["ci95_low"], confidence[0]["ci95_high"])

    def test_model_lab_export(self):
        with TemporaryDirectory() as temp:
            p = Path(temp)
            (p / "pop").mkdir()
            with (p / "pop" / "population_seed_1.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, ["tick", "humans", "zombies", "strategy"])
                writer.writeheader()
                for tick in range(20):
                    writer.writerow({"tick": tick, "humans": 80-tick,
                                     "zombies": 20+tick, "strategy": "thompson"})
            rows, _ = run(p / "pop", p / "lab", horizons=(3,), window=5)
            self.assertTrue(rows)
            self.assertTrue((p / "lab" / "forecast_errors.csv").exists())
            self.assertTrue((p / "lab" / "paired_confidence.csv").exists())

    def test_fixed_strategy_and_matched_errors(self):
        # Tiny runs ensure each strategy selection mode is supported.
        with TemporaryDirectory() as temp:
            results, paired = compare_policies(
                seeds=(1,), agents=30, ticks=9, shift_tick=5,
                out=temp, window=5, horizons=(2,))
            self.assertEqual({r["policy"] for r in results},
                             {"thompson", "rush_only", "flank_only", "rally_only"})
            self.assertTrue((Path(temp) / "matched_phase_metrics.csv").exists())
            self.assertTrue((Path(temp) / "paired_shift_model_errors.csv").exists())
            self.assertTrue(all(r["phase"] in ("pre", "post") for r in paired))

    def test_benchmark_summary(self):
        with TemporaryDirectory() as temp:
            with patch("benchmark_simulation.run_simulation",
                       return_value=([{"zombies": 5}]*4, 0.6)):
                rows = benchmark([30], 3, [7], [1, 2], temp)
            self.assertEqual(len(rows), 2)
            self.assertAlmostEqual(rows[0]["milliseconds_per_tick"], 200.0)
            self.assertTrue((Path(temp) / "benchmark_summary.csv").exists())

    def test_dashboard_is_offline_and_escaped(self):
        with TemporaryDirectory() as temp:
            base = Path(temp)
            result = build(base / "none", base / "none", base / "none",
                           base / "none", base / "dashboard.html")
            page = result.read_text(encoding="utf-8")
            self.assertIn("Zombie Game", page)
            self.assertIn("Model Lab", page)
            self.assertIn("No population CSV", page)
            self.assertNotIn("https://cdn", page)


if __name__ == "__main__":
    import unittest
    unittest.main()

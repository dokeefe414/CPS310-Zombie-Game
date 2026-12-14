"""Independent tests for the multi-regime forecasting experiment."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from multi_regime import (
    phase_of, summarize_run, compare_regime, compare_intervention,
    run_grid, validate_settings,
)


class MultiRegimeTests(unittest.TestCase):
    def test_phase_boundaries_reject_crossing_targets(self):
        self.assertEqual(phase_of(0, 5, 10), "pre")
        self.assertIsNone(phase_of(8, 13, 10))
        self.assertEqual(phase_of(10, 12, 10), "post")
        self.assertEqual(phase_of(8, 10, 10), None)
        self.assertEqual(phase_of(8, 10, None), "whole")

    def test_validation_rejects_invalid_grids(self):
        for settings in (
            ([20], [1, 1], 30, 5, [2], [0.5]),
            ([2], [1], 30, 5, [2], [0.5]),
            ([20], [1], 3, 5, [2], [0.1]),
            ([20], [1], 30, 5, [2], [0]),
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                validate_settings(*settings)
        self.assertEqual(validate_settings([20], [1, 2], 30, 5,
                                           [2, 5], [0.25, 0.75]), [8, 22])

    def test_forecasts_do_not_cross_shift_boundary(self):
        data = [
            {"tick": tick, "humans": 80 - tick, "zombies": 20 + tick}
            for tick in range(30)
        ]
        output = summarize_run(data, seed=1, agents=100, window=5,
                               horizons=(3,), shift=15, arm="control", elapsed=0.01)
        for row in output:
            self.assertEqual(row["n_forecasts"], 12)
            self.assertIn(row["phase"], ("pre", "post"))
        self.assertEqual(len(output), 6)

    def test_seed_pairing_keeps_regimes_isolated(self):
        rows = []
        for agents, delta in ((200, 2.0), (1000, -1.0)):
            for seed in (1, 2):
                for arm in ("control", "switch"):
                    for name, mae in (("naive", 5.0),
                                      ("adaptive_kalman", 5.0 - delta)):
                        rows.append({
                            "agents": agents, "shift_tick": 15,
                            "arm": arm, "phase": "post",
                            "horizon": 5, "seed": seed, "model": name,
                            "mae": mae + (0.5 if arm == "switch" else 0),
                            "n_forecasts": 5
                        })
        advantages = compare_regime(rows)
        self.assertEqual(len(advantages), 4)
        self.assertTrue(all(x["naive_minus_model_mae"] == 2.0
                            for x in advantages if x["agents"] == 200))
        self.assertTrue(all(x["naive_minus_model_mae"] == -1.0
                            for x in advantages if x["agents"] == 1000))
        effects = compare_intervention(rows)
        self.assertEqual(len(effects), 4)
        self.assertTrue(all(x["switch_minus_control_mae"] == 0.5
                            for x in effects))

    def test_end_to_end_two_regimes_and_two_shifts(self):
        def sample(agents, ticks, seed, workers=1, shift_tick=None):
            history = []
            for t in range(ticks + 1):
                zombie_count = agents // 5 + (t // 3)
                if shift_tick is not None and t >= shift_tick:
                    zombie_count += (t - shift_tick) // 4
                history.append({
                    "tick": t, "zombies": zombie_count,
                    "humans": agents - zombie_count,
                    "strategy": "rush_only" if shift_tick and t >= shift_tick else "thompson"
                })
            return history, 0.12
        with TemporaryDirectory() as tmp:
            with patch("multi_regime.run_simulation", side_effect=sample):
                output = run_grid(
                    agent_counts=(30, 50), seeds=(1, 2), ticks=30, window=5,
                    horizons=(2, 5), fractions=(0.33, 0.67), output=tmp
                )
            self.assertEqual(len(output["manifest"]), 16)
            self.assertTrue(output["advantages"])
            self.assertTrue(output["interventions"])
            root = Path(tmp)
            for path in ("seed_metrics.csv", "run_manifest.csv",
                         "model_advantages_by_regime.csv",
                         "intervention_effects_by_regime.csv",
                         "MULTI_REGIME_REPORT.md", "config.json"):
                self.assertTrue((root / path).exists(), path)
            with (root / "seed_metrics.csv").open(newline="") as f:
                records = list(csv.DictReader(f))
            self.assertTrue(records)
            self.assertTrue(all(int(r["n_forecasts"]) > 0 for r in records))


if __name__ == "__main__":
    unittest.main()

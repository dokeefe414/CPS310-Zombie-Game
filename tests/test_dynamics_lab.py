"""Tests of true generator-side dynamics changes and research isolation."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from Zombie_Game import SimulationPlayground, Human, Zombie
from experiment_runner import run_simulation
from dynamics_lab import phase, score_trajectory, pair_effects, run


class DynamicsResearchTests(unittest.TestCase):
    def test_default_conversion_unchanged(self):
        sim = SimulationPlayground(use_multiprocessing=False, workers=1)
        sim.convert_human_to_zombie(Human(100, 100))
        self.assertEqual(len(sim.new_zombies), 1)
        self.assertAlmostEqual(sim.new_zombies[0].base_speed, 2.28)
        self.assertAlmostEqual(sim.new_zombies[0].bite_damage, 52)
        sim.close()

    def test_post_shift_converts_with_new_physics(self):
        sim = SimulationPlayground(use_multiprocessing=False, workers=1)
        sim.zombie_speed_factor = 2
        sim.zombie_bite_factor = 2
        sim.convert_human_to_zombie(Human(100, 100))
        self.assertAlmostEqual(sim.new_zombies[0].base_speed, 4.56)
        self.assertAlmostEqual(sim.new_zombies[0].bite_damage, 104)
        sim.close()

    def test_dynamics_interventions_reject_invalid_names(self):
        with self.assertRaisesRegex(ValueError, "Unknown zombie dynamics"):
            run_simulation(20, 5, 1, shift_tick=3, dynamics_shift="unknown")
        with self.assertRaisesRegex(ValueError, "requires a reachable"):
            run_simulation(20, 5, 1, dynamics_shift="zombie_speed_x2")

    def test_research_does_not_change_game_default(self):
        baseline, _ = run_simulation(30, 12, 11)
        shifted, _ = run_simulation(
            30, 12, 11, shift_tick=6, dynamics_shift="zombie_speed_x2")
        self.assertEqual(baseline[:6], shifted[:6])
        self.assertTrue(all(x["strategy"] == "thompson" for x in shifted))

    def test_no_cross_boundary_forecasts(self):
        self.assertEqual(phase(0, 4, 5), "pre")
        self.assertIsNone(phase(3, 6, 5))
        self.assertEqual(phase(5, 7, 5), "post")
        records = [
            {"tick": i, "humans": 80-i, "zombies": 20+i}
            for i in range(25)
        ]
        metrics = score_trajectory(records, 100, 1, "control", 12, 5, (2,))
        self.assertEqual(len(metrics), 6)
        pre = [r for r in metrics if r["phase"] == "pre"]
        post = [r for r in metrics if r["phase"] == "post"]
        self.assertTrue(all(r["n"] == 10 for r in pre))
        self.assertTrue(all(r["n"] == 11 for r in post))

    def test_effects_pair_seeds_and_keep_metrics_separate(self):
        metrics = []
        outcomes = []
        for seed in (1, 2):
            for arm, bump in (("control", 0), ("zombie_speed_x2", 2)):
                for model in ("naive", "adaptive_kalman", "rolling_trend"):
                    for current_phase in ("pre", "post"):
                        metrics.append({
                            "seed": seed, "arm": arm, "phase": current_phase,
                            "horizon": 3, "model": model, "n": 5,
                            "mae": 1 + (bump if current_phase == "post" else 0)
                        })
                outcomes.append({
                    "seed": seed, "arm": arm, "final_zombies": 25 + bump
                })
        effects = pair_effects(metrics, outcomes)
        pre = [r for r in effects if r["metric"] == "model_mae_change"
               and r["phase"] == "pre"]
        post = [r for r in effects if r["metric"] == "model_mae_change"
                and r["phase"] == "post"]
        self.assertTrue(all(r["mean_delta"] == 0 for r in pre))
        self.assertTrue(all(r["mean_delta"] == 2 for r in post))
        self.assertEqual(len([r for r in effects
                              if r["metric"] == "final_zombie_change"]), 1)

    def test_export_full_dynamics_grid(self):
        def sample(agents, ticks, seed, workers=1, shift_tick=None,
                   shift_mode="rush_only", dynamics_shift=None):
            result = []
            for tick in range(ticks+1):
                bump = ((tick-shift_tick)//3
                        if dynamics_shift and tick >= shift_tick else 0)
                zombies = agents//5 + tick//4 + bump
                result.append({
                    "tick": tick, "zombies": zombies,
                    "humans": agents-zombies, "strategy": "thompson"
                })
            return result, 0.01
        with TemporaryDirectory() as folder:
            with patch("dynamics_lab.run_simulation", side_effect=sample):
                result = run(agents=100, ticks=30, seeds=(1,2), shift_tick=15,
                             window=5, horizons=(2,5), output=folder)
            self.assertEqual(len(result["outcomes"]), 8)
            for file in ("seed_model_metrics.csv", "simulation_outcomes.csv",
                         "paired_dynamics_effects.csv", "config.json",
                         "DYNAMICS_REPORT.md"):
                self.assertTrue((Path(folder)/file).is_file())
            for name in ("control", "zombie_speed_x2",
                         "zombie_speed_half", "zombie_bite_x2"):
                self.assertTrue((Path(folder)/name/"population_seed_1.csv").is_file())


if __name__ == "__main__":
    unittest.main()

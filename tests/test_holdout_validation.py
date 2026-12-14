"""Regression tests for seed-disjoint neural/linear forecasting evaluation."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from holdout_validation import (
    split_seeds, observed_counts, features, training_examples,
    RidgeTrend, score_split, select_on_validation, run,
)


class HoldoutTests(unittest.TestCase):
    def history(self, seed=1, count=60, capacity=100):
        return {
            "seed": seed, "regime": ".", "capacity": capacity,
            "counts": [20 + (t // 5) for t in range(count)]
        }

    def test_splits_are_reproducible_nonoverlapping(self):
        result = split_seeds(list(range(1, 31)), seed=2026)
        self.assertEqual({k: len(v) for k,v in result.items()},
                         {"train": 18, "validation": 6, "test": 6})
        self.assertEqual(set(sum(result.values(), [])), set(range(1, 31)))
        self.assertEqual(result, split_seeds(list(range(1, 31)), seed=2026))
        for a in result:
            for b in result:
                if a != b:
                    self.assertFalse(set(result[a]) & set(result[b]))
        with self.assertRaises(ValueError):
            split_seeds([1,2,3])

    def test_origin_features_do_not_see_future(self):
        counts = [20,21,22,23,24,500,600]
        a = features(counts, 1000, 4, 5)
        b = features(counts[:5] + [0,0], 1000, 4, 5)
        np.testing.assert_allclose(a, b)
        self.assertEqual(a.shape, (5, 2))

    def test_measurement_shift_does_not_modify_game_history(self):
        hist = self.history(count=20)
        original = list(hist["counts"])
        shifted = observed_counts(hist, shift_tick=10, offset_fraction=.1)
        self.assertEqual(shifted[:10], original[:10])
        self.assertEqual(shifted[10], original[10] + 10)
        self.assertEqual(hist["counts"], original)

    def test_ridge_training_and_matured_targets(self):
        train = [self.history(seed=i) for i in (1,2)]
        xs, ys = training_examples(train, horizons=(3,5), window=8)
        model = RidgeTrend(alpha=10).fit(xs,ys)
        np.testing.assert_equal(model.predict(xs[0]).shape, (2,))
        rows = score_split([self.history(seed=3)], {"ridge": model},
                           horizons=(3,5),window=8)
        self.assertEqual(len(rows), 6)
        grouped = {(r["model"],r["horizon"]):r["n"] for r in rows}
        self.assertEqual(grouped["naive",3], 60-3-7)
        self.assertEqual(grouped["adaptive_kalman",5], 60-5-7)
        self.assertTrue(all(r["mae"] >= 0 for r in rows))

    def test_selection_uses_only_validation(self):
        vals=[
            {"model":"naive","horizon":5,"normalized_mae":.05},
            {"model":"ridge","horizon":5,"normalized_mae":.01},
            {"model":"naive","horizon":10,"normalized_mae":.01},
            {"model":"ridge","horizon":10,"normalized_mae":.08},
        ]
        selection=select_on_validation(vals, horizons=(5,10))
        self.assertEqual(selection,{5:"ridge",10:"naive"})

    def test_end_to_end_holdout_and_sensor_stress(self):
        with TemporaryDirectory() as root:
            folder=Path(root)
            histories=folder/"histories"
            histories.mkdir()
            for seed in range(1,11):
                with (histories / f"population_seed_{seed}.csv").open(
                        "w",newline="",encoding="utf8") as f:
                    w=csv.DictWriter(f,fieldnames=("tick","humans","zombies"))
                    w.writeheader()
                    for tick in range(55):
                        z=20+(tick//5)+ (seed%3)
                        w.writerow({"tick":tick,"humans":100-z,"zombies":z})
            results=run(histories,folder/"eval",horizons=(3,5),
                        window=8,sensor_shift=30,sensor_offset=.05)
            self.assertEqual(set(results["selected"]),{3,5})
            self.assertEqual(len(set(sum(results["splits"].values(),[]))),10)
            for name in ("validation_by_seed.csv","test_by_seed.csv",
                         "selected_test_summary.csv","config.json",
                         "HOLDOUT_REPORT.md"):
                self.assertTrue((folder/"eval"/name).is_file())
            meta=json.loads((folder/"eval"/"config.json").read_text())
            self.assertEqual(meta["sensor_shift"],30)
            report=(folder/"eval"/"HOLDOUT_REPORT.md").read_text()
            self.assertIn("All candidate models on held-out test trajectories", report)
            self.assertIn("| 3 | adaptive_kalman |", report)
            self.assertIn("| 3 | ridge |", report)

    def test_optional_neural_missing_dependency_message(self):
        import builtins
        from holdout_validation import train_recurrent
        actual=builtins.__import__
        def restricted(name,*args,**kwargs):
            if name=="torch":
                raise ImportError("not installed")
            return actual(name,*args,**kwargs)
        with patch("builtins.__import__",side_effect=restricted):
            with self.assertRaisesRegex(RuntimeError,"pip install torch"):
                train_recurrent(np.zeros((3,5,2)),np.zeros((3,2)),"gru")


if __name__=="__main__":
    unittest.main()

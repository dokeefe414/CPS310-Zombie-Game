"""Regression tests for out-of-training-range generator response analysis."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from extrapolation_lab import (
    validate_design, sensitivity, run, OUTSIDE, NEIGHBORS, TRAIN_SPEEDS
)


class ExtrapolationResearchTests(TestCase):
    def test_outside_range_and_seed_design(self):
        validate_design(200,80,30,8,(3,5),tuple(range(1,11)))
        self.assertTrue(all(v < min(TRAIN_SPEEDS) or v > max(TRAIN_SPEEDS)
                            for v in OUTSIDE))
        for pair in NEIGHBORS.values():
            self.assertTrue(all(v < min(TRAIN_SPEEDS) or v > max(TRAIN_SPEEDS)
                                for v in pair))
        with self.assertRaises(ValueError):
            validate_design(200,80,30,8,(3,3),tuple(range(1,11)))
        with self.assertRaises(ValueError):
            validate_design(200,80,30,8,(3,5),(1,1,2,3,4,5))

    def test_finite_difference_is_on_both_full_paths(self):
        histories={}
        predictions={}
        for speed in (0.3,0.4,2.4,2.6):
            counts=[20]*30+[20+round(speed*(t-29)) for t in range(30,70)]
            histories[("test",1,speed)]=counts
            for age in (0,10):
                for name in ("numeric","blind","announced","persistence","adaptive_kalman"):
                    origin=30+age
                    predictions[(1,speed,origin,5,name)] = counts[origin+5]
        rows,summary=sensitivity(histories,predictions,(1,),(5,),30,ages=(0,10))
        self.assertTrue(rows)
        self.assertTrue(summary)
        self.assertTrue(all(x["abs_sensitivity_error"]==0 for x in rows))
        self.assertTrue(all(x["direction_agreement"]==1 for x in rows
                            if x["realized_finite_difference"]!=0))

    def test_entire_pipeline_separates_test_controls_and_seeds(self):
        def mock_sim(agents,ticks,seed,workers=1,shift_tick=None,
                     shift_mode="rush_only",dynamics_shift=None,speed_multiplier=None):
            history=[]
            for t in range(ticks+1):
                z=40+t//5+(seed%3)
                if t>=shift_tick:
                    z+=round((speed_multiplier-1)*(t-shift_tick)/2)
                z=max(0,min(agents,z))
                history.append({"tick":t,"zombies":z,"humans":agents-z,
                                "strategy":"thompson"})
            return history,.01
        with TemporaryDirectory() as tmp, patch("extrapolation_lab.run_simulation",
                                                  side_effect=mock_sim):
            result=run(tmp,200,80,tuple(range(1,11)),30,8,(3,5))
            self.assertEqual([len(result["split"][k])
                              for k in ("train","validation","test")],[6,2,2])
            self.assertEqual(len(result["manifest"]),6*3+2*3+2*6)
            self.assertEqual(set(r["speed_multiplier"] for r in result["test"]),
                             set(OUTSIDE))
            self.assertTrue(result["advantages"])
            self.assertTrue(result["sensitivity"])
            root=Path(tmp)
            for name in ("config.json","run_manifest.csv",
                         "validation_candidates.csv","extrapolation_test_by_seed.csv",
                         "extrapolation_advantages.csv","sensitivity_by_seed.csv",
                         "sensitivity_summary.csv","EXTRAPOLATION_REPORT.md"):
                self.assertTrue((root/name).is_file(),name)
            settings=json.loads((root/"config.json").read_text())
            self.assertFalse(set(settings["train_validation_speeds"])&
                             set(settings["extrapolation_centers"]))
            self.assertFalse(set(settings["seed_partitions"]["train"])&
                             set(settings["seed_partitions"]["test"]))

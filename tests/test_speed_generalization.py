"""Regression tests for unseen physical speed-strength experiments."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiment_runner import run_simulation
from speed_generalization import (
    check_design, vector, TRAIN_SPEEDS, TEST_SPEEDS,
    compare, run, LEVELS, evaluate
)


class UnseenSpeedTests(unittest.TestCase):
    def test_physical_multiplier_validation_and_legacy_compatibility(self):
        for wrong in (0, -1, 3.5, float("nan"), float("inf")):
            with self.subTest(wrong=wrong):
                with self.assertRaises(ValueError):
                    run_simulation(30,10,1,shift_tick=5,speed_multiplier=wrong)
        with self.assertRaises(ValueError):
            run_simulation(30,10,1,speed_multiplier=1.5)
        with self.assertRaises(ValueError):
            run_simulation(30,10,1,shift_tick=5,
                           speed_multiplier=1.5,dynamics_shift="zombie_speed_x2")
        baseline,_=run_simulation(30,15,11)
        no_change,_=run_simulation(30,15,11,shift_tick=7,speed_multiplier=1.)
        changed,_=run_simulation(30,15,11,shift_tick=7,speed_multiplier=1.5)
        self.assertEqual(baseline,no_change)
        self.assertEqual(baseline[:7],changed[:7])

    def test_training_and_test_multipliers_do_not_overlap(self):
        check_design(TRAIN_SPEEDS,TEST_SPEEDS,8,30,70,(3,5))
        with self.assertRaisesRegex(ValueError,"distinct"):
            check_design((.5,1.,1.5),(.75,1.5),8,30,70,(3,5))
        with self.assertRaises(ValueError):
            check_design(TRAIN_SPEEDS,TEST_SPEEDS,8,30,70,(3,3))

    def test_features_are_causal_and_controls_are_numeric(self):
        counts=[30+t//3 for t in range(70)]
        changed_future=counts[:35]+[190]*35
        for level in LEVELS:
            np.testing.assert_allclose(
                vector(counts,34,200,10,35,1.5,level),
                vector(changed_future,34,200,10,35,1.5,level))
        self.assertEqual(len(vector(counts,35,200,10,35,1.5,"blind")),8)
        self.assertEqual(len(vector(counts,35,200,10,35,1.5,"announced")),11)
        self.assertEqual(len(vector(counts,35,200,10,35,1.5,"numeric")),16)
        a=vector(counts,34,200,10,35,1.5,"numeric")
        b=vector(counts,34,200,10,35,.75,"numeric")
        np.testing.assert_allclose(a,b)
        a=vector(counts,36,200,10,35,1.5,"numeric")
        b=vector(counts,36,200,10,35,.75,"numeric")
        self.assertAlmostEqual(a[11],.5)
        self.assertAlmostEqual(b[11],-.25)

    def test_comparisons_use_seed_unit_not_individual_ticks(self):
        rows=[]
        for seed in (1,2):
            for level,value in (("numeric",1.),("blind",3.),
                                ("announced",2.),("persistence",4.),
                                ("adaptive_kalman",2.5)):
                rows.append({"seed":seed,"speed_multiplier":.75,
                             "horizon":5,"model":level,"mae":value})
        comparisons=compare(rows)
        self.assertEqual(len(comparisons),5)
        pair=next(r for r in comparisons if r["candidate"]=="numeric"
                  and r["comparator"]=="blind")
        self.assertEqual(pair["test_seeds"],2)
        self.assertEqual(pair["mae_advantage"],2.)

    def test_end_to_end_training_known_speeds_and_testing_unseen_only(self):
        def fake_game(agents,ticks,seed,workers=1,shift_tick=None,
                      shift_mode="rush_only",dynamics_shift=None,speed_multiplier=None):
            history=[]
            for t in range(ticks+1):
                base=agents//5+t//5+seed%2
                if t>=shift_tick:
                    base+=int((speed_multiplier-1)*max(0,t-shift_tick)/3)
                base=max(0,min(agents,base))
                history.append({"tick":t,"humans":agents-base,
                                "zombies":base,"strategy":"thompson"})
            return history,.01
        with TemporaryDirectory() as td,patch(
                "speed_generalization.run_simulation",side_effect=fake_game):
            output=run(output=td,agents=200,ticks=65,
                       seeds=tuple(range(1,11)),shift_tick=30,
                       window=8,horizons=(3,5))
            split=output["split"]
            self.assertEqual([len(split[k]) for k in ("train","validation","test")],
                             [6,2,2])
            self.assertTrue(output["effects"])
            self.assertEqual(len(output["manifest"]),6*3+2*3+2*2)
            self.assertEqual({r["speed_multiplier"] for r in output["test"]},
                             set(TEST_SPEEDS))
            self.assertEqual(
                {r["speed_multiplier"] for r in output["manifest"]
                 if r["partition"] in ("train","validation")},set(TRAIN_SPEEDS))
            self.assertFalse(set(split["test"]) & set(split["train"]))
            for name in ("config.json","run_manifest.csv","unseen_test_by_seed.csv",
                         "unseen_test_advantages.csv","UNSEEN_SPEED_REPORT.md"):
                self.assertTrue((Path(td)/name).is_file(),name)
            meta=json.loads((Path(td)/"config.json").read_text())
            self.assertEqual(meta["unseen_test_speeds"],[.75,1.5])


if __name__=="__main__":
    unittest.main()

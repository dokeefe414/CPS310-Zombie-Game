"""Non-leaky control-information benchmark tests."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from control_type_lab import (
    SIGNALS, feature_vector, RegularizedControlModel, compare_levels,
    choose, run, load_dataset, ARMS,
)


class TypeAwareResearchTests(unittest.TestCase):
    def test_information_levels_and_no_future_use(self):
        counts=[40+i//3 for i in range(80)]
        changed=counts[:55]+[100]*25
        for level in ("blind","timing","typed"):
            a=feature_vector(counts,49,200,50,"zombie_speed_x2",level,20)
            b=feature_vector(changed,49,200,50,"zombie_speed_x2",level,20)
            np.testing.assert_allclose(a,b)
        self.assertEqual(len(feature_vector(counts,50,200,50,"zombie_speed_x2","blind",20)),8)
        self.assertEqual(len(feature_vector(counts,50,200,50,"zombie_speed_x2","timing",20)),11)
        self.assertEqual(len(feature_vector(counts,50,200,50,"zombie_speed_x2","typed",20)),17)

    def test_typed_controls_distinguish_kind_and_magnitude(self):
        counts=[40]*80
        speed=feature_vector(counts,55,200,50,"zombie_speed_x2","typed",20)
        slower=feature_vector(counts,55,200,50,"zombie_speed_half","typed",20)
        bite=feature_vector(counts,55,200,50,"zombie_bite_x2","typed",20)
        blind=feature_vector(counts,55,200,50,"zombie_speed_x2","blind",20)
        np.testing.assert_allclose(blind,feature_vector(counts,55,200,50,"zombie_bite_x2","blind",20))
        self.assertEqual(speed[11],1.)
        self.assertEqual(slower[11],-.5)
        self.assertEqual(bite[12],1.)
        self.assertNotEqual(tuple(speed),tuple(bite))
        # No action has been announced before the intervention.
        pre=feature_vector(counts,49,200,50,"zombie_speed_x2","typed",20)
        control=feature_vector(counts,49,200,50,"control","typed",20)
        np.testing.assert_allclose(pre,control)

    def test_selection_uses_validation_only(self):
        rows=[]
        for alpha,score in ((.01,.6),(.1,.3),(1.,.5),(10.,.8)):
            rows.append({"model":"typed","horizon":5,"alpha":alpha,"normalized_mae":score})
        self.assertEqual(choose(rows),{("typed",5):.1})

    def test_model_fit_and_prediction(self):
        x=np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.]])
        y=np.array([0.,1.,2.,3.])
        model=RegularizedControlModel(.01).fit(x,y)
        self.assertAlmostEqual(model.predict(x[-1]),3.,delta=.1)

    def test_paired_advantage_is_seed_unit(self):
        rows=[]
        for seed in (1,2):
            for arm in ARMS:
                for model,mae in (("typed",1.),("timing",2.),("blind",3.),
                                  ("naive",4.),("adaptive_kalman",4.)):
                    rows.append({"seed":seed,"arm":arm,"horizon":5,
                                 "model":model,"mae":mae})
        outcomes=compare_levels(rows)
        selected=[r for r in outcomes if r["arm"]=="zombie_speed_x2"
                  and r["candidate"]=="typed" and r["comparator"]=="blind"]
        self.assertEqual(len(selected),1)
        self.assertEqual(selected[0]["paired_seeds"],2)
        self.assertAlmostEqual(selected[0]["mae_advantage"],2.)

    def test_end_to_end_seeds_disjoint_and_report(self):
        with TemporaryDirectory() as td:
            root=Path(td)
            input_dir=root/"histories"
            input_dir.mkdir()
            seeds=list(range(101,111))
            (input_dir/"config.json").write_text(json.dumps({
                "agents":200,"shift_tick":40,"seeds":seeds,
                "interventions":list(ARMS[1:])
            }),encoding="utf-8")
            for arm in ARMS:
                folder=input_dir/arm
                folder.mkdir()
                for seed in seeds:
                    with (folder/f"population_seed_{seed}.csv").open(
                        "w",newline="",encoding="utf-8"
                    ) as f:
                        w=csv.DictWriter(f,fieldnames=("tick","humans","zombies"))
                        w.writeheader()
                        for tick in range(80):
                            inc=max(0,tick-40)
                            z=40+(tick//4)+(seed%3)
                            if arm=="zombie_speed_x2":
                                z+=inc//3
                            if arm=="zombie_speed_half":
                                z-=inc//8
                            if arm=="zombie_bite_x2":
                                z+=inc//12
                            w.writerow({"tick":tick,"humans":200-z,"zombies":z})
            dest=root/"results"
            outcome=run(input_dir,dest,window=10,horizons=(3,5))
            s=outcome["split"]
            self.assertEqual(len(s["train"]),6)
            self.assertEqual(len(s["validation"]),2)
            self.assertEqual(len(s["test"]),2)
            self.assertFalse(set(s["train"])&set(s["test"]))
            self.assertTrue(outcome["comparisons"])
            for filename in ("validation_by_seed.csv","test_by_seed.csv",
                             "test_paired_advantages.csv","TYPE_AWARE_REPORT.md",
                             "config.json"):
                self.assertTrue((dest/filename).is_file(),filename)
            models={r["model"] for r in outcome["test"]}
            self.assertTrue({"blind","timing","typed","naive","adaptive_kalman"}<=models)


if __name__=="__main__":
    unittest.main()

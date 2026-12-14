"""Tests for history-only detection, exogenous controls and adaptation scoring."""
import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from response_lab import (
    OnlineCusum, recent_trend, evaluate_counts, summarize_age,
    paired_advantages, run,
)


class ResponseLabTests(unittest.TestCase):
    def test_cusum_never_alarms_before_warmup(self):
        detector = OnlineCusum(warmup=10, threshold=4)
        for i in range(11):
            self.assertFalse(detector.update(20 + i))
        self.assertEqual(detector.reference[0], 1.0)
        alarms = []
        for i in range(11, 25):
            if detector.update(31 + 5*(i-10)):
                alarms.append(i)
        self.assertTrue(alarms)

    def test_trend_reset_only_uses_post_intervention_samples(self):
        values = [10, 12, 14, 16, 18, 18, 18]
        self.assertGreater(recent_trend(values, 6, 7), 0)
        self.assertEqual(recent_trend(values, 6, 7, start=5), 0)
        baseline = recent_trend(values, 4, 5)
        changed_future = values[:5] + [500, 600]
        self.assertEqual(recent_trend(changed_future, 4, 5), baseline)

    def test_metrics_no_future_leakage_and_boundary_exclusion(self):
        counts = [20+i//4 for i in range(100)]
        result = evaluate_counts(counts, 200, 50, horizons=(5,), window=10,
                                 detector_warmup=20)
        errors = result["errors"]
        self.assertTrue(errors)
        self.assertTrue(all(r["target"]==r["origin"]+r["horizon"] for r in errors))
        self.assertTrue(all(r["target"]<len(counts) for r in errors))
        self.assertTrue(all(
            (r["target"] < 50 if r["phase"]=="pre" else r["origin"]>=50)
            for r in errors
        ))
        post = [r for r in errors if r["phase"]=="post"]
        self.assertTrue(all(r["age"]==r["origin"]-50 for r in post))
        self.assertEqual(result["first_post_alarm_delay"], None)
        self.assertEqual(result["false_alarms"], 0)

    def test_control_reset_benefit_can_be_measured_not_assumed(self):
        # Drastic rising slope followed by flat segment at known control tick.
        counts = [20+2*t for t in range(50)] + [118]*50
        result = evaluate_counts(counts, 200, 50, horizons=(5,), window=20,
                                 detector_warmup=20)
        agg = summarize_age(result["errors"], seed=1, arm="speed_x2",
                            capacity=200)
        index = {(r["age_from"],r["model"]):r["mae"] for r in agg}
        self.assertLess(index[(0,"u_aware_trend")], index[(0,"blind_trend")])
        # Informed action does not guarantee improvement against naive.
        self.assertGreaterEqual(index[(0,"u_aware_trend")], 0)

    def test_paired_rows_preserve_seeds(self):
        rows = []
        for seed in (1, 2):
            for model, mae in (("u_aware_trend", 1.), ("blind_trend", 3.),
                               ("adaptive_kalman", 2.), ("naive", 3.)):
                rows.append({"seed":seed,"arm":"zombie_speed_x2",
                             "horizon":5,"age_from":0,"age_to":10,
                             "model":model,"mae":mae})
        result = paired_advantages(rows)
        self.assertEqual(len(result), 3)
        self.assertTrue(all(r["paired_seeds"]==2 for r in result))
        advantage = next(r for r in result if r["competitor"]=="blind_trend")
        self.assertAlmostEqual(advantage["mae_advantage_of_u"], 2.)

    def test_end_to_end_saved_report_and_alarm_rows(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "input"
            source.mkdir()
            (source/"config.json").write_text(json.dumps({
                "agents":200,"shift_tick":50,"seeds":[1,2],
                "interventions":["zombie_speed_x2"]
            }))
            for arm in ("control", "zombie_speed_x2"):
                folder=source/arm
                folder.mkdir()
                for seed in (1,2):
                    with (folder/f"population_seed_{seed}.csv").open(
                        "w",newline="",encoding="utf8"
                    ) as stream:
                        writer=csv.DictWriter(stream,fieldnames=["tick","humans","zombies"])
                        writer.writeheader()
                        for tick in range(100):
                            zombies=20+tick//5
                            if arm!="control" and tick>=50:
                                zombies+=2*(tick-50)
                            writer.writerow({"tick":tick,"humans":200-zombies,
                                             "zombies":zombies})
            output=root/"output"
            result=run(source,output,horizons=(5,),window=15,
                       detector_warmup=20)
            self.assertEqual(len(result["detector"]),4)
            self.assertTrue(result["comparisons"])
            for path in ("origin_errors.csv","adaptation_by_seed.csv",
                         "u_advantages.csv","detector_outcomes.csv",
                         "config.json","RESPONSE_REPORT.md"):
                self.assertTrue((output/path).is_file(),path)


if __name__ == "__main__":
    unittest.main()

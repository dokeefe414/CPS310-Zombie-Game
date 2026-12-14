"""Forecast reaction / change-point study on TRUE zombie dynamics interventions.

Causal observability:
- Blind models receive past counts only.
- Announced-control model receives the intervention signal at the intervention
  tick (an informational advantage); it is NOT an oracle of future populations.
- Online detector sees counts only, with baseline estimated from first ticks.
- True intervention time is used for offline scoring, never blind forecasting.

Run after dynamics_lab.py or use --generate to create fresh simulations.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from forecasting import SlidingWindowAdaptiveKalman
from research_lab import write_csv
from research_report import bootstrap_mean
from dynamics_lab import INTERVENTIONS


def read_history(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [int(r["zombies"]) for r in rows]


class OnlineCusum:
    """Two-sided standardized CUSUM on one-tick zombie-count changes.

    The first warmup differences establish a fixed reference. No hindsight
    retuning; alarm after seeing the current count, never ahead of it.
    """
    def __init__(self, warmup=25, threshold=5.0, allowance=0.5):
        if warmup < 5 or threshold <= 0 or allowance < 0:
            raise ValueError("Invalid detector configuration")
        self.warmup = warmup
        self.threshold = threshold
        self.allowance = allowance
        self.previous = None
        self.diffs = []
        self.reference = None
        self.pos = self.neg = 0.0

    def update(self, count):
        value = float(count)
        if self.previous is None:
            self.previous = value
            return False
        difference = value - self.previous
        self.previous = value
        if self.reference is None:
            self.diffs.append(difference)
            if len(self.diffs) == self.warmup:
                center = float(np.mean(self.diffs))
                # At least one count per tick as a noise floor.
                scale = max(1.0, float(np.std(self.diffs, ddof=1)))
                self.reference = (center, scale)
            return False
        center, scale = self.reference
        standardized = (difference - center) / scale
        self.pos = max(0., self.pos + standardized - self.allowance)
        self.neg = max(0., self.neg - standardized - self.allowance)
        alarm = max(self.pos, self.neg) >= self.threshold
        if alarm:
            self.pos = self.neg = 0.
        return alarm


def recent_trend(counts, tick, window, start=0):
    """History-only slope; control-aware version uses post-control samples."""
    begin = max(start, tick - window + 1)
    recent = counts[begin:tick+1]
    if len(recent) < 2:
        return 0.
    return (float(recent[-1]) - float(recent[0])) / (len(recent) - 1)


def evaluate_counts(counts, capacity, shift_tick, horizons=(5,10,20),
                    window=20, detector_warmup=25):
    if not counts or capacity <= 0 or not 1 <= shift_tick < len(counts):
        raise ValueError("Invalid history or intervention boundary")
    if window < 3 or not horizons or min(horizons) < 1:
        raise ValueError("Invalid forecast window or horizon")
    if detector_warmup >= shift_tick - 1:
        raise ValueError("Detector calibration must finish before intervention")

    kf = SlidingWindowAdaptiveKalman(window=window, capacity=capacity)
    detector = OnlineCusum(warmup=detector_warmup)
    errors = []
    alarms = []
    records = []
    for tick, count in enumerate(counts):
        # Each model observes current count exactly once before forecasting.
        kf.update(count)
        if detector.update(count):
            alarms.append(tick)
        if tick < window - 1:
            continue
        blind_slope = recent_trend(counts, tick, window)
        informed_slope = recent_trend(
            counts, tick, window, shift_tick if tick >= shift_tick else 0
        )
        # A fixed, prespecified 8-tick trend-decay rule for both slope models;
        # no learned calibration or privileged future-data access.
        predictions = {
            "naive": [float(count)] * max(horizons),
            "adaptive_kalman": kf.predict(max(horizons)),
            "blind_trend": [
                float(np.clip(count + blind_slope * min(h, 8), 0, capacity))
                for h in range(1, max(horizons)+1)
            ],
            "u_aware_trend": [
                float(np.clip(count + informed_slope * min(h, 8), 0, capacity))
                for h in range(1, max(horizons)+1)
            ],
        }
        for horizon in horizons:
            target = tick + horizon
            # Do not score forecasts spanning a rule change; target must mature.
            if target >= len(counts) or tick < shift_tick <= target:
                continue
            phase = "post" if tick >= shift_tick else "pre"
            age = tick - shift_tick if phase == "post" else None
            for model, predicted in predictions.items():
                estimate = predicted[horizon - 1]
                errors.append({
                    "origin": tick, "target": target, "phase": phase,
                    "age": age if age is not None else "",
                    "horizon": horizon, "model": model,
                    "actual": counts[target], "prediction": estimate,
                    "abs_error": abs(counts[target] - estimate)
                })
        records.append({"tick": tick, "zombies": count,
                        "control_active": int(tick >= shift_tick),
                        "alarm": int(tick in alarms)})
    post_alarms = [t for t in alarms if t >= shift_tick]
    return {
        "errors": errors, "alarm_ticks": alarms, "trajectory": records,
        "first_post_alarm_delay": (post_alarms[0] - shift_tick
                                   if post_alarms else None),
        "false_alarms": sum(t < shift_tick for t in alarms)
    }


BUCKETS = ((0, 10), (10, 25), (25, 50), (50, 10**6))


def summarize_age(errors, seed, arm, capacity):
    groups = defaultdict(list)
    for row in errors:
        if row["phase"] != "post":
            continue
        for low, high in BUCKETS:
            if low <= row["age"] < high:
                groups[(row["horizon"], row["model"], low, high)].append(row["abs_error"])
                break
    return [
        {"seed": seed, "arm": arm, "horizon": h, "model": model,
         "age_from": lo, "age_to": hi if hi < 10**6 else "rest",
         "n": len(vals), "mae": float(np.mean(vals)),
         "normalized_mae": float(np.mean(vals)) / capacity}
        for (h, model, lo, hi), vals in sorted(groups.items())
    ]


def paired_advantages(rows):
    """Compare post-control-window model MAEs within each seed, not ticks."""
    table = defaultdict(dict)
    for r in rows:
        key = (r["arm"], r["seed"], r["horizon"], r["age_from"], str(r["age_to"]))
        table[key][r["model"]] = r["mae"]
    advantages = defaultdict(dict)
    for (arm, seed, h, start, end), values in table.items():
        for competitor in ("adaptive_kalman", "blind_trend", "naive"):
            if competitor in values and "u_aware_trend" in values:
                # Positive => control-aware forecast has lower MAE.
                advantages[(arm, h, start, end, competitor)][seed] = (
                    values[competitor] - values["u_aware_trend"]
                )
    output = []
    for (arm, h, start, end, competitor), per_seed in sorted(advantages.items()):
        stats = bootstrap_mean(list(per_seed.values()))
        output.append({
            "arm": arm, "horizon": h, "age_from": start, "age_to": end,
            "competitor": competitor, "paired_seeds": stats["n_seeds"],
            "mae_advantage_of_u": stats["mean"],
            "ci95_low": stats["ci95_low"], "ci95_high": stats["ci95_high"]
        })
    return output


def run(input_dir, output_dir, horizons=(5,10,20), window=20,
        detector_warmup=25):
    input_dir = Path(input_dir)
    config = json.loads((input_dir / "config.json").read_text(encoding="utf-8"))
    shift = int(config["shift_tick"])
    capacity = int(config["agents"])
    seeds = [int(seed) for seed in config["seeds"]]
    arms = ["control"] + list(config["interventions"])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metric_rows, detection_rows, error_rows = [], [], []
    for arm in arms:
        for seed in seeds:
            path = input_dir / arm / f"population_seed_{seed}.csv"
            counts = read_history(path)
            result = evaluate_counts(counts, capacity, shift, horizons, window,
                                     detector_warmup)
            metric_rows.extend(summarize_age(result["errors"], seed, arm, capacity))
            error_rows.extend({"seed": seed, "arm": arm, **r}
                              for r in result["errors"])
            detection_rows.append({
                "seed": seed, "arm": arm, "shift_tick": shift,
                "false_alarms": result["false_alarms"],
                "detected_after_shift": int(result["first_post_alarm_delay"] is not None),
                "delay_ticks": (result["first_post_alarm_delay"]
                                if result["first_post_alarm_delay"] is not None else ""),
                "observation_count": len(counts),
            })
    comparisons = paired_advantages(metric_rows)
    write_csv(output_dir / "origin_errors.csv", error_rows)
    write_csv(output_dir / "adaptation_by_seed.csv", metric_rows)
    write_csv(output_dir / "u_advantages.csv", comparisons)
    write_csv(output_dir / "detector_outcomes.csv", detection_rows)
    meta = {
        "source": str(input_dir), "shift_tick": shift, "agents": capacity,
        "seeds": seeds, "arms": arms, "window": window,
        "horizons": list(horizons), "detector_warmup": detector_warmup,
        "control_signal": "Known at the change tick only to u_aware_trend; no future population access",
        "blind_detector": "Two-sided one-tick-difference CUSUM, calibrated before intervention",
        "limits": "Comparator is a reset-to-current-regime trend, NOT the true G or an identified response function",
    }
    (output_dir / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    lines = [
        "# Forecasting response to real zombie rule interventions", "",
        f"Input: {input_dir}; {len(seeds)} seeds; {capacity} agents; shift at tick {shift}.", "",
        "Online CUSUM sees counts only; u-aware trend is informed of the intervention tick.",
        "Both trend models use an identical fixed 8-step damped slope extrapolation.",
        "The u-aware model resets slope history at the known intervention tick.",
        "Its information advantage does NOT mean it has learned the generator G.", "",
        "## Change-point alarms", ""
    ]
    for arm in arms:
        results = [r for r in detection_rows if r["arm"] == arm]
        delays = [r["delay_ticks"] for r in results if r["detected_after_shift"]]
        lines.append(
            f"- {arm}: detected {len(delays)}/{len(results)}, "
            f"mean delay {float(np.mean(delays)):.2f} ticks"
            if delays else f"- {arm}: detected 0/{len(results)}, mean delay unavailable"
        )
        lines.append(f"  Pre-intervention false alarms: {sum(r['false_alarms'] for r in results)}.")
    lines += ["", "## Post-shift MAE advantages of known u_t (positive favors informed trend)", ""]
    for row in comparisons:
        if row["age_from"] not in (0, 10) or row["competitor"] not in ("blind_trend", "adaptive_kalman"):
            continue
        lines.append(
            f"- {row['arm']} h{row['horizon']} age {row['age_from']}-{row['age_to']} "
            f"vs {row['competitor']}: {row['mae_advantage_of_u']:+.3f} "
            f"[{row['ci95_low']:+.3f}, {row['ci95_high']:+.3f}], "
            f"{row['paired_seeds']} seeds"
        )
    lines += ["", "## Scientific cautions", "",
              "- Detection delay is reported alongside false alarms and control false positives.",
              "- Initial calibration must finish BEFORE intervention; missed detections stay missing.",
              "- Interventions may or may not induce detectable changes in zombie counts.",
              "- All models use observed history through their origin tick only.",
              "- Cross-intervention-origin forecasts are excluded from evaluation.",
              "- Overlapping errors are aggregated within seed before bootstrap intervals.",
              "- These seed-level intervals are exploratory and uncorrected for multiple comparisons.",
              "- A known intervention signal is NOT an oracle for the population dynamics.",
              "- Different game arms may use different random draws after intervention.", ""]
    (output_dir / "RESPONSE_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved adaptation and detector results to {output_dir}")
    print("\n".join(lines[:27]))
    return {"detector": detection_rows, "metrics": metric_rows, "comparisons": comparisons}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default="results/true_dynamics")
    p.add_argument("--output", default="results/response_lab")
    p.add_argument("--horizons", type=int, nargs="+", default=[5,10,20])
    p.add_argument("--window", type=int, default=20)
    p.add_argument("--warmup", type=int, default=25)
    args = p.parse_args(argv)
    run(args.input, args.output, args.horizons, args.window, args.warmup)


if __name__ == "__main__":
    main()

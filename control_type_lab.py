"""Evaluate whether *which* game rule changed adds predictive information.

Three trained linear forecasters share the same inputs/architecture/regularizer:
  blind: population history alone
  timing: history + the fact/time an intervention was announced
  typed: history + time + signed intervention type/magnitude u_t

Models fit on train simulation seeds only; validation chooses a single ridge
penalty per information level and horizon; test seeds are untouched until
selection is frozen. Test predictions are never used to choose a model.
Unlike previous response_lab's heuristic, u_t here enters a trained model.

Input: trajectories produced by dynamics_lab.py, all intervention arms.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from forecasting import SlidingWindowAdaptiveKalman
from holdout_validation import split_seeds
from research_report import bootstrap_mean
from research_lab import write_csv
from response_lab import read_history

ARMS = ("control", "zombie_speed_x2", "zombie_speed_half", "zombie_bite_x2")
LEVELS = ("blind", "timing", "typed")
PENALTIES = (0.01, 0.1, 1.0, 10.0)
# Physical multiplier relative to unchanged control.
SIGNALS = {
    "control": (0.0, 0.0),
    "zombie_speed_x2": (1.0, 0.0),
    "zombie_speed_half": (-0.5, 0.0),
    "zombie_bite_x2": (0.0, 1.0),
}


def feature_vector(series, tick, capacity, shift_tick, arm, level, window):
    """Compute a fixed input vector using only observations through tick."""
    if tick < window - 1 or level not in LEVELS or arm not in SIGNALS:
        raise ValueError("Invalid forecast feature request")
    recent = np.asarray(series[tick-window+1:tick+1], dtype=float)
    diffs = np.diff(recent)
    first = np.mean(np.diff(recent[: max(2, window//2)]))
    last = np.mean(np.diff(recent[-max(2,window//2):]))
    # Population and first-difference terms are normalized by capacity.
    basic = [
        series[tick] / capacity,
        recent[0] / capacity,
        float(np.mean(recent)) / capacity,
        float(np.std(recent)) / capacity,
        float(np.mean(diffs)) * 100 / capacity,
        float(np.std(diffs)) * 100 / capacity,
        float(first) * 100 / capacity,
        float(last) * 100 / capacity,
    ]
    if level == "blind":
        return np.asarray(basic)
    # Not a secret simulator clock: this indicates that a known intervention
    # actually occurred and how long it has been active.
    active = arm != "control" and tick >= shift_tick
    age = (tick - shift_tick) if active else 0
    timing = [float(active), min(age, 50)/50 if active else 0.,
              1 / (1 + age/10) if active else 0.]
    if level == "timing":
        return np.asarray(basic + timing)
    speed, bite = SIGNALS[arm] if active else (0., 0.)
    # Interactions make control magnitude and how long it has acted usable
    # while preserving an identical linear hypothesis class.
    return np.asarray(basic + timing + [
        speed, bite, speed*timing[1], bite*timing[1],
        speed*basic[4], bite*basic[4],
    ])


class RegularizedControlModel:
    def __init__(self, penalty):
        self.penalty = float(penalty)
        self.weights = None

    def fit(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        design = np.column_stack([np.ones(len(x)), x])
        reg = np.eye(design.shape[1]) * self.penalty
        reg[0,0] = 0
        self.weights = np.linalg.solve(design.T @ design + reg,
                                       design.T @ y)
        return self

    def predict(self, vector):
        if self.weights is None:
            raise ValueError("Model must be trained")
        return float(np.r_[1., vector] @ self.weights)


def load_dataset(folder):
    folder = Path(folder)
    config = json.loads((folder/"config.json").read_text(encoding="utf-8"))
    seeds = [int(s) for s in config["seeds"]]
    arms = ["control"] + list(config["interventions"])
    if set(arms) != set(ARMS) or len(seeds) != len(set(seeds)):
        raise ValueError("Expected four research arms and unique seed IDs")
    history = {}
    capacity = int(config["agents"])
    for seed in seeds:
        for arm in arms:
            counts = read_history(folder/arm/f"population_seed_{seed}.csv")
            if len(counts) <= int(config["shift_tick"]):
                raise ValueError("History ends before intervention")
            if any(not 0 <= c <= capacity for c in counts):
                raise ValueError("Population counts outside fixed capacity")
            history[(seed, arm)] = counts
    return config, history


def examples(history, seeds, horizon, capacity, shift, level, window):
    features, labels = [], []
    for seed in seeds:
        for arm in ARMS:
            counts = history[(seed, arm)]
            # Pre-intervention models are not compared; the goal is to
            # assess response *after* the control has taken effect.
            for tick in range(max(shift,window-1), len(counts)-horizon):
                features.append(feature_vector(
                    counts,tick,capacity,shift,arm,level,window))
                labels.append(100 * (counts[tick+horizon]-counts[tick])/capacity)
    if not features:
        raise ValueError("No matured post-intervention forecasts")
    return np.asarray(features), np.asarray(labels)


def score(history, seeds, models, capacity, shift, window, horizons):
    rows = []
    for seed in seeds:
        for arm in ARMS:
            counts = history[(seed, arm)]
            kf = SlidingWindowAdaptiveKalman(window=window, capacity=capacity)
            for value in counts[:max(shift,window-1)]:
                kf.update(value)
            groups = defaultdict(list)
            for tick in range(max(shift,window-1), len(counts)):
                kf.update(counts[tick])
                for horizon in horizons:
                    target = tick+horizon
                    if target >= len(counts):
                        continue
                    predictions = {
                        "naive": float(counts[tick]),
                        "adaptive_kalman": float(kf.predict(horizon)[-1]),
                    }
                    for level in LEVELS:
                        x = feature_vector(counts,tick,capacity,shift,arm,level,window)
                        delta = models[(level,horizon)].predict(x)
                        predictions[level] = float(np.clip(
                            counts[tick]+delta*capacity/100,0,capacity))
                    for name, pred in predictions.items():
                        groups[(horizon,name)].append(abs(counts[target]-pred))
            for (horizon, name), values in sorted(groups.items()):
                rows.append({
                    "seed": seed, "arm": arm, "horizon": horizon,
                    "model": name, "n": len(values), "mae": float(np.mean(values)),
                    "normalized_mae": float(np.mean(values))/capacity
                })
    return rows


def fit_candidates(history, train_seeds, capacity, shift, window, horizons):
    trained = {}
    for horizon in horizons:
        for level in LEVELS:
            x,y = examples(history,train_seeds,horizon,capacity,shift,level,window)
            for alpha in PENALTIES:
                trained[(level,horizon,alpha)] = RegularizedControlModel(alpha).fit(x,y)
    return trained


def choose(validation_rows):
    """Selection is within each information level/horizon, only on validation."""
    groups=defaultdict(list)
    for r in validation_rows:
        if r["model"] in LEVELS:
            groups[(r["model"],r["horizon"],r["alpha"])].append(r["normalized_mae"])
    chosen = {}
    for level,horizon in sorted({(r["model"],r["horizon"])
                                 for r in validation_rows if r["model"] in LEVELS}):
        candidates = [(float(np.mean(vals)),alpha)
                      for (name,h,a),vals in groups.items()
                      if name==level and h==horizon for alpha in [a]]
        chosen[(level,horizon)] = min(candidates)[1]
    return chosen


def compare_levels(rows):
    indexed=defaultdict(dict)
    for r in rows:
        indexed[(r["seed"],r["arm"],r["horizon"])][r["model"]]=r["mae"]
    differences=defaultdict(list)
    for (_,arm,horizon),values in indexed.items():
        for left,right in (("typed","blind"),("typed","timing"),
                           ("typed","adaptive_kalman"),("typed","naive"),
                           ("timing","blind")):
            if left in values and right in values:
                differences[(arm,horizon,left,right)].append(values[right]-values[left])
    output=[]
    for (arm,h,left,right),deltas in sorted(differences.items()):
        stat=bootstrap_mean(deltas)
        output.append({
            "arm":arm,"horizon":h,"candidate":left,"comparator":right,
            "paired_seeds":stat["n_seeds"],
            "mae_advantage":stat["mean"],"ci95_low":stat["ci95_low"],
            "ci95_high":stat["ci95_high"]
        })
    return output


def run(source, output, window=20, horizons=(5,10,20), split_seed=2026):
    config,history=load_dataset(source)
    if window<3 or not horizons or min(horizons)<1 or len(set(horizons))!=len(horizons):
        raise ValueError("Invalid window or horizon list")
    split=split_seeds(config["seeds"], seed=split_seed)
    capacity=int(config["agents"])
    shift=int(config["shift_tick"])
    if window>shift:
        raise ValueError("Observation window cannot exceed shift tick")
    trained=fit_candidates(history,split["train"],capacity,shift,window,horizons)
    # The scoring function intentionally accepts all three model families;
    # one validation pass per ridge penalty is used to select the penalty.
    validation_candidates=[]
    for alpha in PENALTIES:
        choices={(level,h):trained[(level,h,alpha)]
                 for level in LEVELS for h in horizons}
        for row in score(history,split["validation"],choices,capacity,shift,window,horizons):
            if row["model"] in LEVELS:
                validation_candidates.append({**row,"alpha":alpha})
    selected=choose(validation_candidates)
    final={(level,h):trained[(level,h,selected[(level,h)])]
           for level in LEVELS for h in horizons}
    validation=score(history,split["validation"],final,capacity,shift,window,horizons)
    # The held-out test is accessed only after all alpha choices are frozen.
    test=score(history,split["test"],final,capacity,shift,window,horizons)
    comparisons=compare_levels(test)
    dest=Path(output)
    dest.mkdir(parents=True,exist_ok=True)
    write_csv(dest/"validation_by_seed.csv",validation)
    write_csv(dest/"test_by_seed.csv",test)
    write_csv(dest/"test_paired_advantages.csv",comparisons)
    meta={
        "source":str(source),"agents":capacity,"shift_tick":shift,
        "seeds":split,"horizons":list(horizons),"window":window,
        "ridge_penalties":list(PENALTIES),
        "validation_chosen_penalties": {
            f"{level}_h{h}":selected[(level,h)] for level in LEVELS for h in horizons},
        "information_levels":{
            "blind":"only observed population history",
            "timing":"history and knowledge that/when intervention became active",
            "typed":"history, intervention timing, parameter type and signed magnitude"
        },
        "warning":"Control signal does not give future counts or exact nonlinear generator G"
    }
    (dest/"config.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    lines=["# Type/magnitude-aware forecasting — held-out results","",
           f"{capacity} agents; true dynamics change at tick {shift}; "
           f"{len(split['train'])}/{len(split['validation'])}/{len(split['test'])} seeds "
           "for training/validation/test.","",
           "All model parameters trained on training seeds; ridge penalty selected using "
           "validation only. Held-out seeds were scored after model selection.",
           "Positive advantage indicates the named candidate has lower MAE.","",
           "## Held-out paired seed-level MAE differences","",
           "| Arm | Horizon | Candidate | Comparator | MAE advantage | 95% seed bootstrap interval |",
           "| --- | ---: | --- | --- | ---: | --- |"]
    for row in comparisons:
        lines.append(
            f"| {row['arm']} | {row['horizon']} | {row['candidate']} | {row['comparator']} "
            f"| {row['mae_advantage']:+.3f} "
            f"| [{row['ci95_low']:+.3f}, {row['ci95_high']:+.3f}] |")
    lines += ["","## Limitations","",
              "- Actual simulator mechanics are intervened on, not merely the sensor.",
              "- The typed model sees the control's type and magnitude at intervention time.",
              "- It learns a linear response approximation; this does not identify G.",
              "- Control and intervention arms diverge in RNG draws after their change.",
              "- Only independent seeds, not overlapping forecast origins, are bootstrap units.",
              "- Intervals are exploratory, uncorrected for multiple comparisons.",
              "- Unchanged control rows check for information leakage and unwanted advantages.",
              "- All test comparisons are diagnostic; test seeds never select hyperparameters.",""]
    (dest/"TYPE_AWARE_REPORT.md").write_text("\n".join(lines),encoding="utf-8")
    print(f"Saved held-out type-aware comparison to {dest}")
    print(f"Seed split: { {k:len(v) for k,v in split.items()} }")
    for r in comparisons:
        if r["arm"]=="zombie_speed_x2" and r["candidate"]=="typed" and r["comparator"] in ("blind","timing"):
            print(f"speed x2 horizon={r['horizon']} vs {r['comparator']}: "
                  f"{r['mae_advantage']:+.3f} [{r['ci95_low']:+.3f},{r['ci95_high']:+.3f}]")
    return {"split":split,"validation":validation,"test":test,"comparisons":comparisons}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",default="results/typed_dynamics")
    p.add_argument("--output",default="results/typed_forecasts")
    p.add_argument("--window",type=int,default=20)
    p.add_argument("--horizons",type=int,nargs="+",default=[5,10,20])
    p.add_argument("--split-seed",type=int,default=2026)
    args=p.parse_args(argv)
    run(args.input,args.output,args.window,args.horizons,args.split_seed)


if __name__=="__main__":
    main()

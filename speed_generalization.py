"""Unseen physical speed-multiplier generalization experiment.

Known train/validation multipliers: 0.5, 1.0, 2.0.
Never-used-in-training test multipliers: 0.75, 1.5.
Seeds are ALSO disjoint across train, validation and final test.

No live-game changes: the headless simulator applies a physical speed change
at the configured intervention tick; newly converted zombies inherit it.
The model observes population history and, optionally, the *numeric* control.
No target value or future game state is passed to the model.

Example:
  py speed_generalization.py --agents 200 --ticks 160 --seeds 201 202 203 204 205 206 207 208 209 210 211 212 213 214 215 216 217 218 219 220 221 222 223 224 225 226 227 228 229 230
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiment_runner import run_simulation
from forecasting import SlidingWindowAdaptiveKalman
from holdout_validation import split_seeds
from control_type_lab import RegularizedControlModel, PENALTIES
from research_lab import write_csv
from research_report import bootstrap_mean

TRAIN_SPEEDS = (0.5, 1.0, 2.0)
TEST_SPEEDS = (0.75, 1.5)
LEVELS = ("blind", "announced", "numeric")


def check_design(train_speeds, test_speeds, window, shift_tick, ticks, horizons):
    if (not train_speeds or not test_speeds or
            len(set(train_speeds)) != len(train_speeds) or
            len(set(test_speeds)) != len(test_speeds) or
            set(train_speeds) & set(test_speeds)):
        raise ValueError("Train and test physical multipliers must be distinct")
    if any(not 0.25 <= m <= 3.0 for m in (*train_speeds, *test_speeds)):
        raise ValueError("Multipliers must remain within physical bounds")
    if window < 3 or not window <= shift_tick < ticks:
        raise ValueError("Require window>=3 and window<=shift_tick<ticks")
    if not horizons or len(set(horizons)) != len(horizons) or min(horizons) < 1:
        raise ValueError("Horizons must be distinct positive integers")


def vector(counts, tick, capacity, window, shift_tick, multiplier, level):
    """Input from timestamps <= tick; numeric control is known after change."""
    if level not in LEVELS or tick < window-1:
        raise ValueError("Invalid forecast origin or model information level")
    values = np.asarray(counts[tick-window+1:tick+1], dtype=float)
    increments = np.diff(values)
    half = max(2, window//2)
    base = [
        values[-1]/capacity,
        values[0]/capacity,
        np.mean(values)/capacity,
        np.std(values)/capacity,
        100*np.mean(increments)/capacity,
        100*np.std(increments)/capacity,
        100*np.mean(np.diff(values[:half]))/capacity,
        100*np.mean(np.diff(values[-half:]))/capacity,
    ]
    if level == "blind":
        return np.asarray(base, dtype=float)
    active = tick >= shift_tick
    age = tick-shift_tick if active else 0
    timed = [float(active), min(age, 50)/50 if active else 0.0,
             1/(1+age/10) if active else 0.0]
    if level == "announced":
        return np.asarray(base+timed, dtype=float)
    delta = (multiplier-1.0) if active else 0.0
    # Smooth real-valued control interactions allow interpolation at unseen m.
    numeric = [delta, delta*timed[1], delta*timed[2],
               delta*base[0], delta*base[4]]
    return np.asarray(base+timed+numeric, dtype=float)


def simulate(agents, ticks, shift_tick, split, output):
    """Generate only known multipliers on development seeds and unseen on test."""
    histories = {}
    run_rows = []
    output = Path(output)
    for partition, ids in split.items():
        speeds = TEST_SPEEDS if partition == "test" else TRAIN_SPEEDS
        for seed in ids:
            for speed in speeds:
                history, duration = run_simulation(
                    agents, ticks, seed, shift_tick=shift_tick,
                    speed_multiplier=speed
                )
                counts = [int(row["zombies"]) for row in history]
                histories[(partition, seed, speed)] = counts
                sub = output/"histories"/partition/f"speed_{speed:g}"
                sub.mkdir(parents=True, exist_ok=True)
                write_csv(sub/f"population_seed_{seed}.csv", history)
                run_rows.append({
                    "partition": partition, "seed": seed, "speed_multiplier": speed,
                    "ticks_requested": ticks, "ticks_observed": len(counts)-1,
                    "final_zombies": counts[-1],
                    "runtime_seconds": round(duration,5)
                })
                print(f"{partition} seed={seed} speed={speed:g} ticks={len(counts)-1}")
    return histories, run_rows


def training_pairs(histories, partition, ids, speeds, horizon, capacity,
                   window, shift_tick, level):
    data, labels = [], []
    for seed in ids:
        for speed in speeds:
            counts = histories[(partition, seed, speed)]
            for tick in range(shift_tick, len(counts)-horizon):
                data.append(vector(counts,tick,capacity,window,shift_tick,speed,level))
                labels.append(100*(counts[tick+horizon]-counts[tick])/capacity)
    if not data:
        raise ValueError("No completed, post-shift training examples")
    return np.asarray(data), np.asarray(labels)


def fit_models(histories, split, capacity, window, shift_tick, horizons):
    fitted = {}
    for level in LEVELS:
        for horizon in horizons:
            x,y = training_pairs(histories,"train",split["train"],TRAIN_SPEEDS,
                                 horizon,capacity,window,shift_tick,level)
            for penalty in PENALTIES:
                fitted[(level,horizon,penalty)] = RegularizedControlModel(penalty).fit(x,y)
    return fitted


def evaluate(histories, partition, seeds, speeds, models, capacity, window,
             shift_tick, horizons):
    """Each model sees identical histories; test labels used only for scoring."""
    rows = []
    for seed in seeds:
        for speed in speeds:
            counts = histories[(partition,seed,speed)]
            filter_ = SlidingWindowAdaptiveKalman(window=window,capacity=capacity)
            for tick in range(len(counts)):
                filter_.update(counts[tick])
                if tick < shift_tick:
                    continue
                errors = defaultdict(list) if tick == shift_tick else errors
                for horizon in horizons:
                    target = tick+horizon
                    if target >= len(counts):
                        continue
                    forecasts = {
                        "persistence": float(counts[tick]),
                        "adaptive_kalman": float(filter_.predict(horizon)[-1])
                    }
                    for level in LEVELS:
                        x=vector(counts,tick,capacity,window,shift_tick,speed,level)
                        change=models[(level,horizon)].predict(x)
                        forecasts[level]=float(np.clip(
                            counts[tick]+change*capacity/100, 0, capacity))
                    for name,pred in forecasts.items():
                        errors[(horizon,name)].append(abs(counts[target]-pred))
            for (horizon,name),err in sorted(errors.items()):
                rows.append({
                    "partition": partition, "seed": seed, "speed_multiplier": speed,
                    "horizon": horizon, "model": name, "n": len(err),
                    "mae": float(np.mean(err)),
                    "normalized_mae": float(np.mean(err))/capacity,
                })
    return rows


def pick_penalties(histories, split, fitted, capacity, window, shift_tick, horizons):
    diagnostics = []
    for penalty in PENALTIES:
        chosen = {(level,h):fitted[(level,h,penalty)]
                  for level in LEVELS for h in horizons}
        for row in evaluate(histories,"validation",split["validation"],
                            TRAIN_SPEEDS,chosen,capacity,window,shift_tick,horizons):
            if row["model"] in LEVELS:
                diagnostics.append({**row,"penalty":penalty})
    groups=defaultdict(list)
    for row in diagnostics:
        groups[(row["model"],row["horizon"],row["penalty"])].append(row["normalized_mae"])
    selected={}
    for level in LEVELS:
        for horizon in horizons:
            options = [(float(np.mean(values)),penalty)
                       for (name,h,penalty),values in groups.items()
                       if name==level and h==horizon]
            if not options:
                raise ValueError("No validation candidates")
            selected[(level,horizon)]=min(options)[1]
    return selected, diagnostics


def compare(rows):
    """Bootstrap independent test seeds, never overlapping rolling ticks."""
    samples=defaultdict(dict)
    for row in rows:
        key=(row["speed_multiplier"],row["horizon"],row["seed"])
        samples[key][row["model"]]=row["mae"]
    paired=defaultdict(list)
    for (speed,horizon,_), models in samples.items():
        for candidate, comparator in (
            ("numeric","blind"),("numeric","announced"),
            ("numeric","adaptive_kalman"),("numeric","persistence"),
            ("announced","blind")
        ):
            if candidate in models and comparator in models:
                paired[(speed,horizon,candidate,comparator)].append(
                    models[comparator]-models[candidate])
    results=[]
    for (speed,horizon,candidate,comparator), differences in sorted(paired.items()):
        stats=bootstrap_mean(differences,draws=3000,seed=2026)
        results.append({
            "speed_multiplier":speed,"horizon":horizon,
            "candidate":candidate,"comparator":comparator,
            "test_seeds":stats["n_seeds"],"mae_advantage":stats["mean"],
            "ci95_low":stats["ci95_low"],"ci95_high":stats["ci95_high"]
        })
    return results


def run(output="results/unseen_speed", agents=200, ticks=160,
        seeds=tuple(range(201,231)), shift_tick=80, window=20,
        horizons=(5,10,20), split_seed=2026):
    check_design(TRAIN_SPEEDS,TEST_SPEEDS,window,shift_tick,ticks,horizons)
    if agents < 3 or len(set(seeds)) != len(seeds) or len(seeds) < 5:
        raise ValueError("Require distinct independent simulation seeds")
    split=split_seeds(seeds,seed=split_seed)
    root=Path(output)
    root.mkdir(parents=True,exist_ok=True)
    histories,manifest=simulate(agents,ticks,shift_tick,split,root)
    fitted=fit_models(histories,split,agents,window,shift_tick,horizons)
    penalties,diagnostics=pick_penalties(histories,split,fitted,agents,window,
                                         shift_tick,horizons)
    final={(level,h):fitted[(level,h,penalties[(level,h)])]
           for level in LEVELS for h in horizons}
    validation=evaluate(histories,"validation",split["validation"],TRAIN_SPEEDS,
                        final,agents,window,shift_tick,horizons)
    # The unseen speed trajectories and seed group are touched for model scoring
    # only AFTER training and validation selections have been fixed.
    test=evaluate(histories,"test",split["test"],TEST_SPEEDS,
                  final,agents,window,shift_tick,horizons)
    effects=compare(test)
    write_csv(root/"run_manifest.csv",manifest)
    write_csv(root/"validation_candidates.csv",diagnostics)
    write_csv(root/"validation_by_seed.csv",validation)
    write_csv(root/"unseen_test_by_seed.csv",test)
    write_csv(root/"unseen_test_advantages.csv",effects)
    config={
        "agents":agents,"ticks":ticks,"shift_tick":shift_tick,"window":window,
        "horizons":list(horizons),"train_speeds":list(TRAIN_SPEEDS),
        "unseen_test_speeds":list(TEST_SPEEDS),"seeds":split,
        "selected_penalties":{f"{level}_h{h}":penalties[(level,h)]
                              for level in LEVELS for h in horizons},
        "protocol":"Train known multipliers on train seeds; choose penalty on known multipliers and validation seeds; test only unseen multipliers on disjoint test seeds.",
        "warning":"Interpolation in a stochastic multi-agent simulator is not identification of the generator G."
    }
    (root/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    report=[
        "# Unseen zombie-speed control generalization","",
        f"Agents: {agents}; change at tick {shift_tick}; window {window}; "
        f"horizons {list(horizons)}.","",
        f"Known multipliers during fit/selection: {TRAIN_SPEEDS}. "
        f"Unseen physical multipliers on independent test seeds: {TEST_SPEEDS}.",
        f"Seed partitions: train {len(split['train'])}, validation "
        f"{len(split['validation'])}, test {len(split['test'])}.","",
        "Positive MAE advantage means the candidate has *lower* error than comparator.","",
        "| Unseen speed | Horizon | Candidate | Comparator | MAE advantage | Exploratory 95% seed-bootstrap CI |",
        "| ---: | ---: | --- | --- | ---: | --- |",
    ]
    for e in effects:
        report.append(
            f"| {e['speed_multiplier']:.2f}× | {e['horizon']} | {e['candidate']} | {e['comparator']} "
            f"| {e['mae_advantage']:+.3f} | [{e['ci95_low']:+.3f}, {e['ci95_high']:+.3f}] |")
    report += ["","## Interpretation limits","",
               "- Both seed IDs and tested speed strengths are held out from model selection.",
               "- Numeric controls are observed at the change tick, never future population targets.",
               "- Different models receive unequal input information by design.",
               "- The training speed range covers both test multipliers; this is *interpolation*, not extrapolation.",
               "- Only aggregate zombie counts are forecast; full agent-state transition G is not identified.",
               "- Seed-level uncertainty resamples six independent test trajectories, not overlapping rolling forecast errors.",
               "- Multiple exploratory comparisons are not corrected for multiple testing.",
               "- Control-induced runs may diverge in RNG consumption after the intervention.",
               "- Results do not authorize changing the live GUI or Owen's learner.",""]
    (root/"UNSEEN_SPEED_REPORT.md").write_text("\n".join(report),encoding="utf-8")
    print("\n".join(report[:min(22,len(report))]))
    return {"split":split,"test":test,"effects":effects,"manifest":manifest,
            "penalties":penalties}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agents",type=int,default=200)
    p.add_argument("--ticks",type=int,default=160)
    p.add_argument("--seeds",nargs="+",type=int,default=list(range(201,231)))
    p.add_argument("--shift-tick",type=int,default=80)
    p.add_argument("--window",type=int,default=20)
    p.add_argument("--horizons",nargs="+",type=int,default=[5,10,20])
    p.add_argument("--output",default="results/unseen_speed")
    args=p.parse_args(argv)
    run(args.output,args.agents,args.ticks,args.seeds,args.shift_tick,
        args.window,args.horizons)


if __name__=="__main__":
    main()

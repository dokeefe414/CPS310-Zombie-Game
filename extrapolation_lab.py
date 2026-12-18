"""Out-of-range speed extrapolation and finite-difference response study.

Fit only on 0.5x, 1.0x, 2.0x with disjoint training/validation seeds.
Evaluate 0.35x and 2.5x with fresh held-out seeds, along with 0.30/0.40
and 2.40/2.60 paired trajectories for local finite differences.

Important: matched-seed finite differences in a stochastic agent-based game
are *empirical paired response estimates*, not pathwise derivatives of G.
No live gameplay or original forecasting algorithms are changed.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiment_runner import run_simulation
from holdout_validation import split_seeds
from control_type_lab import RegularizedControlModel, PENALTIES
from speed_generalization import vector, LEVELS, TRAIN_SPEEDS
from forecasting import SlidingWindowAdaptiveKalman
from research_lab import write_csv
from research_report import bootstrap_mean

OUTSIDE = (0.35, 2.5)
NEIGHBORS = {0.35:(0.30,0.40), 2.5:(2.40,2.60)}


def validate_design(agents, ticks, shift, window, horizons, seeds):
    if agents < 3 or ticks < 5 or not window >= 3 or not window <= shift < ticks:
        raise ValueError("Invalid agent, tick, shift, or window configuration")
    if not horizons or len(set(horizons)) != len(horizons) or min(horizons) < 1:
        raise ValueError("Horizons must be distinct positive integers")
    if len(set(seeds)) != len(seeds) or len(seeds) < 5:
        raise ValueError("Use at least five distinct simulation seeds")
    all_test = set(OUTSIDE) | {v for pair in NEIGHBORS.values() for v in pair}
    if set(TRAIN_SPEEDS) & all_test:
        raise ValueError("Extrapolation controls must not occur in development")
    if any(0.5 <= m <= 2.0 for m in all_test):
        raise ValueError("Test controls must lie outside training range [0.5,2.0]")


def generate(agents, ticks, shift, splits, output):
    """Physically intervene; no held-out trajectory used for training/tuning."""
    output = Path(output)
    histories = {}
    manifest = []
    for partition, seed_ids in splits.items():
        strengths = (TRAIN_SPEEDS if partition != "test"
                     else tuple(sorted(set(OUTSIDE) | {
                         v for pair in NEIGHBORS.values() for v in pair})))
        for seed in seed_ids:
            for strength in strengths:
                history, seconds = run_simulation(
                    agents, ticks, seed, shift_tick=shift,
                    speed_multiplier=strength)
                counts = [int(row["zombies"]) for row in history]
                histories[(partition, seed, strength)] = counts
                folder = output/"histories"/partition/f"speed_{strength:g}"
                folder.mkdir(parents=True,exist_ok=True)
                write_csv(folder/f"population_seed_{seed}.csv",history)
                manifest.append({
                    "partition":partition,"seed":seed,"speed_multiplier":strength,
                    "ticks_completed":len(counts)-1,"final_zombies":counts[-1],
                    "wall_seconds":round(seconds,5)
                })
                print(f"{partition} seed={seed} speed={strength:g} ticks={len(counts)-1}")
    return histories, manifest


def fit_models(histories, splits, agents, shift, window, horizons):
    models={}
    for horizon in horizons:
        for level in LEVELS:
            features, targets = [], []
            for seed in splits["train"]:
                for speed in TRAIN_SPEEDS:
                    counts=histories[("train",seed,speed)]
                    for origin in range(shift,len(counts)-horizon):
                        features.append(vector(counts,origin,agents,window,shift,speed,level))
                        targets.append(100*(counts[origin+horizon]-counts[origin])/agents)
            if not features:
                raise ValueError("No matured training targets")
            x,y=np.asarray(features),np.asarray(targets)
            for penalty in PENALTIES:
                models[(level,horizon,penalty)] = RegularizedControlModel(penalty).fit(x,y)
    return models


def forecast(models, counts, origin, strength, agents, shift, window, horizon,
             kf_prediction):
    preds={
        "persistence":float(counts[origin]),
        "adaptive_kalman":float(kf_prediction)
    }
    for level in LEVELS:
        delta=models[(level,horizon)].predict(
            vector(counts,origin,agents,window,shift,strength,level))
        preds[level]=float(np.clip(counts[origin]+agents*delta/100,0,agents))
    return preds


def evaluate(histories,partition,seeds,strengths,models,agents,shift,window,horizons,
             retain_predictions=False):
    rows=[]
    predictions={}
    for seed in seeds:
        for strength in strengths:
            counts=histories[(partition,seed,strength)]
            kalman=SlidingWindowAdaptiveKalman(window=window,capacity=agents)
            error_groups=defaultdict(list)
            for origin, count in enumerate(counts):
                kalman.update(count)
                if origin < shift:
                    continue
                for horizon in horizons:
                    target=origin+horizon
                    if target >= len(counts):
                        continue
                    pred=forecast(models,counts,origin,strength,agents,shift,window,
                                  horizon,kalman.predict(horizon)[-1])
                    for name,value in pred.items():
                        error_groups[(horizon,name)].append(abs(counts[target]-value))
                        if retain_predictions:
                            predictions[(seed,strength,origin,horizon,name)]=value
            for (horizon,name),err in sorted(error_groups.items()):
                rows.append({
                    "partition":partition,"seed":seed,
                    "speed_multiplier":strength,"horizon":horizon,
                    "model":name,"n":len(err),"mae":float(np.mean(err)),
                    "normalized_mae":float(np.mean(err))/agents
                })
    return rows,predictions


def choose_validation_penalties(histories,splits,fitted,agents,shift,window,horizons):
    candidates=[]
    for alpha in PENALTIES:
        selected_models={(level,h):fitted[(level,h,alpha)]
                         for level in LEVELS for h in horizons}
        rows,_=evaluate(histories,"validation",splits["validation"],TRAIN_SPEEDS,
                        selected_models,agents,shift,window,horizons)
        candidates.extend({**r,"penalty":alpha} for r in rows if r["model"] in LEVELS)
    grouped=defaultdict(list)
    for row in candidates:
        grouped[(row["model"],row["horizon"],row["penalty"])].append(row["normalized_mae"])
    choices={}
    for level in LEVELS:
        for h in horizons:
            options=[(float(np.mean(vals)),penalty)
                     for (name,horizon,penalty),vals in grouped.items()
                     if name==level and horizon==h]
            choices[(level,h)]=min(options)[1]
    return choices,candidates


def summarize_model_advantages(rows):
    paired=defaultdict(dict)
    for r in rows:
        paired[(r["seed"],r["speed_multiplier"],r["horizon"])][r["model"]]=r["mae"]
    groups=defaultdict(list)
    for (seed,strength,h),scores in paired.items():
        for baseline in ("blind","announced","adaptive_kalman","persistence"):
            if "numeric" in scores and baseline in scores:
                groups[(strength,h,baseline)].append(scores[baseline]-scores["numeric"])
    output=[]
    for (strength,h,baseline),values in sorted(groups.items()):
        stats=bootstrap_mean(values,draws=2000,seed=2026)
        output.append({"speed_multiplier":strength,"horizon":h,
                       "competitor":baseline,"n_seeds":stats["n_seeds"],
                       "numeric_mae_advantage":stats["mean"],
                       "ci95_low":stats["ci95_low"],"ci95_high":stats["ci95_high"]})
    return output


def sensitivity(histories, predictions, seeds, horizons, shift, ages=(0,10,20,35)):
    """Compare finite differences on two matched-seed, independently simulated paths.

    Total-response derivative includes both different observed past histories
    and the model's direct input response. It is NOT a partial derivative
    with held-fixed simulator state or an identified Jacobian of G.
    """
    out=[]
    for center, (low,high) in NEIGHBORS.items():
        delta=high-low
        for h in horizons:
            for age in ages:
                origin=shift+age
                for seed in seeds:
                    left=histories[("test",seed,low)]
                    right=histories[("test",seed,high)]
                    target=origin+h
                    if target >= min(len(left),len(right)):
                        continue
                    actual_slope=(right[target]-left[target])/delta
                    for name in ("blind","announced","numeric","persistence","adaptive_kalman"):
                        key_lo=(seed,low,origin,h,name)
                        key_hi=(seed,high,origin,h,name)
                        if key_lo not in predictions or key_hi not in predictions:
                            continue
                        model_slope=(predictions[key_hi]-predictions[key_lo])/delta
                        out.append({
                            "seed":seed,"center_speed":center,"low_speed":low,
                            "high_speed":high,"origin_age":age,"horizon":h,
                            "model":name,"realized_finite_difference":actual_slope,
                            "predicted_finite_difference":model_slope,
                            "abs_sensitivity_error":abs(model_slope-actual_slope),
                            "direction_match":int(
                                (model_slope>0 and actual_slope>0)
                                or (model_slope<0 and actual_slope<0)
                                or (model_slope==0 and actual_slope==0))
                        })
    aggregate=defaultdict(list)
    for row in out:
        aggregate[(row["center_speed"],row["origin_age"],
                   row["horizon"],row["model"])].append(row)
    summary=[]
    for (center,age,h,name),records in sorted(aggregate.items()):
        summary.append({
            "center_speed":center,"origin_age":age,"horizon":h,"model":name,
            "n_seeds":len(records),
            "mean_realized_sensitivity":float(np.mean([
                r["realized_finite_difference"] for r in records])),
            "mean_predicted_sensitivity":float(np.mean([
                r["predicted_finite_difference"] for r in records])),
            "mean_abs_sensitivity_error":float(np.mean([
                r["abs_sensitivity_error"] for r in records])),
            "direction_agreement":float(np.mean([r["direction_match"] for r in records]))
        })
    return out,summary


def run(output="results/extrapolation",agents=200,ticks=160,
        seeds=tuple(range(301,331)),shift_tick=80,window=20,
        horizons=(5,10,20),split_seed=2026):
    validate_design(agents,ticks,shift_tick,window,horizons,seeds)
    splits=split_seeds(seeds,seed=split_seed)
    root=Path(output)
    root.mkdir(parents=True,exist_ok=True)
    histories,manifest=generate(agents,ticks,shift_tick,splits,root)
    fitted=fit_models(histories,splits,agents,shift_tick,window,horizons)
    selection,validation_candidates=choose_validation_penalties(
        histories,splits,fitted,agents,shift_tick,window,horizons)
    final={(level,h):fitted[(level,h,selection[(level,h)])]
           for level in LEVELS for h in horizons}
    validation,_=evaluate(histories,"validation",splits["validation"],TRAIN_SPEEDS,
                          final,agents,shift_tick,window,horizons)
    test_strengths=tuple(sorted(set(OUTSIDE) | {
        v for pair in NEIGHBORS.values() for v in pair}))
    test_all,pred=evaluate(histories,"test",splits["test"],test_strengths,
                           final,agents,shift_tick,window,horizons,True)
    test_centers=[row for row in test_all if row["speed_multiplier"] in OUTSIDE]
    advantages=summarize_model_advantages(test_centers)
    sens_rows,sens_summary=sensitivity(histories,pred,splits["test"],horizons,shift_tick)
    for filename,records in (
        ("run_manifest.csv",manifest),("validation_candidates.csv",validation_candidates),
        ("validation_by_seed.csv",validation),("test_all_strengths.csv",test_all),
        ("extrapolation_test_by_seed.csv",test_centers),
        ("extrapolation_advantages.csv",advantages),
        ("sensitivity_by_seed.csv",sens_rows),
        ("sensitivity_summary.csv",sens_summary)
    ):
        write_csv(root/filename,records)
    settings={
        "agents":agents,"ticks":ticks,"shift_tick":shift_tick,"window":window,
        "horizons":list(horizons),"seed_partitions":splits,
        "train_validation_speeds":list(TRAIN_SPEEDS),
        "extrapolation_centers":list(OUTSIDE),
        "sensitivity_brackets":{str(k):list(v) for k,v in NEIGHBORS.items()},
        "selected_penalties":{f"{level}_h{h}":selection[(level,h)]
                              for level in LEVELS for h in horizons},
        "interpretation":"Empirical matched-seed finite differences of predicted and realized future population on two distinct paths; not a partial derivative of G"
    }
    (root/"config.json").write_text(json.dumps(settings,indent=2),encoding="utf-8")
    lines=["# Out-of-range speed extrapolation and sensitivity","",
           f"Agents: {agents}; shift at tick {shift_tick}. Training controls: {TRAIN_SPEEDS}.",
           f"Test controls: {OUTSIDE} (all outside training interval); new seeds {len(splits['test'])}.",
           "Ridge penalty was selected ONLY on development seed trajectories / known controls.","",
           "## Held-out MAE differences: numeric vs competitors","",
           "Positive means numeric predictor has lower MAE.","",
           "| Speed | Horizon | Baseline | MAE advantage | 95% seed-bootstrap CI |",
           "| ---: | ---: | --- | ---: | --- |"]
    for r in advantages:
        lines.append(f"| {r['speed_multiplier']:.2f}× | {r['horizon']} | {r['competitor']} "
                     f"| {r['numeric_mae_advantage']:+.3f} "
                     f"| [{r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}] |")
    lines += ["","## Matched trajectory finite-difference response check","",
              "Finite difference = (count under m_high - count under m_low)/(m_high-m_low).",
              "Compared to same finite difference of forecasted future counts on the two paths.",
              "These are TOTAL responses: histories differ after the intervention. They are",
              "NOT an identified generator Jacobian or a fixed-state intervention derivative.","",
              "| Center | Age | Horizon | Model | Mean absolute slope error | Direction agreement |",
              "| ---: | ---: | ---: | --- | ---: | ---: |"]
    for r in sens_summary:
        if r["model"] in ("numeric","blind","adaptive_kalman"):
            lines.append(f"| {r['center_speed']:.2f}× | {r['origin_age']} | {r['horizon']} "
                         f"| {r['model']} | {r['mean_abs_sensitivity_error']:.3f} "
                         f"| {r['direction_agreement']:.1%} |")
    lines += ["","## Method limitations","",
              "- Test seeds AND physical control strengths were unavailable to model fitting and selection.",
              "- Forecasts use only population counts observed through their forecast origin.",
              "- Finite differences compare two stochastic, distinct post-intervention agent trajectories.",
              "- Paired seeds do not guarantee identical future random draws after agent dynamics diverge.",
              "- Bootstrap intervals use independent seeds, not correlated rolling forecast origins.",
              "- Exploratory intervals are not corrected for multiple comparisons.",
              "- The model is an aggregate-count statistical predictor, NOT a recovered generator G.",
              "- A sparse control grid cannot establish analytic continuation or admissibility.",
              "- Leave the live GUI, existing Kalman Filter and Owen's Game Theory learner unchanged.",""]
    (root/"EXTRAPOLATION_REPORT.md").write_text("\n".join(lines),encoding="utf-8")
    print("\n".join(lines[:min(35,len(lines))]))
    return {"split":splits,"advantages":advantages,"sensitivity":sens_summary,
            "manifest":manifest,"test":test_centers}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agents",type=int,default=200)
    p.add_argument("--ticks",type=int,default=160)
    p.add_argument("--seeds",type=int,nargs="+",default=list(range(301,331)))
    p.add_argument("--shift-tick",type=int,default=80)
    p.add_argument("--window",type=int,default=20)
    p.add_argument("--horizons",type=int,nargs="+",default=[5,10,20])
    p.add_argument("--output",default="results/extrapolation")
    a=p.parse_args(argv)
    run(a.output,a.agents,a.ticks,a.seeds,a.shift_tick,a.window,a.horizons)


if __name__=="__main__":
    main()

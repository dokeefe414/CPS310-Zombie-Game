"""True zombie-dynamics intervention study; distinct from observation shifts.

This experiment changes zombies' *actual* movement or bite mechanics at a
specified tick in the headless game. It never changes the normal GUI defaults.

  py dynamics_lab.py --agents 200 --ticks 160 --seeds 1 2 3 4 5 \
    --shift-tick 80 --window 20 --horizons 5 10 20

Produces trajectories, phase-isolated prediction errors, seed-paired effects,
and a provenance report. Set --agents 1000 and new seeds for a larger run.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from experiment_runner import run_simulation
from research_lab import score_history, write_csv
from research_report import bootstrap_mean

INTERVENTIONS = ("zombie_speed_x2", "zombie_speed_half", "zombie_bite_x2")
MODELS = ("naive", "adaptive_kalman", "rolling_trend")


def phase(origin, target, shift_tick):
    """Only forecast pairs entirely before or after the shift are scored."""
    if target < shift_tick:
        return "pre"
    if origin >= shift_tick:
        return "post"
    return None


def score_trajectory(history, agents, seed, arm, shift_tick, window, horizons):
    counts = [int(row["zombies"]) for row in history]
    errors = score_history(counts, horizons=horizons, window=window, capacity=agents)
    groups = defaultdict(list)
    for row in errors:
        current_phase = phase(row["origin"], row["target"], shift_tick)
        if current_phase:
            groups[(current_phase, row["horizon"], row["model"])].append(row["abs_error"])
    return [
        {"agents": agents, "seed": seed, "arm": arm, "phase": name,
         "horizon": horizon, "model": model, "n": len(values),
         "mae": float(np.mean(values)), "normalized_mae": float(np.mean(values))/agents}
        for (name, horizon, model), values in sorted(groups.items())
    ]


def pair_effects(metrics, outcomes):
    """Compare matched-seed model MAEs, plus genuine zombie-count outcomes."""
    index = {
        (r["seed"], r["arm"], r["phase"], r["horizon"], r["model"]): r
        for r in metrics
    }
    arm_names = sorted(set(r["arm"] for r in metrics) - {"control"})
    summary = []
    for arm in arm_names:
        for phase_name in ("pre", "post"):
            for horizon in sorted(set(r["horizon"] for r in metrics)):
                for model in MODELS:
                    deltas = []
                    for seed in sorted(set(r["seed"] for r in metrics)):
                        baseline = index.get((seed, "control", phase_name, horizon, model))
                        intervention = index.get((seed, arm, phase_name, horizon, model))
                        if baseline and intervention:
                            deltas.append(intervention["mae"] - baseline["mae"])
                    stats = bootstrap_mean(deltas)
                    if stats:
                        summary.append({
                            "arm": arm, "metric": "model_mae_change",
                            "phase": phase_name, "horizon": horizon, "model": model,
                            "paired_seeds": stats["n_seeds"], "mean_delta": stats["mean"],
                            "ci95_low": stats["ci95_low"], "ci95_high": stats["ci95_high"]
                        })
        by_seed = {(o["seed"], o["arm"]): o for o in outcomes}
        deltas = [
            by_seed[(seed, arm)]["final_zombies"] -
            by_seed[(seed, "control")]["final_zombies"]
            for seed in sorted(set(o["seed"] for o in outcomes))
            if (seed, arm) in by_seed and (seed, "control") in by_seed
        ]
        stats = bootstrap_mean(deltas)
        if stats:
            summary.append({
                "arm": arm, "metric": "final_zombie_change",
                "phase": "final", "horizon": "", "model": "",
                "paired_seeds": stats["n_seeds"], "mean_delta": stats["mean"],
                "ci95_low": stats["ci95_low"], "ci95_high": stats["ci95_high"]
            })
    return summary


def run(agents=200, ticks=160, seeds=(1, 2, 3), shift_tick=80,
        window=20, horizons=(5, 10, 20), output="results/dynamics_lab",
        interventions=INTERVENTIONS):
    if agents < 3 or ticks < 2 or not 1 <= shift_tick < ticks:
        raise ValueError("Require agents>=3, ticks>=2, 1<=shift_tick<ticks")
    if not seeds or len(set(seeds)) != len(seeds) or window < 3:
        raise ValueError("Require unique seeds and window >= 3")
    if not horizons or min(horizons) < 1 or len(set(horizons)) != len(horizons):
        raise ValueError("Require distinct positive forecast horizons")
    if not interventions or len(set(interventions)) != len(interventions) or any(
        i not in INTERVENTIONS for i in interventions
    ):
        raise ValueError("Unknown or duplicate intervention")
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    metrics, outcomes = [], []
    for seed in seeds:
        for arm in ("control", *interventions):
            options = ({"shift_tick": shift_tick, "dynamics_shift": arm}
                       if arm != "control" else {})
            history, seconds = run_simulation(agents, ticks, seed, **options)
            arm_folder = folder / arm
            arm_folder.mkdir(exist_ok=True)
            write_csv(arm_folder / f"population_seed_{seed}.csv", history)
            metrics.extend(score_trajectory(history, agents, seed, arm,
                                            shift_tick, window, horizons))
            outcomes.append({
                "seed": seed, "arm": arm, "agents": agents,
                "requested_ticks": ticks, "actual_ticks": len(history)-1,
                "early_extinction": int(len(history)-1 < ticks),
                "final_zombies": history[-1]["zombies"],
                "final_humans": history[-1]["humans"],
                "wall_seconds": round(seconds, 5)
            })
            print(f"seed={seed} arm={arm} ticks={len(history)-1}")
    effects = pair_effects(metrics, outcomes)
    write_csv(folder / "seed_model_metrics.csv", metrics)
    write_csv(folder / "simulation_outcomes.csv", outcomes)
    write_csv(folder / "paired_dynamics_effects.csv", effects)
    settings = {
        "agents": agents, "ticks": ticks, "seeds": list(seeds),
        "shift_tick": shift_tick, "window": window,
        "horizons": list(horizons), "interventions": list(interventions),
        "controls": "Same seed, unchanged Thompson policy; arm changes physical zombie mechanics",
        "causal_limit": "Different post-shift RNG draw consumption can confound paired outcomes",
        "forecast_policy": "No horizon pair may cross shift; forecaster updates sequentially",
    }
    (folder / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    lines = ["# True zombie dynamics shift research", "",
             f"{agents} agents, {len(seeds)} seeds, {ticks} requested ticks, "
             f"interventions at tick {shift_tick}.", "",
             "Interventions change the game: speed doubled/halved or bite damage doubled.",
             "All converted zombies after a shift inherit the active new mechanics.",
             "This is NOT a sensor-offset test. The GUI and default models are unchanged.",
             "",
             "Positive MAE delta means the intervention arm had worse forecasting error.",
             "Positive final-zombie delta means the intervention arm ended with more zombies.",
             "", "## Seed-paired effects (95% exploratory bootstrap intervals)", ""]
    for r in effects:
        lines.append(
            f"- {r['arm']} / {r['metric']} / {r['phase']} / "
            f"{r['model']} h{r['horizon']}: {r['mean_delta']:+.3f}, "
            f"CI [{r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}], "
            f"{r['paired_seeds']} seeds"
        )
    lines += ["", "## Caveats", "",
              "- Changes to mechanics can diverge in subsequent random-number consumption.",
              "- Seed-paired bootstrap intervals are descriptive and not multiplicity-adjusted.",
              "- No prediction whose origin precedes and target follows the shift is scored.",
              "- Early extinction shortens some series; check each metric's count n.",
              "- Test novel held-out seeds before changing any model or policy.",
              ""]
    (folder / "DYNAMICS_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return {"metrics": metrics, "outcomes": outcomes, "effects": effects}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", type=int, default=200)
    parser.add_argument("--ticks", type=int, default=160)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--shift-tick", type=int, default=80)
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--horizons", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--interventions", nargs="+", choices=INTERVENTIONS,
                        default=list(INTERVENTIONS))
    parser.add_argument("--output", default="results/dynamics_lab")
    a = parser.parse_args(argv)
    run(a.agents, a.ticks, a.seeds, a.shift_tick,
        a.window, a.horizons, a.output, a.interventions)


if __name__ == "__main__":
    main()

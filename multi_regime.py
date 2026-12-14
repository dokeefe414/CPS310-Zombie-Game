"""Multi-regime, matched-seed validation of the Zombie Game forecasting model.

Compare the SAME forecast models on each saved trajectory. Report effects by
agent count and intervention regime, not pooled across incompatible settings.
This command runs real headless simulations and saves full provenance.

Examples:
  py multi_regime.py --agents 200 1000 --seeds 1 2 3 --ticks 180 --shift-fractions 0.5 --horizons 5 10 20
  py multi_regime.py --agents 5000 --seeds 1 --ticks 100 --shift-fractions 0.5 --output results/large_trial
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiment_runner import run_simulation
from research_lab import score_history, write_csv
from research_report import bootstrap_mean


MODELS = ("naive", "adaptive_kalman", "rolling_trend")


def phase_of(origin, target, shift):
    """Reject cross-boundary forecasts, which are neither purely pre nor post."""
    if shift is None:
        return "whole"
    if target < shift:
        return "pre"
    if origin >= shift:
        return "post"
    return None


def summarize_run(history, seed, agents, window, horizons, shift, arm, elapsed):
    counts = [int(r["zombies"]) for r in history]
    errors = score_history(counts, horizons, window=window, capacity=agents)
    buckets = defaultdict(list)
    for row in errors:
        phase = phase_of(row["origin"], row["target"], shift)
        if phase is not None:
            buckets[(phase, row["horizon"], row["model"])].append(row["abs_error"])
    metrics = []
    for (phase, horizon, model), vals in sorted(buckets.items()):
        metrics.append({
            "agents": agents, "seed": seed, "arm": arm,
            "shift_tick": shift if shift is not None else "",
            "phase": phase, "horizon": horizon, "window": window,
            "model": model, "n_forecasts": len(vals),
            "mae": float(np.mean(vals)),
            "actual_ticks": len(history) - 1,
            "runtime_seconds": elapsed
        })
    return metrics


def compare_regime(rows, min_pairs=2):
    """Paired differences use one MAE per seed and never overlap forecast ticks as units."""
    keys = defaultdict(dict)
    for row in rows:
        if row["n_forecasts"]:
            keys[(row["agents"], row["shift_tick"], row["arm"],
                  row["phase"], row["horizon"], row["seed"])][row["model"]] = row["mae"]
    candidates = defaultdict(list)
    for (agents, shift, arm, phase, horizon, seed), models in keys.items():
        if "naive" not in models:
            continue
        for name in ("adaptive_kalman", "rolling_trend"):
            if name in models:
                candidates[(agents, shift, arm, phase, horizon, name)].append(
                    (seed, models["naive"] - models[name])
                )
    outcome = []
    for key, values in sorted(candidates.items(), key=str):
        distinct = {seed: advantage for seed, advantage in values}
        if len(distinct) < min_pairs:
            continue
        stats = bootstrap_mean(list(distinct.values()), draws=2000, seed=2026)
        agents, shift, arm, phase, horizon, model = key
        outcome.append({
            "agents": agents, "shift_tick": shift, "arm": arm, "phase": phase,
            "horizon": horizon, "model": model,
            "paired_seeds": stats["n_seeds"],
            "naive_minus_model_mae": stats["mean"],
            "ci95_low": stats["ci95_low"], "ci95_high": stats["ci95_high"]
        })
    return outcome


def compare_intervention(rows, min_pairs=2):
    """Within each setting, switch minus control model MAE by matched seed/phase."""
    lookup = {}
    for row in rows:
        if row["shift_tick"] != "" and row["n_forecasts"]:
            lookup[(row["agents"], row["shift_tick"], row["seed"],
                    row["phase"], row["horizon"], row["model"], row["arm"])] = row["mae"]
    differences = defaultdict(dict)
    for (agents, shift, seed, phase, horizon, model, arm), value in lookup.items():
        if arm == "switch":
            base = lookup.get((agents, shift, seed, phase, horizon, model, "control"))
            if base is not None:
                differences[(agents, shift, phase, horizon, model)][seed] = value - base
    results = []
    for (agents, shift, phase, horizon, model), pairs in sorted(differences.items()):
        if len(pairs) < min_pairs:
            continue
        stats = bootstrap_mean(list(pairs.values()), draws=2000, seed=2026)
        results.append({
            "agents": agents, "shift_tick": shift, "phase": phase,
            "horizon": horizon, "model": model,
            "paired_seeds": stats["n_seeds"],
            "switch_minus_control_mae": stats["mean"],
            "ci95_low": stats["ci95_low"], "ci95_high": stats["ci95_high"]
        })
    return results


def validate_settings(agents, seeds, ticks, window, horizons, fractions):
    if not agents or min(agents) < 3 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Need positive agent counts and distinct seeds")
    if ticks < 2 or window < 3 or not horizons or min(horizons) < 1:
        raise ValueError("Require ticks >=2, window >=3 and positive horizons")
    if not fractions or any(not 0 < f < 1 for f in fractions):
        raise ValueError("Shift fractions must fall strictly inside (0, 1)")
    shifts = sorted(set(round(ticks * f) for f in fractions))
    if any(not 1 <= shift < ticks for shift in shifts):
        raise ValueError("Shift must leave pre- and post-observations")
    return shifts


def run_grid(agent_counts=(200, 1000), seeds=(1, 2, 3), ticks=180,
             window=20, horizons=(5, 10, 20), fractions=(0.5,),
             output="results/multi_regime"):
    shifts = validate_settings(agent_counts, seeds, ticks, window, horizons, fractions)
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    all_rows, manifest = [], []
    for agents in agent_counts:
        for seed in seeds:
            # One control trajectory is reused to score every shift regime.
            control, elapsed = run_simulation(agents, ticks, seed)
            for shift in shifts:
                group = root / f"agents_{agents}" / f"shift_{shift}"
                group.mkdir(parents=True, exist_ok=True)
                write_csv(group / f"control_seed_{seed}.csv", control)
                all_rows.extend(summarize_run(control, seed, agents, window,
                                              horizons, shift, "control", elapsed))
                switched, shifted_elapsed = run_simulation(
                    agents, ticks, seed, shift_tick=shift
                )
                write_csv(group / f"switch_seed_{seed}.csv", switched)
                all_rows.extend(summarize_run(switched, seed, agents, window,
                                              horizons, shift, "switch", shifted_elapsed))
                for arm, history, runtime in (("control", control, elapsed),
                                              ("switch", switched, shifted_elapsed)):
                    manifest.append({
                        "agents": agents, "seed": seed, "shift_tick": shift,
                        "arm": arm, "requested_ticks": ticks,
                        "actual_ticks": len(history) - 1,
                        "runtime_seconds": runtime,
                        "early_extinction": int(len(history) - 1 < ticks),
                        "final_zombies": history[-1]["zombies"],
                        "final_humans": history[-1]["humans"]
                    })
                print(f"agents={agents} seed={seed} shift={shift}: "
                      f"control={len(control)-1}, switch={len(switched)-1} ticks")
    advantage = compare_regime(all_rows)
    shift_effect = compare_intervention(all_rows)
    write_csv(root / "seed_metrics.csv", all_rows)
    write_csv(root / "run_manifest.csv", manifest)
    write_csv(root / "model_advantages_by_regime.csv", advantage)
    write_csv(root / "intervention_effects_by_regime.csv", shift_effect)
    config = {
        "agent_counts": list(agent_counts), "seeds": list(seeds), "ticks": ticks,
        "window": window, "horizons": list(horizons),
        "shift_fractions": list(fractions), "shift_ticks": shifts,
        "models": list(MODELS),
        "method": "Matched seed-level bootstrap MAE differences within each agent count, shift and phase; no mixing of regimes",
        "limitations": [
            "Changed strategy can consume a different RNG stream after intervention",
            "Bootstrap intervals are descriptive and not corrected for multiple tests",
            "Forecasts crossing intervention boundary are excluded",
            "Agent count, seed and shift settings must be validated outside the test grid"
        ]
    }
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    lines = ["# Multi-regime forecasting validation", "",
             f"Agent regimes: {list(agent_counts)}; seeds per regime: {len(seeds)}; "
             f"requested ticks: {ticks}; shift ticks: {shifts}.", "",
             "MAE advantage = naive MAE minus candidate-model MAE (positive favors candidate).",
             "Intervention effect = switch MAE minus control MAE (positive means larger error).",
             "Intervals resample independent seeds *within* each regime; they are exploratory.", "",
             "## Model advantages by regime", ""]
    for r in advantage:
        lines.append(f"- {r['agents']} agents, shift {r['shift_tick']}, {r['arm']} "
                     f"{r['phase']}, h{r['horizon']}, {r['model']}: "
                     f"{r['naive_minus_model_mae']:+.3f} "
                     f"[{r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}] "
                     f"({r['paired_seeds']} seeds)")
    lines += ["", "## Effect of strategy switch", ""]
    for r in shift_effect:
        lines.append(f"- {r['agents']} agents, shift {r['shift_tick']}, "
                     f"{r['phase']}, h{r['horizon']}, {r['model']}: "
                     f"{r['switch_minus_control_mae']:+.3f} "
                     f"[{r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}] "
                     f"({r['paired_seeds']} seeds)")
    lines += ["", "## Cautions", "",
              "- Small-seed intervals and a single set of shift times do not prove generalization.",
              "- All forecasts use past observations; cross-boundary forecasts are excluded.",
              "- Early-extinction runs have fewer matured forecasts; inspect run_manifest.csv.",
              "- Policies diverge in random draw usage, so causal attribution is not established.",
              "- Do not select a model for deployment based on an untested winning regime.", ""]
    (root / "MULTI_REGIME_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return {"metrics": all_rows, "manifest": manifest,
            "advantages": advantage, "interventions": shift_effect, "config": config}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", type=int, nargs="+", default=[200, 1000])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--ticks", type=int, default=180)
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--horizons", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--shift-fractions", type=float, nargs="+", default=[0.5])
    parser.add_argument("--output", default="results/multi_regime")
    a = parser.parse_args(argv)
    run_grid(a.agents, a.seeds, a.ticks, a.window,
             a.horizons, a.shift_fractions, a.output)


if __name__ == "__main__":
    main()

"""Policy Lab: evaluate unchanged Thompson Sampling against fixed zombie tactics.

Use --seeds 1 2 ... and small configurations first; policy divergences change
random draw consumption, so matched seeds do NOT guarantee causal isolation.
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import numpy as np
from experiment_runner import run_simulation, evaluate_shift_series, write_csv


def compare_policies(seeds, agents, ticks, shift_tick, out, window=50,
                     horizons=(10, 25, 50)):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    modes = ("thompson", "rush_only", "flank_only", "rally_only")
    results = []
    phase_rows = []
    for seed in seeds:
        for mode in modes:
            # The fixed policy applies from the first step; Thompson is original.
            history, duration = run_simulation(
                agents, ticks, seed, shift_tick=(1 if mode != "thompson" else None),
                shift_mode=mode
            )
            counts = [r["zombies"] for r in history]
            humans = [r["humans"] for r in history]
            results.append({
                "seed": seed, "policy": mode, "ticks": len(history) - 1,
                "final_zombies": counts[-1], "final_humans": humans[-1],
                "zombie_count_auc": sum(counts),
                "zombie_win": int(humans[-1] == 0),
                "human_win": int(counts[-1] == 0),
                "runtime_seconds": round(duration, 4)
            })
            write_csv(out / f"history_{mode}_seed_{seed}.csv", history)
        # A second paired research experiment changes a policy in mid-run.
        for label, intervention in (("control", None), ("switch", shift_tick)):
            history, duration = run_simulation(
                agents, ticks, seed, shift_tick=intervention
            )
            phase = evaluate_shift_series(
                [r["zombies"] for r in history], shift_tick,
                windows=(window,), horizons=horizons, capacity=agents
            )
            for row in phase:
                phase_rows.append({"seed": seed, "arm": label, **row})
            write_csv(out / f"shift_{label}_seed_{seed}.csv", history)
    write_csv(out / "policy_outcomes.csv", results)
    write_csv(out / "matched_phase_metrics.csv", phase_rows)

    # Compare model MAE with the *matched no-intervention control* by seed.
    indexed = {(r["seed"], r["arm"], r["horizon"], r["phase"]): r
               for r in phase_rows}
    paired = []
    for seed in seeds:
        for horizon in horizons:
            for phase in ("pre", "post"):
                c = indexed.get((seed, "control", horizon, phase))
                t = indexed.get((seed, "switch", horizon, phase))
                if not c or not t or not c["n"] or not t["n"]:
                    continue
                paired.append({
                    "seed": seed, "horizon": horizon, "phase": phase,
                    "control_model_mae": c["mae"],
                    "switch_model_mae": t["mae"],
                    "model_mae_delta_switch_minus_control": t["mae"] - c["mae"],
                    "control_naive_mae": c["naive_mae"],
                    "switch_naive_mae": t["naive_mae"],
                    "control_n": c["n"], "switch_n": t["n"]
                })
    write_csv(out / "paired_shift_model_errors.csv", paired)

    aggregates = []
    for mode in modes:
        items = [r for r in results if r["policy"] == mode]
        aggregates.append({
            "policy": mode, "seeds": len(items),
            "zombie_win_rate": mean(r["zombie_win"] for r in items),
            "mean_final_zombies": mean(r["final_zombies"] for r in items),
            "mean_zombie_count_auc": mean(r["zombie_count_auc"] for r in items)
        })
    write_csv(out / "policy_summary.csv", aggregates)
    (out / "config.json").write_text(json.dumps({
        "seeds": list(seeds), "agents": agents, "ticks": ticks,
        "shift_tick": shift_tick, "window": window, "horizons": list(horizons),
        "caution": "Policy arms can diverge in RNG draws; descriptive paired-seed results, not causal claims."
    }, indent=2), encoding="utf-8")
    print(f"Policy Lab saved {len(results)} strategy runs, {len(paired)} matched model-error rows: {out}")
    return results, paired


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--agents", type=int, default=1000)
    parser.add_argument("--ticks", type=int, default=300)
    parser.add_argument("--shift-tick", type=int, default=150)
    parser.add_argument("--window", type=int, default=50)
    parser.add_argument("--horizons", type=int, nargs="+", default=[10, 25, 50])
    parser.add_argument("--output", default="results/policy_lab")
    args = parser.parse_args(argv)
    if not 1 <= args.shift_tick <= args.ticks or args.agents < 3 or args.window < 3:
        parser.error("Require agents>=3, window>=3, 1<=shift-tick<=ticks")
    compare_policies(args.seeds, args.agents, args.ticks, args.shift_tick,
                     args.output, args.window, args.horizons)


if __name__ == "__main__":
    main()

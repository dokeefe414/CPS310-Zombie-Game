"""Build a cautious evidence report from reproducible research runs.

Consumes research_lab.py and policy_lab.py outputs. Effect sizes are paired
by seed; uncertainty resamples seeds rather than treating overlapping ticks
as independent. This is observational simulation evidence, not causal proof.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from research_lab import write_csv, paired_seed_bootstrap, score_history


def read_csv(path):
    path = Path(path)
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def bootstrap_mean(differences, draws=3000, seed=2026):
    """95% percentile bootstrap across independently seeded simulation runs."""
    if not differences:
        return None
    vals = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(seed)
    samples = np.mean(rng.choice(vals, size=(draws, len(vals)),
                                 replace=True), axis=1)
    return {"n_seeds": len(vals), "mean": float(np.mean(vals)),
            "ci95_low": float(np.percentile(samples, 2.5)),
            "ci95_high": float(np.percentile(samples, 97.5))}


def model_advantages(lab):
    rows = read_csv(Path(lab) / "model_metrics.csv")
    if not rows:
        return []
    groups = defaultdict(dict)
    for r in rows:
        groups[(int(r["seed"]), int(r["horizon"]))][r["model"]] = float(r["mae"])
    out = []
    for model, horizon in sorted({(r["model"], int(r["horizon"])) for r in rows
                                  if r["model"] != "naive"}):
        values = [entry["naive"] - entry[model]
                  for (seed, h), entry in groups.items()
                  if h == horizon and model in entry and "naive" in entry]
        stats = bootstrap_mean(values)
        if stats:
            out.append({"comparison": model + " vs naive", "horizon": horizon, **stats})
    return out


def strategy_outcomes(policy):
    rows = read_csv(Path(policy) / "policy_outcomes.csv")
    groups = defaultdict(dict)
    for row in rows:
        groups[int(row["seed"])][row["policy"]] = row
    comparisons = []
    for measure in ("final_zombies", "zombie_win", "zombie_count_auc"):
        for opponent in ("rush_only", "flank_only", "rally_only"):
            diffs = []
            for records in groups.values():
                if "thompson" in records and opponent in records:
                    diffs.append(float(records["thompson"][measure])
                                 - float(records[opponent][measure]))
            stats = bootstrap_mean(diffs)
            if stats:
                comparisons.append({
                    "comparison": "thompson minus " + opponent,
                    "measure": measure, **stats
                })
    return comparisons


def shift_effects(policy):
    records = read_csv(Path(policy) / "paired_shift_model_errors.csv")
    groups = defaultdict(list)
    for row in records:
        key = (row["phase"], int(row["horizon"]))
        groups[key].append(float(row["model_mae_delta_switch_minus_control"]))
    result = []
    for (phase, horizon), values in sorted(groups.items()):
        stats = bootstrap_mean(values)
        if stats:
            result.append({"phase": phase, "horizon": horizon, **stats})
    return result


def adaptation_timecourse(policy, window=30, horizons=(5, 10, 20)):
    """Compare absolute error by distance from intervention, avoiding cross-phase pairs.

    Buckets partition forecast ORIGIN after shift. Each sample is scored only
    if its actual TARGET exists in the history. Per-seed means are compared.
    """
    folder = Path(policy)
    config_path = folder / "config.json"
    if not config_path.exists():
        return []
    config = json.loads(config_path.read_text(encoding="utf-8"))
    shift_tick = int(config["shift_tick"])
    seed_list = config["seeds"]
    intervals = ((0, 10), (10, 25), (25, 50), (50, 10**9))
    paired = defaultdict(list)
    for seed in seed_list:
        arm_results = {}
        for arm in ("control", "switch"):
            path = folder / f"shift_{arm}_seed_{seed}.csv"
            data = read_csv(path)
            if not data:
                continue
            counts = [int(r["zombies"]) for r in data]
            # Fixed capacity comes from tick-zero total, not max future zombies.
            cap = int(data[0]["zombies"]) + int(data[0]["humans"])
            errors = score_history(counts, horizons, window=window, capacity=cap)
            aggregate = defaultdict(list)
            for r in errors:
                if r["model"] != "adaptive_kalman" or r["origin"] < shift_tick:
                    continue
                age = r["origin"] - shift_tick
                for low, high in intervals:
                    if low <= age < high:
                        aggregate[(r["horizon"], low, high)].append(r["abs_error"])
                        break
            arm_results[arm] = {key: float(np.mean(vals))
                                for key, vals in aggregate.items()}
        if "control" in arm_results and "switch" in arm_results:
            for key, switched in arm_results["switch"].items():
                if key in arm_results["control"]:
                    paired[key].append(switched - arm_results["control"][key])
    output = []
    for (horizon, low, high), diffs in sorted(paired.items()):
        stats = bootstrap_mean(diffs)
        if stats:
            output.append({"horizon": horizon, "origin_age_start": low,
                           "origin_age_end": high if high < 10**9 else "rest",
                           **stats})
    return output


def evidence_label(row):
    if row["n_seeds"] < 10:
        return "pilot only (fewer than 10 seeds)"
    if row["ci95_low"] > 0:
        return "positive in bootstrap interval"
    if row["ci95_high"] < 0:
        return "negative in bootstrap interval"
    return "inconclusive interval crosses zero"


def generate(lab, policy, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    models = model_advantages(lab)
    strategies = strategy_outcomes(policy)
    shifts = shift_effects(policy)
    adaptation = adaptation_timecourse(policy)
    for name, rows in (("model_advantages.csv", models),
                       ("strategy_advantages.csv", strategies),
                       ("shift_effects.csv", shifts),
                       ("adaptation_timecourse.csv", adaptation)):
        write_csv(out / name, rows)
    lines = [
        "# Zombie Game — reproducible research evidence",
        "",
        "Generated from CSV experiment results. Positive model advantage means",
        "the model has lower MAE than persistence. Positive strategy advantage",
        "means Thompson has a larger metric than the fixed-action comparator.",
        "Positive shift effect means switching policy increases model MAE",
        "relative to the matched no-intervention simulation.",
        "",
        "## Forecasting model versus naive persistence", "",
    ]
    def section(rows):
        if not rows:
            lines.append("No data available. Run the matching experiment first.")
            return
        for row in rows:
            name = row.get("comparison", f'{row.get("phase")} h{row.get("horizon")}')
            if "measure" in row:
                name += " / " + row["measure"]
            if "horizon" in row:
                name += f' / h{row["horizon"]}'
            lines.append(
                f'- **{name}:** mean {row["mean"]:+.3f}; 95% seed bootstrap '
                f'[{row["ci95_low"]:+.3f}, {row["ci95_high"]:+.3f}]; '
                f'{row["n_seeds"]} seeds — {evidence_label(row)}.'
            )
    section(models)
    lines += ["", "## Thompson Sampling versus fixed strategies", ""]
    section(strategies)
    lines += ["", "## Strategy-switch effects on Adaptive Kalman MAE", ""]
    section(shifts)
    lines += ["", "## Adaptation after the intervention (switch minus control MAE)", ""]
    for row in adaptation:
        name = f'h{row["horizon"]}, origins {row["origin_age_start"]}–{row["origin_age_end"]} ticks after switch'
        lines.append(
            f'- **{name}:** {row["mean"]:+.3f}, 95% CI '
            f'[{row["ci95_low"]:+.3f}, {row["ci95_high"]:+.3f}], '
            f'{row["n_seeds"]} seeds — {evidence_label(row)}.'
        )
    if not adaptation:
        lines.append("Insufficient complete forecasts in post-switch time windows.")
    lines += ["", "## Interpretation limits", "",
              "- All estimates are descriptive. Interventions can change RNG draw paths.",
              "- Bootstrap units are seeds, not correlated prediction origin/target pairs.",
              "- Intervals are not multiple-comparison corrected. Small seed counts are pilots.",
              "- Policy outcome metrics are not interchangeable with prediction accuracy.",
              "- Do not claim a model or policy is definitively better from these experiments.",
              "- Repeat larger runs, independent seeds and alternative shift times.",
              ""]
    path = out / "RESEARCH_REPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:max(12, min(len(lines), 46))]))
    print(f"Full report: {path}")
    return {"models": models, "strategies": strategies,
            "shifts": shifts, "adaptation": adaptation}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", default="results/model_lab")
    parser.add_argument("--policy", default="results/policy_lab")
    parser.add_argument("--output", default="results/research_report")
    args = parser.parse_args(argv)
    generate(args.lab, args.policy, args.output)


if __name__ == "__main__":
    main()

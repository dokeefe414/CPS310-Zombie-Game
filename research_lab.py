"""Model Lab: matched, leakage-free forecasts on existing population-history CSVs.

Run after experiment_runner.py:
  py research_lab.py --input results/control_v1 --output results/model_lab
Optional: pip install statsmodels ; then add --arima
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from forecasting import SlidingWindowAdaptiveKalman


def score_history(counts, horizons=(10, 25, 50), window=50, arima=False, capacity=None):
    """Return error records; only score forecasts after their target tick exists."""
    if len(counts) < 2 or not horizons or min(horizons) < 1:
        raise ValueError("Need a history with >=2 counts and positive horizons")
    if arima:
        try:
            from statsmodels.tsa.arima.model import ARIMA
        except ImportError as error:
            raise RuntimeError("ARIMA requires: py -m pip install statsmodels") from error
    model = SlidingWindowAdaptiveKalman(window=window, capacity=capacity)
    forecasts = []
    for tick, actual in enumerate(counts):
        model.update(actual)
        hmax = max(horizons)
        models = {"naive": [float(actual)] * hmax,
                  "adaptive_kalman": model.predict(hmax)}
        recent = counts[max(0, tick - window + 1):tick + 1]
        # Empirical local drift: an intentionally simple trend benchmark.
        slope = (float(recent[-1]) - float(recent[0])) / max(1, len(recent) - 1)
        models["rolling_trend"] = [
            max(0.0, min(capacity, float(actual) + slope * h) if capacity else float(actual) + slope * h)
            for h in range(1, hmax + 1)
        ]
        if arima and tick >= max(25, window):
            try:
                fitted = ARIMA(np.asarray(recent, dtype=float),
                               order=(1, 1, 0)).fit()
                predicted = fitted.forecast(steps=hmax)
                models["arima_110"] = [
                    max(0.0, min(capacity, float(value)) if capacity else float(value)) for value in predicted
                ]
            except (ValueError, np.linalg.LinAlgError):
                # A failed fit is unavailable, not silently replaced by naive.
                pass
        forecasts.append(models)
    rows = []
    for origin, preds in enumerate(forecasts):
        for horizon in horizons:
            target = origin + horizon
            if target >= len(counts):
                continue
            for name, future in preds.items():
                if len(future) < horizon:
                    continue
                error = float(counts[target]) - future[horizon - 1]
                rows.append({"origin": origin, "target": target,
                             "horizon": horizon, "model": name,
                             "actual": counts[target], "prediction": future[horizon - 1],
                             "abs_error": abs(error), "squared_error": error * error})
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["seed"], row["model"], row["horizon"])].append(row)
    summary = []
    for (seed, model, horizon), records in sorted(groups.items()):
        summary.append({"seed": seed, "model": model, "horizon": horizon,
                        "n": len(records),
                        "mae": float(np.mean([r["abs_error"] for r in records])),
                        "rmse": float(np.sqrt(np.mean([r["squared_error"] for r in records])))})
    return summary


def paired_seed_bootstrap(summary, baseline="naive", samples=2000, seed=42):
    """95% bootstrap CI over seeds, never individual overlapping forecast ticks."""
    indexed = {(r["seed"], r["model"], r["horizon"]): r for r in summary}
    results = []
    for model, horizon in sorted({(r["model"], r["horizon"]) for r in summary
                                  if r["model"] != baseline}):
        paired = []
        for key, r in indexed.items():
            if key[1:] == (model, horizon):
                other = indexed.get((key[0], baseline, horizon))
                if other:
                    paired.append(other["mae"] - r["mae"])
        if not paired:
            continue
        vals = np.array(paired)
        rng = np.random.default_rng(seed)
        boot = np.mean(rng.choice(vals, size=(samples, len(vals)),
                                  replace=True), axis=1)
        results.append({"model": model, "horizon": horizon,
                        "paired_seeds": len(vals),
                        "mean_mae_advantage": float(np.mean(vals)),
                        "ci95_low": float(np.percentile(boot, 2.5)),
                        "ci95_high": float(np.percentile(boot, 97.5))})
    return results


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(input_dir, output_dir, horizons=(10, 25, 50), window=50, arima=False):
    paths = sorted(Path(input_dir).glob("population_seed_*.csv"))
    if not paths:
        raise ValueError("No population_seed_*.csv files found; run experiment_runner.py first")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_errors = []
    for path in paths:
        seed = int(path.stem.split("_")[-1])
        with path.open(newline="", encoding="utf-8") as handle:
            history = list(csv.DictReader(handle))
            counts = [int(r["zombies"]) for r in history]
            capacity = int(history[0]["zombies"]) + int(history[0]["humans"])
        all_errors.extend({"seed": seed, **row} for row in
                          score_history(counts, horizons, window, arima=arima, capacity=capacity))
    summary = summarize(all_errors)
    confidence = paired_seed_bootstrap(summary)
    write_csv(out / "forecast_errors.csv", all_errors)
    write_csv(out / "model_metrics.csv", summary)
    write_csv(out / "paired_confidence.csv", confidence)
    (out / "config.json").write_text(json.dumps({
        "input": str(input_dir), "window": window, "horizons": list(horizons),
        "arima": arima, "seeds": sorted({r["seed"] for r in summary}),
        "ci_method": "paired seed-level percentile bootstrap; descriptive, not causal"
    }, indent=2), encoding="utf-8")
    print(f"Model Lab: {len(summary)} model/seed/horizon comparisons in {out}")
    return summary, confidence


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="results/control_v1")
    parser.add_argument("--output", default="results/model_lab")
    parser.add_argument("--windows", type=int, default=50, dest="window")
    parser.add_argument("--horizons", type=int, nargs="+", default=[10, 25, 50])
    parser.add_argument("--arima", action="store_true")
    args = parser.parse_args(argv)
    if args.window < 3 or not args.horizons or min(args.horizons) < 1:
        parser.error("window must be >=3 and horizons positive")
    run(args.input, args.output, args.horizons, args.window, args.arima)


if __name__ == "__main__":
    main()

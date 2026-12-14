"""Held-out-seed forecasting: persistence, Adaptive Kalman, ridge, optional GRU/LSTM.

Run after generating population_seed_*.csv using experiment_runner.py.

  py holdout_validation.py --input results/holdout/history --output results/holdout/eval
  py -m pip install torch
  py holdout_validation.py --input results/holdout/history --output results/holdout/neural --neural

Training, model selection and final test use DISJOINT simulation seeds. All
forecasts at origin t use observations through t only. One global seed split
is enforced even if multiple population sizes or intervention regimes exist.
A sensor-offset stress test alters the observed series, not gameplay policy.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from forecasting import SlidingWindowAdaptiveKalman
from research_lab import write_csv


def split_seeds(seeds, seed=2026):
    """Deterministic 60/20/20 seed split; no split contains another's seed."""
    unique = sorted(set(seeds))
    if len(unique) < 5:
        raise ValueError("At least five independent seeds are required")
    rng = np.random.default_rng(seed)
    shuffled = [int(value) for value in rng.permutation(unique)]
    n = len(shuffled)
    n_train = max(1, int(n * 0.6))
    n_val = max(1, int(n * 0.2))
    return {
        "train": sorted(shuffled[:n_train]),
        "validation": sorted(shuffled[n_train:n_train+n_val]),
        "test": sorted(shuffled[n_train+n_val:]),
    }


def load_histories(directory):
    """Load simulation histories. No duplicate seed is allowed within a regime."""
    root = Path(directory)
    paths = sorted(root.rglob("population_seed_*.csv"))
    if not paths:
        raise ValueError("No population_seed_*.csv histories found")
    histories = []
    seen = set()
    for path in paths:
        seed = int(path.stem.rsplit("_", 1)[1])
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) < 2:
            continue
        capacity = int(rows[0]["humans"]) + int(rows[0]["zombies"])
        if capacity <= 0:
            raise ValueError("Nonpositive simulation capacity")
        counts = [int(r["zombies"]) for r in rows]
        if any(c < 0 or c > capacity for c in counts):
            raise ValueError("Population counts outside initial capacity")
        regime = str(path.parent.relative_to(root)) or "."
        key = (regime, seed)
        if key in seen:
            raise ValueError(f"Duplicate seed {seed} in regime {regime}")
        seen.add(key)
        histories.append({"seed": seed, "regime": regime, "capacity": capacity,
                          "counts": counts})
    if not histories:
        raise ValueError("No usable histories")
    return histories


def observed_counts(history, shift_tick=None, offset_fraction=0.0):
    """Optional observation-only measurement bias, not a change in the game.

    Fixed step offset after shift; scores compare observed series to itself.
    Not a causal intervention in underlying agent behavior or generator.
    """
    counts = history["counts"]
    cap = history["capacity"]
    if shift_tick is None or offset_fraction == 0:
        return list(counts)
    if not 0 <= offset_fraction <= 1:
        raise ValueError("Sensor offset fraction must be in [0,1]")
    if not 1 <= shift_tick < len(counts):
        raise ValueError("Shift tick must lie inside the recorded trajectory")
    jump = int(round(cap * offset_fraction))
    return [min(cap, count + jump) if t >= shift_tick else count
            for t, count in enumerate(counts)]


def features(counts, capacity, origin, window):
    """Observed-window features, never target values; normalized by capacity."""
    if origin < window - 1:
        raise ValueError("Incomplete observation window")
    chunk = np.asarray(counts[origin-window+1:origin+1], dtype=float)
    levels = chunk / capacity
    changes = np.diff(chunk, prepend=chunk[0]) * 100.0 / capacity
    return np.column_stack([levels, changes]).astype(np.float64)


def training_examples(histories, horizons, window, sensor_shift=None, sensor_offset=0.0):
    xs, ys = [], []
    longest = max(horizons)
    for history in histories:
        counts = observed_counts(history, sensor_shift, sensor_offset)
        cap = history["capacity"]
        for t in range(window - 1, len(counts) - longest):
            xs.append(features(counts, cap, t, window))
            ys.append([100.0 * (counts[t+h] - counts[t]) / cap
                       for h in horizons])
    if not xs:
        raise ValueError("Not enough training observations for selected horizons/window")
    return np.asarray(xs), np.asarray(ys)


class RidgeTrend:
    """Regularized multi-horizon regression on flattened past-only features."""
    def __init__(self, alpha=10.0):
        self.alpha = alpha
        self.weights = None

    def fit(self, x, y):
        a = x.reshape(len(x), -1)
        design = np.column_stack([np.ones(len(a)), a])
        penalty = np.eye(design.shape[1]) * self.alpha
        penalty[0, 0] = 0
        self.weights = np.linalg.solve(design.T @ design + penalty,
                                       design.T @ y)
        return self

    def predict(self, x):
        if self.weights is None:
            raise ValueError("Train the ridge model first")
        vector = np.r_[1., np.asarray(x).ravel()]
        return vector @ self.weights


def train_recurrent(x, y, architecture, epochs=8, hidden=16, seed=2026):
    """Optional small neural baseline; no torch dependency for default runs."""
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError("Neural benchmarks require: py -m pip install torch") from exc
    if architecture not in ("gru", "lstm"):
        raise ValueError("Choose gru or lstm")
    torch.manual_seed(seed)
    torch.set_num_threads(1)

    class Recurrent(nn.Module):
        def __init__(self):
            super().__init__()
            ctor = nn.GRU if architecture == "gru" else nn.LSTM
            self.encoder = ctor(2, hidden, batch_first=True)
            self.head = nn.Linear(hidden, y.shape[1])

        def forward(self, seq):
            output, _ = self.encoder(seq)
            return self.head(output[:, -1, :])

    model = Recurrent()
    opt = torch.optim.Adam(model.parameters(), lr=0.008)
    inputs = torch.tensor(x, dtype=torch.float32)
    targets = torch.tensor(y, dtype=torch.float32)
    model.train()
    for _ in range(epochs):
        # Fixed dataset and seed, but never sees validation or test examples.
        order = torch.randperm(len(inputs))
        for group in order.split(128):
            predictions = model(inputs[group])
            loss = torch.mean((predictions - targets[group]) ** 2)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
            opt.step()
    model.eval()
    return model


def recurrent_predict(model, x):
    import torch
    with torch.no_grad():
        return model(torch.tensor(x[None], dtype=torch.float32))[0].numpy()


def score_split(histories, models, horizons, window, shift_tick=None, offset_fraction=0.0):
    """Per-seed horizon MAE; overlapping origin errors are NOT bootstrap units."""
    rows = []
    for history in histories:
        counts = observed_counts(history, shift_tick, offset_fraction)
        capacity = history["capacity"]
        filter_ = SlidingWindowAdaptiveKalman(window=window, capacity=capacity)
        errors = defaultdict(list)
        for tick, actual in enumerate(counts):
            filter_.update(actual)
            if tick < window - 1:
                continue
            sample = features(counts, capacity, tick, window)
            forecasts = {
                "naive": np.full(len(horizons), float(actual)),
                "adaptive_kalman": np.array(filter_.predict(max(horizons)))[
                    np.asarray(horizons) - 1],
            }
            for name, model in models.items():
                delta = (recurrent_predict(model, sample) if name in ("gru", "lstm")
                         else model.predict(sample))
                forecasts[name] = np.clip(
                    float(actual) + np.asarray(delta) * capacity / 100.0,
                    0.0, capacity
                )
            for index, horizon in enumerate(horizons):
                target = tick + horizon
                if target >= len(counts):
                    continue
                for name, preds in forecasts.items():
                    errors[(name, horizon)].append(abs(counts[target] - preds[index]))
        for (name, horizon), values in sorted(errors.items()):
            rows.append({"regime": history["regime"], "seed": history["seed"],
                         "capacity": capacity, "model": name, "horizon": horizon,
                         "n": len(values), "mae": float(np.mean(values)),
                         "normalized_mae": float(np.mean(values)) / capacity})
    return rows


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["regime"], row["model"], row["horizon"])].append(row)
    return [{
        "regime": regime, "model": model, "horizon": horizon,
        "seeds": len(items),
        "mean_mae": float(np.mean([i["mae"] for i in items])),
        "mean_normalized_mae": float(np.mean([i["normalized_mae"] for i in items])),
    } for (regime, model, horizon), items in sorted(groups.items())]


def select_on_validation(validation_rows, horizons):
    """Choose once using validation normalized MAE, never test metrics."""
    grouped = defaultdict(list)
    for item in validation_rows:
        grouped[(item["horizon"], item["model"])].append(item["normalized_mae"])
    selected = {}
    for horizon in horizons:
        options = sorted(
            ((float(np.mean(vals)), model) for (h, model), vals in grouped.items()
             if h == horizon), key=lambda item: (item[0], item[1])
        )
        if not options:
            raise ValueError("No validation forecasts available")
        selected[horizon] = options[0][1]
    return selected


def run(input_dir, output_dir, horizons=(5, 10, 20), window=20,
        neural=False, epochs=8, split_seed=2026,
        sensor_shift=None, sensor_offset=0.0):
    histories = load_histories(input_dir)
    split = split_seeds([r["seed"] for r in histories], seed=split_seed)
    by_split = {name: [r for r in histories if r["seed"] in ids]
                for name, ids in split.items()}
    if not all(by_split.values()):
        raise ValueError("Each data split needs usable simulation histories")
    if window < 3 or not horizons or min(horizons) < 1 or len(set(horizons)) != len(horizons):
        raise ValueError("Window must be >=3, horizons must be distinct positive integers")
    if sensor_shift is not None and not 0 <= sensor_offset <= 1:
        raise ValueError("Sensor offset must be in [0,1]")
    x, y = training_examples(by_split["train"], horizons, window,
                             sensor_shift, sensor_offset)
    models = {"ridge": RidgeTrend(alpha=10.0).fit(x, y)}
    if neural:
        models["gru"] = train_recurrent(x, y, "gru", epochs=epochs)
        models["lstm"] = train_recurrent(x, y, "lstm", epochs=epochs)
    validation = score_split(by_split["validation"], models, horizons, window,
                             sensor_shift, sensor_offset)
    chosen = select_on_validation(validation, horizons)
    # Final test is accessed only AFTER the candidate selection is frozen.
    test = score_split(by_split["test"], models, horizons, window,
                       sensor_shift, sensor_offset)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "validation_by_seed.csv", validation)
    write_csv(output / "test_by_seed.csv", test)
    write_csv(output / "validation_summary.csv", aggregate(validation))
    write_csv(output / "test_summary.csv", aggregate(test))
    final_rows = [r for r in test if r["model"] == chosen[r["horizon"]]]
    write_csv(output / "selected_test_by_seed.csv", final_rows)
    write_csv(output / "selected_test_summary.csv", aggregate(final_rows))
    meta = {
        "split_seed": split_seed, "seeds": split, "horizons": list(horizons),
        "window": window, "neural_enabled": neural, "epochs": epochs if neural else None,
        "selected_on_validation_only": {str(k): v for k, v in chosen.items()},
        "sensor_shift": sensor_shift, "sensor_offset_fraction": sensor_offset,
        "sensor_shift_semantics": "observation-only step bias, not changed agent policies",
        "test_access_policy": "test once after validation selection; no reselection on test",
    }
    (output / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    lines = ["# Held-out-seed forecasting evaluation", "",
             f"Train seeds: {split['train']}",
             f"Validation seeds: {split['validation']}",
             f"Untouched test seeds: {split['test']}", "",
             "Model chosen separately for each horizon using validation normalized MAE.",
             "Test is reported once after selection, not used for training or tuning.",
             "Normalized MAE is fraction of initial agent capacity.", "",
             "## Held-out selections", ""]
    for horizon in horizons:
        target = [r for r in aggregate(final_rows) if r["horizon"] == horizon]
        for entry in target:
            lines.append(f"- {entry['regime']}, h{horizon}: {chosen[horizon]} "
                         f"MAE {entry['mean_mae']:.4f}, normalized "
                         f"{entry['mean_normalized_mae']:.5f} "
                         f"({entry['seeds']} test seed trajectories)")
    lines += ["", "## All candidate models on held-out test trajectories (diagnostic only)", "",
              "The model choice above was frozen using validation; this table does not retune it.", "",
              "| Horizon | Candidate | Mean MAE | Mean normalized MAE | Test seeds |",
              "| ---: | --- | ---: | ---: | ---: |"]
    for entry in sorted(aggregate(test), key=lambda r: (r["horizon"], r["model"])):
        lines.append(
            f'| {entry["horizon"]} | {entry["model"]} | {entry["mean_mae"]:.4f} '
            f'| {entry["mean_normalized_mae"]:.5f} | {entry["seeds"]} |'
        )
    lines += ["", "## Limitations", "",
              "- Simulation seed split prevents the same seed appearing across train/val/test.",
              "- Results reflect specific agent counts, windows and forecast horizons.",
              "- A measurement offset is a sensor change, not a generator-policy change.",
              "- Test performance must not be repeatedly tuned against.",
              "- Overlapping rolling forecasts are dependent; no independence claim.",
              "- Neural models are optional; no PyTorch requirement for default research.",
              ""]
    (output / "HOLDOUT_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Held-out comparison saved to {output}; validation choices={chosen}")
    return {"splits": split, "validation": validation, "test": test,
            "selected": chosen, "selected_test": final_rows}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default="results/holdout/history")
    p.add_argument("--output", default="results/holdout/eval")
    p.add_argument("--window", type=int, default=20)
    p.add_argument("--horizons", type=int, nargs="+", default=[5, 10, 20])
    p.add_argument("--neural", action="store_true")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--split-seed", type=int, default=2026)
    p.add_argument("--sensor-shift", type=int)
    p.add_argument("--sensor-offset", type=float, default=0.0)
    args = p.parse_args(argv)
    if args.epochs < 1 or args.window < 3 or min(args.horizons) < 1:
        p.error("epochs >=1, window >=3 and horizons >=1")
    run(args.input, args.output, args.horizons, args.window, args.neural,
        args.epochs, args.split_seed, args.sensor_shift, args.sensor_offset)


if __name__ == "__main__":
    main()

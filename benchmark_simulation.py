"""Reproducible headless throughput benchmark. No unverified CPU% claims.

Quick smoke: py benchmark_simulation.py --agents 100 --ticks 10 --workers 1 2
Full runs should be launched intentionally on suitable hardware.
"""
import argparse
import json
from pathlib import Path
from statistics import mean
from experiment_runner import run_simulation, write_csv


def benchmark(agent_counts, ticks, seeds, workers, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for agents in agent_counts:
        for worker_count in workers:
            for seed in seeds:
                history, elapsed = run_simulation(agents, ticks, seed, workers=worker_count)
                executed = len(history) - 1
                rows.append({
                    "agents": agents, "workers": worker_count, "seed": seed,
                    "requested_ticks": ticks, "completed_ticks": executed,
                    "wall_seconds": round(elapsed, 6),
                    "milliseconds_per_tick": round(1000 * elapsed / executed, 4) if executed else None,
                    "ticks_per_second": round(executed / elapsed, 4) if elapsed else None,
                    "final_zombies": history[-1]["zombies"]
                })
                print(f"agents={agents} workers={worker_count} seed={seed}: {executed} ticks in {elapsed:.3f}s")
    write_csv(output / "benchmark_runs.csv", rows)
    summary = []
    for agents in agent_counts:
        for w in workers:
            candidates = [r for r in rows if r["agents"] == agents and r["workers"] == w]
            valid = [r["milliseconds_per_tick"] for r in candidates if r["milliseconds_per_tick"] is not None]
            if valid:
                summary.append({"agents": agents, "workers": w, "seeds": len(valid),
                                "mean_ms_per_tick": round(mean(valid), 4),
                                "mean_wall_seconds": round(mean(r["wall_seconds"] for r in candidates), 4)})
    write_csv(output / "benchmark_summary.csv", summary)
    (output / "config.json").write_text(json.dumps({
        "agent_counts": list(agent_counts), "ticks": ticks, "seeds": list(seeds),
        "workers": list(workers), "metric": "wall-clock throughput; does not claim CPU utilization",
        "caution": "Compare actual completed ticks and extinction conditions; multi-process overhead varies by OS."
    }, indent=2), encoding="utf-8")
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agents", type=int, nargs="+", default=[1000])
    p.add_argument("--ticks", type=int, default=100)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--output", default="results/benchmark")
    args = p.parse_args(argv)
    if min(args.agents) < 3 or min(args.workers) < 1 or args.ticks < 1:
        p.error("Require agents>=3, workers>=1, ticks>=1")
    benchmark(args.agents, args.ticks, args.seeds, args.workers, args.output)


if __name__ == "__main__":
    main()

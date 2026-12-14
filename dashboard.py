"""Build a self-contained browser dashboard from saved CSV experiment results.

py dashboard.py --history results/control_v1 --lab results/model_lab \
  --policy results/policy_lab --bench results/benchmark --output results/dashboard.html
No server, JavaScript framework or external network required.
"""
import argparse
import csv
import html
from pathlib import Path


def read_rows(path):
    path = Path(path)
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def table(rows, headings, limit=250):
    if not rows:
        return "<p class='muted'>Run the matching experiment to populate this section.</p>"
    header = "".join("<th>" + html.escape(str(h)) + "</th>" for h in headings)
    body = "".join(
        "<tr>" + "".join("<td>" + html.escape(str(row.get(h, ""))) + "</td>"
                         for h in headings) + "</tr>" for row in rows[:limit]
    )
    return "<div class='scroll'><table><thead><tr>" + header + "</tr></thead><tbody>" + body + "</tbody></table></div>"


def polyline(values, color, width=900, height=250, high=None):
    if not values:
        return ""
    high = max(1, float(high or max(values)))
    points = " ".join(
        f"{35 + i * (width-55)/max(1,len(values)-1):.1f},{height-25-float(v)*(height-50)/high:.1f}"
        for i, v in enumerate(values)
    )
    return f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{points}"/>'


def population_chart(history):
    if not history:
        return "<p class='muted'>No population CSV available yet.</p>"
    zombies = [int(r["zombies"]) for r in history]
    humans = [int(r["humans"]) for r in history]
    scale = max(zombies + humans + [1])
    return ('<svg viewBox="0 0 900 250" role="img" '
            'aria-label="Observed human and zombie counts over simulation ticks">'
            '<rect x="0" y="0" width="900" height="250" fill="#101927"/>'
            '<line x1="35" y1="225" x2="885" y2="225" stroke="#768394"/>'
            + polyline(humans, "#59D3FF", high=scale)
            + polyline(zombies, "#FF6A6A", high=scale)
            + '</svg><p class="muted">Observed populations only · Cyan: humans · Red: zombies · '
            + html.escape(str(len(history)-1)) + ' ticks</p>')


def build(history_folder, model_folder, policy_folder, bench_folder, output):
    history_files = sorted(Path(history_folder).glob("population_seed_*.csv"))
    history = read_rows(history_files[0]) if history_files else []
    model = read_rows(Path(model_folder) / "model_metrics.csv")
    confidence = read_rows(Path(model_folder) / "paired_confidence.csv")
    policy = read_rows(Path(policy_folder) / "policy_summary.csv")
    paired = read_rows(Path(policy_folder) / "paired_shift_model_errors.csv")
    benchmarks = read_rows(Path(bench_folder) / "benchmark_summary.csv")
    outcomes = read_rows(Path(policy_folder) / "policy_outcomes.csv")
    sections = [
        ("Overview", "Population history", population_chart(history)),
        ("Forecasting", "Model Lab · model vs persistence", table(
            model, ["seed", "model", "horizon", "n", "mae", "rmse"])),
        ("Uncertainty", "Paired seed-level 95% confidence intervals", table(
            confidence, ["model", "horizon", "paired_seeds", "mean_mae_advantage",
                         "ci95_low", "ci95_high"])),
        ("Strategy", "Game Theory · policy comparison", table(
            policy, ["policy", "seeds", "zombie_win_rate", "mean_final_zombies",
                     "mean_zombie_count_auc"]) + "<h3>Per-run outcomes</h3>" + table(
            outcomes, ["seed", "policy", "ticks", "final_humans", "final_zombies",
                       "zombie_win", "runtime_seconds"])),
        ("Shift", "Matched strategy intervention", table(
            paired, ["seed", "horizon", "phase", "control_model_mae",
                     "switch_model_mae", "model_mae_delta_switch_minus_control"])),
        ("Performance", "Engine benchmark · wall-clock speed", table(
            benchmarks, ["agents", "workers", "seeds", "mean_ms_per_tick",
                         "mean_wall_seconds"]))
    ]
    nav = "".join(
        f'<button type="button" data-tab="p{i}" '
        + ('class="active"' if i == 0 else '') + ">"
        + html.escape(name) + "</button>"
        for i, (name, _, _) in enumerate(sections)
    )
    panels = "".join(
        f'<section id="p{i}" class="panel" ' + ('' if i == 0 else 'hidden')
        + '><h2>' + html.escape(heading) + '</h2>' + content + '</section>'
        for i, (_, heading, content) in enumerate(sections)
    )
    document = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Zombie Simulation · Research Dashboard</title>
<style>
:root{color-scheme:dark}body{background:#0b1220;color:#eff4fa;font-family:system-ui,sans-serif;margin:0}
header{padding:25px 5%;background:#142238;border-bottom:1px solid #324055}
h1{margin:0;font-size:1.65rem}h2{font-size:1.2rem}main{max-width:1150px;margin:22px auto;padding:0 18px}
nav{display:flex;gap:7px;flex-wrap:wrap;margin-bottom:18px}button{cursor:pointer;background:#273950;
color:white;border:1px solid #52657a;border-radius:9px;padding:10px 13px;font-size:0.95rem}
button.active,button:focus-visible{background:#167d93;border-color:#75e6ed}
.panel{background:#152438;border:1px solid #334359;border-radius:14px;padding:18px;margin-bottom:24px}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:.88rem}
td,th{padding:9px 12px;text-align:left;border-bottom:1px solid #334359}
th{background:#263950}svg{width:100%;height:auto;border-radius:8px}.muted{color:#b5c4d0}
.small{font-size:.88rem}footer{padding:16px;color:#b5c4d0;text-align:center}
</style></head><body>
<header><h1>Zombie Game · AI Research Dashboard</h1>
<p class="muted">Saved experiment results · No live connection or unverified benchmark claims</p></header>
<main><nav aria-label="Research sections">""" + nav + "</nav>" + panels + """
<p class="small muted">Results are descriptive and depend on chosen seeds, workloads, and available observations.
Model confidence intervals resample seeds; overlapping per-tick forecasts are not treated as independent.</p>
</main><footer>Offline dashboard · Regenerate after running new experiments</footer>
<script>
const buttons=[...document.querySelectorAll('nav button')];
buttons.forEach(b=>b.addEventListener('click',()=>{
  buttons.forEach(x=>x.classList.toggle('active',x===b));
  document.querySelectorAll('.panel').forEach(p=>p.hidden=p.id!==b.dataset.tab);
}));
</script></body></html>"""
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(document, encoding="utf-8")
    print(f"Open {destination.resolve()} in a browser")
    return destination


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--history", default="results/control_v1")
    p.add_argument("--lab", default="results/model_lab")
    p.add_argument("--policy", default="results/policy_lab")
    p.add_argument("--bench", default="results/benchmark")
    p.add_argument("--output", default="results/dashboard.html")
    a = p.parse_args(argv)
    build(a.history, a.lab, a.policy, a.bench, a.output)


if __name__ == "__main__":
    main()

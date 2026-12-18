# CPS310 Zombie Game

## Contributors
Daniel O'Keefe, Owen Bowers, Rahsaun Jeffrey

## About the Project
This CPS310 project is an agent-based zombie outbreak simulation. Civilians, armed civilians, and zombies move through a square arena and interact according to their own behaviors. Civilians try to avoid zombies, armed civilians can shoot nearby zombies, and zombies pursue humans and convert those they kill into new zombies.

The project began as a small Stage 1 prototype. **Stage 2 introduced a 10,000-agent configuration**, spatial partitioning, multiprocessing-assisted target searches, PostgreSQL run logging, and a redesigned Tkinter display. The merged game defaults to **1,000 agents** in the GUI for responsiveness; larger headless runs remain configurable.

## Extrapolation and empirical generator-response sensitivity

The follow-up `extrapolation_lab.py` evaluates real zombie-speed controls
**outside the values available during training and validation**. All physical
interventions remain headless and opt-in; the game's existing live GUI,
Kalman Filter and Owen's Thompson Sampling learner remain unchanged.

The experiment trains on speed multipliers **0.5×, 1.0× and 2.0×**,
then evaluates **0.35× and 2.5×** on six previously unseen seeds.
The entire training/validation/test split is seed-disjoint (18/6/6).
Regularization is selected only on development simulations. It compares
numeric-control ridge, blind-history ridge, announced-change ridge,
persistence and the existing Adaptive Kalman model over horizons 5/10/20.

A second test estimates the **empirical total response sensitivity** of
future zombie counts by running paired trajectories at multipliers
0.30×/0.40× and 2.40×/2.60×, comparing their finite differences with the
same finite difference of each forecasting model's predicted future counts.
Forecast inputs come from each trajectory's observed past through the
forecast origin; these are **different post-intervention histories**, not
a fixed-state partial derivative of the simulator or proof of its Jacobian.

```powershell
py -m unittest discover -s tests -v
py extrapolation_lab.py --agents 200 --ticks 160 --shift-tick 80 --window 20 --horizons 5 10 20 --output results/extrapolation
```

Outputs: `run_manifest.csv`, per-seed held-out MAE, `extrapolation_advantages.csv`,
`sensitivity_by_seed.csv`, `sensitivity_summary.csv`, the exact selected
penalties and seed partitions in `config.json`, plus full saved trajectories
and `EXTRAPOLATION_REPORT.md`. The [GitHub Actions workflow](.github/workflows/extrapolation-research.yml)
generates 108 headless simulation runs and retains the raw results as
a downloadable artifact for 30 days.

**Caution:** The physical simulator is stochastic. Even when initialized
with the same seed, altering the zombie dynamics can change later random-number
draws. Therefore, matched-path finite differences are empirical noisy
responses; they do not identify `G`, prove analytic continuation,
or settle admissible vs. inadmissible perturbation questions. All confidence
intervals are exploratory, seed-based, and not multiple-comparison corrected.

---

## Unseen zombie-speed multiplier generalization

The follow-up `speed_generalization.py` tests whether a trained forecasting
model transfers to **new physical control strengths** instead of memorizing
training intervention labels. The headless simulation runner now supports
continuous speed multipliers in the safeguarded range 0.25×–3×, while the
normal playable GUI and legacy discrete interventions are unchanged.

- **Known training and validation strengths:** 0.5×, 1.0×, 2.0×.
- **Strictly unseen final test strengths:** 0.75× and 1.5× (interpolation).
- **Independent seeds:** 30 fresh seeds (201–230), split into 18 training,
  six validation and six held-out test seeds; no seed appears in two splits.
- **Three identically trained linear model families:** blind history,
  announced intervention timing, and numeric intervention magnitude.
- **Benchmarks:** original Adaptive Kalman and naive persistence.
- **Training objective:** predict normalized population changes over
  horizons 5/10/20. Ridge regularization chosen solely using the
  known-multiplier validation trajectories; no test performance retuning.

```powershell
py -m unittest discover -s tests -v
py speed_generalization.py --agents 200 --ticks 160 --shift-tick 80 --window 20 --horizons 5 10 20 --output results/unseen_speed
```

The experiment saves every original simulation history, the run manifest,
validation penalty sweep, validation scores, held-out per-seed MAEs, paired
uncertainty intervals and `UNSEEN_SPEED_REPORT.md`. The
[GitHub Actions study](.github/workflows/unseen-speed.yml) runs the full
study and uploads the raw results as a 30-day downloadable artifact.

**Interpretation:** Both test strengths lie *within* the known training
range: this assesses interpolation, **not extrapolation**. Better MAE
on novel strengths suggests a transferable input-response relationship
but does not prove that a count-only model has identified the actual
agent-level transition generator `G`. All model evaluations must
report failures as well as improvements; uncertainty estimates use
seed-level bootstrap samples rather than correlated per-tick errors.
No live model or Owen's strategy model is replaced based on this pilot.

---

## Learned control type and magnitude study

`control_type_lab.py` extends the previous timing-only response study
to **learn a mapping from known intervention signals to future changes**.
It compares three regularized linear forecasters that receive successively
more information while sharing the same history features and training protocol:

- **Blind:** past/current zombie-count history only.
- **Timing:** history plus whether/when an intervention has occurred.
- **Typed:** history, timing, and the signed physical control input:
  zombie speed ×2 = +1.0 speed, speed ×0.5 = -0.5 speed, or
  bite damage ×2 = +1.0 bite. Controls are zero for unchanged runs.

Each forecaster predicts the future count *change*, not the entire
trajectory; its predictions are clipped to valid population bounds.
Training uses only seed-level training trajectories; ridge penalties
are picked separately for each model/horizon using **validation seeds**.
The six held-out test seeds are scored **once after selection**.
A model receiving a control type is privileged relative to a blind model;
it is not an oracle or a proven identification of the full generator `G`.

```powershell
# 30 independent simulation seeds, including three genuine physics changes:
py dynamics_lab.py --agents 200 --ticks 160 --seeds 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116 117 118 119 120 121 122 123 124 125 126 127 128 129 130 --shift-tick 80 --output results/typed_control/dynamics
py control_type_lab.py --input results/typed_control/dynamics --output results/typed_control/evaluation
```

Outputs include `validation_by_seed.csv`, `test_by_seed.csv`,
`test_paired_advantages.csv`, `config.json` with the seed split and
selected regularization penalties, and `TYPE_AWARE_REPORT.md`.
Results are paired by **seed and regime**, and their exploratory 95%
bootstrap intervals do not treat overlapping forecast origins as independent.
The [GitHub Actions workflow](.github/workflows/control-type-research.yml)
runs these trials and exports a 30-day artifact automatically.

All models observe zombie populations only through the prediction origin.
The typed baseline only learns a *linear approximation* to a response:
its observed benefit or failure does not prove whether a model has
learned the true nonlinear simulation generator. No changes are made
to the GUI, default Adaptive Kalman forecast, or Owen's Game Theory code.

---

## Forecast response curves, online detection, and known control input

`response_lab.py` extends real agent-dynamics experiments to study
**how quickly** a forecaster reacts after the rules change. It also
implements an online two-sided CUSUM alarm and a deliberately simple
comparison between forecasts with and without knowledge of the actual
intervention signal `u_t`.

```powershell
# Regenerate trajectories with 12 seeds not used in the previous dynamics pilot:
py dynamics_lab.py --agents 200 --ticks 160 --seeds 31 32 33 34 35 36 37 38 39 40 41 42 --shift-tick 80 --window 20 --horizons 5 10 20 --output results/response_study/dynamics
# Analyze adaptation over origin-age buckets, control signals and alarms:
py response_lab.py --input results/response_study/dynamics --output results/response_study/evaluation --window 20 --horizons 5 10 20 --warmup 25
```

**Models.** Naive persistence, unchanged Adaptive Kalman, an ordinary
history-only trend forecaster, and a forecaster that receives the *known
rule-intervention tick*. Both trend forecasters extrapolate with the
same prespecified 8-tick decay, but the informed version uses only
post-intervention observations to estimate its slope. Knowing `u_t`
does not mean knowing the future, identifying the true generator, or
having an input-output model of the zombie physics. The control-aware
forecast is an intentionally limited **information advantage baseline**.

**Detection.** CUSUM observes only one-tick zombie-count changes,
calibrates from the first 25 observations, then raises an online alarm
when its accumulated deviation exceeds a fixed threshold. The
intervention time is *not* supplied to the detector. Report **false
alarms** and missed detections alongside mean detection delay; a
control trajectory has no genuine change and therefore all of its
alarms are false detections. No look-ahead is permitted.

Outputs include `origin_errors.csv`, `adaptation_by_seed.csv`,
`u_advantages.csv`, `detector_outcomes.csv`, a readable
`RESPONSE_REPORT.md`, and `config.json`. Errors are grouped by
forecast origin age (0–9, 10–24, 25–49, 50+ ticks after change),
then paired by seed before computing exploratory confidence intervals.
Forecasts crossing the intervention time are omitted.

The [automated response-study workflow](.github/workflows/response-research.yml)
runs this complete study on twelve new seed IDs and uploads all raw
histories and computed results in a GitHub artifact. The live game,
Owen's learner and current Kalman predictions are unchanged.

---

## True generator-side dynamics interventions

The research platform can now intervene in the **actual game dynamics**, not
just the observed population counter. Opt-in, headless experiments can
double zombie speed (`zombie_speed_x2`), halve speed
(`zombie_speed_half`), or double bite damage (`zombie_bite_x2`) at
a designated simulation tick. Newly converted zombies inherit the active
intervention, so the changed mechanics remain consistent throughout the
post-shift run.

```powershell
# 12 paired seeds, three actual dynamics interventions plus control
py dynamics_lab.py --agents 200 --ticks 160 --seeds 1 2 3 4 5 6 7 8 9 10 11 12 --shift-tick 80 --window 20 --horizons 5 10 20 --output results/dynamics_lab

# Optional more demanding study:
py dynamics_lab.py --agents 1000 --ticks 160 --seeds 31 32 33 34 35 36 37 38 39 40 41 42 --shift-tick 80 --output results/dynamics_1000
```

The `dynamics_lab.py` outputs record per-seed and per-phase model MAE for
persistence, Adaptive Kalman, and rolling trend; actual final zombie and
human populations; seed-paired changes and 95% exploratory bootstrap
intervals; plus full control and intervention histories. Cross-boundary
forecasts (origins before a change but targets after) are excluded.
`DYNAMICS_REPORT.md`, `config.json`, and CSVs are written under
`results/`, not committed to Git.

The [true-dynamics Actions workflow](.github/workflows/true-dynamics.yml)
runs the 200-agent 12-seed study on pull requests and supports an explicit
1,000-agent option when manually dispatched. All data are retained as a
downloadable 30-day artifact. Changing simulation mechanics is materially
different from the earlier **sensor-only offset** experiment. A changed
mechanism does **not** guarantee a detectable population shift, however:
inspect the observed population trajectories. Different mechanics may
also consume randomness differently after the intervention, so seed
matching alone does not establish causal effects.

The playable GUI, Owen's Thompson learner, and original Adaptive Kalman
filter remain unchanged by default. Do not replace them based only on a
pilot or on uncorrected multiple exploratory comparisons.

---

## Executed recurrent forecasting benchmark

The held-out validation workflow now runs **CPU-only PyTorch GRU and LSTM
training** on the same 30-seed, 200-agent histories used for persistence,
Adaptive Kalman and ridge comparisons. It saves per-model validation and
test MAE and a diagnostic comparison table for every candidate, while
still choosing the official model **using validation seeds only**.
Running deep learning is not evidence that it beats persistence;
the GitHub Actions report records the actual observed outcomes.

The complete results are available as a GitHub Actions artifact from
[held-out validation runs](https://github.com/dokeefe414/CPS310-Zombie-Game/actions/workflows/heldout-validation.yml).
Use `py holdout_validation.py --input results/holdout/history --output
results/holdout/neural --neural --epochs 8` to repeat locally after
installing PyTorch. Neural models remain experimental and are not
connected to the Tkinter live forecaster.

---

## Held-out validation and experimental GRU/LSTM comparison

This next research phase adds **true seed-disjoint training, validation and
test groups** (60/20/20, for 30 seeds: 18 training / 6 validation /
6 held-out testing). It compares persistence and the unchanged Adaptive
Kalman Filter with a trained regularized **ridge forecaster**. GRU and LSTM
models are optional (PyTorch is *not* needed for the default pipeline).

Training uses only windows from training trajectories. Validation chooses
a model separately at each forecast horizon using **normalized MAE**;
the held-out seeds are evaluated only after those choices are frozen.
Forecast windows contain observations only through the forecast origin;
future values are used solely to construct training targets or to score
predictions at their mature target ticks.

```powershell
# Generate a reproducible dataset of thirty independent simulations:
py experiment_runner.py --agents 200 --ticks 160 --seeds 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 --windows 20 --horizons 5 10 20 --output results/holdout/history
# Fit ridge on train seeds, select using validation seeds and evaluate on test seeds:
py holdout_validation.py --input results/holdout/history --output results/holdout/base --window 20 --horizons 5 10 20
# Prespecified observation-only shift, applied after tick 80:
py holdout_validation.py --input results/holdout/history --output results/holdout/sensor_shift --window 20 --horizons 5 10 20 --sensor-shift 80 --sensor-offset 0.05
# Optional heavyweight recurrent comparison — explicitly install PyTorch first:
py -m pip install torch
py holdout_validation.py --input results/holdout/history --output results/holdout/neural --neural --epochs 8
```

The `holdout_validation.py` outputs include per-seed validation and test
errors, per-model summaries, `selected_test_summary.csv` and a readable
`HOLDOUT_REPORT.md`; `config.json` records exact seed partitions and
the validation-selected model for each horizon. Initial capacity is known
from each trajectory's tick-zero human/zombie counts and is used only
for scale-normalization and forecast clipping.

The observation shift is an artificial *sensor offset*: it adds a bounded
5%-of-capacity bias after tick 80, without changing the underlying
agent decisions or the game policy. It is **not evidence of adaptation
to a changed generator**. Running the shifted scenario is a prespecified
sensitivity check, not permission to tune repeatedly on the test results.

The [30-seed held-out GitHub Actions workflow](.github/workflows/heldout-validation.yml)
runs the default ridge/Kalman/persistence comparison and the sensor stress
scenario. GRU/LSTM training is **manual-only**, because PyTorch costs
additional compute and its models must be validated before any claim
that neural forecasting is superior. The complete results are exported
as a 30-day GitHub Actions artifact. Existing live game behavior,
forecaster and Owen's Game Theory learner remain unchanged.

---

## Multi-regime validation (next research phase)

The 12-seed, 200-agent research pilot showed that the Adaptive Kalman Filter
could lose to the persistence baseline at small population sizes, despite
outperforming it in the earlier five-seed 1,000-agent study. The next step
is testing *both settings using matched new experiments* rather than
treating different horizons and regimes as directly comparable.

```powershell
# Run from project root; review the workload before large experiments:
py -m unittest discover -s tests -v
py multi_regime.py --agents 200 1000 --ticks 160 --seeds 1 2 3 --window 20 --horizons 5 10 20 --shift-fractions 0.4 0.6 --output results/multi_regime/medium
# Optional heavy experiment (must be initiated explicitly):
py multi_regime.py --agents 5000 --ticks 100 --seeds 1 2 --window 20 --horizons 5 10 20 --shift-fractions 0.5 --output results/multi_regime/large
```

`multi_regime.py` runs each combination of population size, seed, and
intervention tick with the original Thompson policy as the matched control
and the opt-in rush-only switch at the specified tick. It reuses the same
control trajectory across shift times and scores persistence, Adaptive
Kalman and rolling-trend predictions on exactly the same trajectory.

Outputs under `results/multi_regime/`:
- `run_manifest.csv`: runtime, completed ticks, early extinctions and final populations.
- `seed_metrics.csv`: model MAE by seed, agent count, regime, phase and horizon.
- `model_advantages_by_regime.csv`: positive values mean the candidate beats persistence.
- `intervention_effects_by_regime.csv`: positive values mean post-switch error
  is larger than matched control error.
- `MULTI_REGIME_REPORT.md`: per-regime, seed-bootstrap confidence intervals.
- `config.json` and individual control/shift histories for full reproduction.

All post-change comparisons **exclude predictions originating before the
intervention and targeting after it**. Comparisons never pool 200 and
1,000-agent MAEs or treat overlapping forecasts as independent seeds.
After strategy divergence, randomness consumption can differ, so the
experiments alone do not establish causality. Early extinction can
reduce completed forecast counts. No default forecasting or Game Theory
algorithm is changed.

[Multi-regime GitHub Actions workflow](.github/workflows/multi-regime.yml)
automatically runs a moderate 200/1,000-agent test on relevant pull
requests. A 5,000-agent variant is **manual-only** because its cost
can be substantial. GitHub's 30-day run artifact contains generated data;
raw results remain excluded from Git version control.

---

## Post-course AI research platform (experimental)

The original playable game remains `py Zombie_Game.py`. The tools below are
**opt-in headless research additions**, not claims of validated AI improvements.
The existing `models.py` Thompson Sampling implementation and normal GUI
defaults remain unchanged.

### 1. Generate a shared, seeded population dataset

```powershell
py -m pip install numpy matplotlib psycopg2-binary
py -m unittest discover -s tests -v
py experiment_runner.py --agents 1000 --ticks 300 --seeds 1 2 3 4 5 --output results/control_v1
```

### 2. Forecasting Model Lab

```powershell
py research_lab.py --input results/control_v1 --output results/model_lab --windows 50 --horizons 10 25 50
# Optional true ARIMA(1,1,0), fit separately from past observations:
py -m pip install statsmodels
py research_lab.py --input results/control_v1 --output results/model_lab_arima --arima
```

Outputs: `forecast_errors.csv` contains prediction-origin/target rows;
`model_metrics.csv` reports per-seed/horizon MAE and RMSE; and
`paired_confidence.csv` compares matched per-seed MAEs against persistence,
using a fixed-seed percentile bootstrap. Comparisons share the same population
trajectory within each seed. ARIMA is opt-in because repeated rolling fits can
be computationally expensive; a failed fit is omitted, **not treated as a
correct prediction**. The Kalman Filter itself is unchanged.

### 3. Game Theory strategy tests and adaptation research

```powershell
py policy_lab.py --agents 1000 --ticks 300 --seeds 1 2 3 4 5 --shift-tick 150 --output results/policy_lab
```

The original contextual Thompson Sampling policy is compared with
**opt-in** fixed rush/flank/rally controls. The lab records win rate, survival,
final zombie populations, population-area summary and per-seed histories.
Separately, it reruns matched seeded control and tick-150 rush-intervention
experiments, saving **Adaptive Kalman** pre/post model errors for both arms in
`paired_shift_model_errors.csv` (a gap previously noted in the project).
The full outputs include `policy_outcomes.csv`,
`policy_summary.csv`, `matched_phase_metrics.csv` and raw trajectories.
Different strategies may consume random numbers differently after they
diverge. Seed matching is useful but is **not enough for causal attribution**.
No policy has been declared superior before collecting outcomes.

### 4. Engine benchmarking

```powershell
# Small diagnostic first:
py benchmark_simulation.py --agents 100 --ticks 10 --workers 1 2 --seeds 1 --output results/benchmark_smoke
# Only attempt 1k, 5k and 10k on a machine with sufficient capacity:
py benchmark_simulation.py --agents 1000 5000 10000 --ticks 100 --workers 1 2 4 --seeds 1 2 3 --output results/benchmark
```

The benchmark measures real wall-clock seconds, ticks per second and average
milliseconds per completed tick, including multiprocessing overhead. It does
**not** claim 75–80% CPU usage, or that 10k agents can be processed in real
time. Early extinction can result in fewer completed ticks; always check
`completed_ticks` before interpreting timings. Results include individual
runs and a summary, plus the exact configuration.

### 5. Offline browser research dashboard

```powershell
py dashboard.py --history results/control_v1 --lab results/model_lab --policy results/policy_lab --bench results/benchmark --output results/dashboard.html
start results/dashboard.html
```

This creates a self-contained HTML dashboard with tabs for population history,
forecasting comparisons, seed-level uncertainty, Game Theory policies,
intervention effects and performance. Missing input datasets are explicitly
marked instead of manufacturing data. It works without a web server. This is
**an offline research dashboard**, not yet a live web replacement for Tkinter.
Regenerate the HTML after new experiment runs.

### 6. Research validation, uncertainties and adaptation timing

The earlier strategy-switch figure compared *persistence* errors rather than
matched Adaptive Kalman model errors. The new `research_report.py` converts
the full Model Lab and policy comparison outputs into seed-paired evidence,
including **Adaptive Kalman model MAE before and after intervention**,
seed-level uncertainty, and early-versus-late post-switch adaptation.

```powershell
# Use the datasets generated by the five commands above:
py research_report.py --lab results/model_lab --policy results/policy_lab --output results/research_report
```

Files: `RESEARCH_REPORT.md`, `model_advantages.csv`,
`strategy_advantages.csv`, `shift_effects.csv`, and
`adaptation_timecourse.csv`.

An independent GitHub Actions [research pilot workflow](.github/workflows/research-pilot.yml)
runs **12 matched seeds**, 200 starting agents, 160 requested ticks, and a
tick-80 strategy intervention. It uses horizons 5/10/20 and a window of 20;
all generated histories, model comparisons and the offline dashboard are
uploaded as a downloadable CI artifact. The pilot only demonstrates the
research workflow and provides exploratory evidence; **it must not be confused
with the full 1,000-agent experiment or with statistical proof**.

Seed-level 95% percentile bootstrap estimates are descriptive and unadjusted
for multiple comparisons. A CI that crosses zero is inconclusive; a small
seed count is designated a pilot. Different zombie strategies can consume
random draws differently, confounding causal claims about a policy change.
Adaptation buckets include only forecast-origin/target pairs *after* the
intervention (no future leakage or cross-phase labels).

For the next full-scale study, use 30 or more distinct seeds with 1,000 agents,
repeat interventions at several ticks, and preserve each dataset's parameters.
The full-scale experiment is **not automatically run by the small CI pilot**.

### Validation and project limits

- Run `py -m unittest discover -s tests -v` before merging and after pulling.
- Use the GUI manually to verify current agent behavior, orange forecast and controls.
- Headless CI does not verify Tkinter layout or PostgreSQL configuration.
- The fixed-strategy controls do not modify the original learner; when no
  experimental mode is selected, Thompson Sampling remains default.
- Bootstrapped intervals resample independent **seeds**, not overlapping
  per-tick forecasts, and are descriptive; sufficiently many seeds and
  multiple shift conditions remain necessary for rigorous conclusions.
- Results in `results/` are ignored by Git to avoid committing large data files.
- Team-owned strategic model changes should be reviewed with Owen.

---

## Documentation and Where to Start

This repository includes multiple reading paths so you can learn the project
without having to read every Python file from top to bottom.

| If you want to... | Start here |
| --- | --- |
| Understand the **overall design, OOP classes, where objects are created, and the tick loop** | [Architecture and code walkthrough](docs/ARCHITECTURE.md) |
| Understand **Owen's original Game Theory**, Thompson Sampling, the three strategies, context, and rewards | [Swarm Game Theory explained](docs/SWARM_GAME_THEORY.md) |
| Understand **your Adaptive Kalman Filter equations**, rolling windows, forecasts, and MAE/RMSE | [Forecasting mathematics and evaluation](docs/FORECAST_MATH.md) |
| Understand **how the two specializations interact**, testing boundaries, and future-safe changes | [Integration guide](docs/INTEGRATION.md) |
| Reproduce **the forecasting experiments and research results** | [Forecasting research notes](docs/FORECASTING.md) |
| **Run the game, troubleshoot Windows or PostgreSQL, or defend the project in class** | [Running and project defense guide](docs/RUNNING_AND_DEFENSE.md) |
| See the **six committed research images and their meanings** | [Forecasting figures](figures/forecasting/README.md) |

### Quick commands (Windows PowerShell)

```powershell
git switch main
git pull origin main
py -m pip install numpy matplotlib psycopg2-binary
py -m unittest discover -s tests -v
py Zombie_Game.py
```

The game uses the existing Thompson Sampling policy by default and displays
a 10-tick zombie-population forecast. For headless experiments, see the
[research reproduction commands](docs/FORECASTING.md). The interactive game
attempts to connect to PostgreSQL; check console messages to verify whether
run persistence actually succeeded.

### Important division of responsibilities

- **Game Theory:** `models.py` contains the original
  `LinearThompsonSwarmLearner`, which chooses among `rush`,
  `flank`, and `swarm_rally` based on local context and reward updates.
- **Time Series Forecasting:** `forecasting.py` estimates future zombie
  population from past counts. **It does not choose actions for zombies.**
- **Controlled experiment:** only an opt-in headless research run changes
  `strategy_mode` to `rush_only` at the configured intervention tick.
  Normal GUI operation keeps the original learner active.

These boundaries are verified by the integration tests, but tests alone do
not establish optimal gameplay, statistical significance, or complete
database correctness.

---

## Stage 1: Initial Prototype
The original prototype started with 25 civilians, 8 armed civilians, and 6 zombies. It demonstrated basic agent movement, chasing and fleeing, ranged attacks, bites and infection, health displays, and a live population graph. Stage 2 builds on those core interactions while changing several movement, combat, and rendering parameters.

## Stage 2: Implementation

### 1. Larger Simulation
The original Stage 2 configuration used a **1,200 × 1,200-unit** arena with **10,000 agents**. The merged GUI defaults to **1,000 agents** for responsiveness; larger populations remain available through the simulation API and headless experiments:

| Agent type | Initial count |
| --- | ---: |
| Civilians (`Human`) | 750 |
| Armed civilians (`ArmedHuman`) | 50 |
| Zombies (`Zombie`) | 200 |
| **Total** | **1,000** |

Agents are assigned random initial positions. The population can change as humans die or are converted into zombies, and zombies die from damage or starvation.

### 2. Object-Oriented Design
The simulation uses inheritance and polymorphism to share behavior while giving each agent type its own update logic:

- **`Agent`** is an abstract base class with position, speed, health, alive status, distance calculations, movement methods, arena-boundary checks, and damage handling. It declares an abstract `update()` method.
- **`Human(Agent)`** represents an unarmed civilian. It searches for nearby zombies and flees when threatened; otherwise, it wanders randomly.
- **`ArmedHuman(Human)`** extends civilian behavior with ranged attacks, shot damage, and a cooldown timer.
- **`Zombie(Agent)`** hunts humans, loses a small amount of health each tick, bites targets at close range, and triggers conversions when bites kill a human.
- **`SpatialGrid`** groups agents by position to make nearby-entity queries more efficient.
- **`SimulationPlayground`** owns the live agent collections, spatial grids, tick counter, multiprocessing worker pool, and simulation update sequence.
- **`SimulationGUI`** manages the Tkinter arena, status display, population graph, and end-of-run logging.
- **`DatabaseManager`** (in `db_manager.py`) creates the PostgreSQL tables and saves completed runs and sampled population histories.

Live agents are stored in Python lists (`humans` and `zombies`) during the simulation, rather than loaded from PostgreSQL every tick.

### 3. Agent Behavior and Combat
The current Stage 2 code uses these parameters:

| Property | Civilian | Armed civilian | Zombie |
| --- | ---: | ---: | ---: |
| Starting health | 100 | 100 | 130 |
| Movement speed | 2.4 | 2.1 | 2.28 |
| Detection / hunt radius | 28 | 28 (flee), 35 (attack) | 140 |
| Attack damage | — | 42 per shot | 52 per bite |
| Attack range | — | 35 | 3.8 |

Additional mechanics:
- Civilians and armed civilians move away from a detected nearby zombie; otherwise they wander at 40% of their base speed.
- Armed civilians have a seven-tick shot cooldown, with a randomized initial cooldown.
- Zombies lose 0.012 health per tick from starvation.
- A successful zombie bite restores up to 25 health, capped at the zombie's maximum health.
- If a bite kills a human, a new zombie is queued at that human's position and added after the current update sequence.
- Agents are kept within arena boundaries, and dead agents are removed from the active collections after each tick.

### 4. Spatial Partitioning and Multiprocessing
A major Stage 2 change is reducing the cost of finding nearby targets among thousands of agents.

**Spatial grids:** The `SpatialGrid` class divides the arena into **80-unit cells**. At the start of each tick, the simulation rebuilds separate grids for humans and zombies. A search examines candidate agents in cells overlapping the requested radius, instead of always scanning every agent in the arena.

**Parallel target finding:** When multiprocessing is enabled and more than one worker is configured, `SimulationPlayground._parallel_target_search()` uses Python's `ProcessPoolExecutor`. It creates serializable snapshots of agent positions, splits target-finding queries into chunks, and distributes them among worker processes. Workers return indexes of nearest in-range targets; the main process maps those indexes back to live agent objects.

The original Stage 2 entry point configured **four worker processes**; the merged GUI currently defaults to **one worker** to reduce Windows multiprocessing overhead. The agent `update()` calls and state changes are then performed sequentially in the main process. In other words, **nearest-target calculations are parallelized, but movement, combat, and event application are not**. This helps avoid concurrent mutations of live agents.

Spatial partitioning also supports the non-multiprocessing path. The implementation is intended to reduce search work, but actual speedup has not been established by published benchmarks in this repository.

### 5. Simulation Tick Sequence
Each call to `SimulationPlayground.step()`:

1. Increments the tick counter and clears the pending-new-zombies list.
2. Rebuilds the human and zombie spatial grids.
3. Performs multiprocessing-assisted target searches if enabled with more than one worker.
4. Updates all humans, including armed civilians and their attacks.
5. Updates all zombies, including starvation, pursuit, bites, and conversions.
6. Clears temporary parallel-target references.
7. Adds newly converted zombies and removes dead agents.

Because spatial grids and parallel target snapshots are built **before** movement and attacks for that tick, target selection uses the positions and alive states captured at the start of the tick. This is an implementation detail to keep in mind when evaluating simulation behavior.

### 6. PostgreSQL Database Integration
Stage 2 includes a `DatabaseManager` class using **psycopg2** to connect to PostgreSQL and create two tables automatically if they do not already exist:

**`simulation_runs`** stores one record per completed run, including:
- Unique run ID and recording timestamp
- Initial regular-civilian, armed-civilian, and zombie counts
- Total number of ticks
- Final outcome (human containment or zombie extinction of humans)

**`population_snapshots`** stores sampled population history linked to a run:
- Snapshot ID and associated run ID
- Tick number
- Human count
- Zombie count

The simulation records human and zombie population counts in memory as it runs. When either side reaches zero, the GUI calls `save_run()` to insert the run metadata and a **downsampled batch** of population snapshots. The snapshot stride is calculated from the history length to reduce database write volume. `psycopg2.extras.execute_values` performs the batch insert.

**Important:** The current implementation does **not** persist each individual agent's coordinates, health, or combat events. Database writes occur at the end of a naturally completed simulation, and the GUI also attempts to save a run labeled `TERMINATED_EARLY (Manual Exit)` when the user closes the window after at least one tick. Database availability and credentials affect whether those writes succeed.

### 7. Tkinter Visualization
The Stage 2 GUI uses a dark-themed Tkinter interface with a simulation arena and a live population graph.

- **Cyan:** civilians (unarmed humans)
- **Yellow:** armed humans
- **Red:** zombies
- **Orange:** future zombie-population forecast

The GUI displays these **four separately labeled, color-coded categories** in a
legend above the simulation; it does not group armed and unarmed humans under
the same cyan label.

Agents are drawn as small rectangles, allowing the interface to represent much larger populations than the original prototype. A status bar shows the tick number, surviving civilians, armed civilians, zombies, and total population. The graph tracks human and zombie counts over time and samples its plotted points to limit drawing work.

**Live forecasting readout (presentation-friendly):** Above the arena, a prominent orange
number continuously reports **ZOMBIES IN N TICKS** (default N=10), along with the
current zombie count, predicted change, model MAE, persistence MAE, and
selected sliding window. Use **Predict ticks ahead** (1–200) and **Apply** (or
the spinner arrows / Enter) to change N without restarting the simulation.
Both the **Sliding window** and **Predict ticks ahead** controls are directly
under the orange forecast number at the **top of the window**, above the
simulation canvases, so they remain reachable on shorter laptop displays.
The forecast number refreshes after **every simulation tick**, even though the
arena and graph are redrawn every fourth tick.
The orange future graph line now occupies a reserved **27% of the chart width**
regardless of how many observed ticks have elapsed, with a clearly marked
future boundary and endpoint; the graph retains the original population scale.
The numeric readout displays **two decimal places** for the forecast and change,
so small trends are visible without fabricating a steeper prediction. A nearly
flat orange line can still be a valid output when the estimated trend is near zero. Changing N or the window
replays recorded observations to calculate MAE for the new setting;
forecast scores only use predictions whose future target ticks have occurred.
The numerical forecast is for the zombie population, not a command that changes
Game Theory or agent behavior. Forecasts and scoring remain in memory during GUI
play; PostgreSQL stores population history, not predicted values.

The merged GUI redraws the arena and graph every fourth simulation tick, while simulation and forecasting still update each tick. The update loop is scheduled with Tkinter's `after(20, ...)`. This is a requested delay between GUI callbacks, **not a guaranteed simulation frame rate**. A run ends when all humans or all zombies have been eliminated, at which point the GUI displays the winning side and attempts to log the results.

### 8. Running Stage 2

**Requirements**
- Python 3.10+ (the code uses modern type annotations)
- Tkinter (often included with Python; some Linux installations require a separate system package)
- PostgreSQL server
- Python package `psycopg2` (or `psycopg2-binary` for a convenient local development installation)

Install the Python database driver:

```bash
py -m pip install numpy psycopg2-binary matplotlib
```

Create a PostgreSQL database and a user with permission to connect and create tables. The current entry point expects database `zombie_db` on `127.0.0.1:5432`, using role `zombie_admin`. **Update the connection settings in `Zombie_Game.py` and `db_manager.py` for your local environment. Do not reuse or commit real database passwords.** The current source contains a hardcoded development password; moving credentials to environment variables is recommended.

Then run:

```bash
py Zombie_Game.py
```

The program attempts to initialize the database schema at startup. Database setup or write errors are printed to the console. A running PostgreSQL instance and correct credentials are required for successful persistence.

### 9. Stage 2 Status and Future Improvements
**Implemented in the current source:** configurable large-population simulation (1,000-agent GUI default), updated agent rules, spatial grids, multiprocessing-assisted nearest-target searches, Tkinter visualization, PostgreSQL schema creation, and end-of-run population-history logging.

**Areas for testing or improvement:**
- Benchmark sequential versus multiprocessing performance at different population sizes.
- Measure simulation tick times and GUI rendering overhead.
- Validate behavior when multiple agents target the same entity in one tick.
- Move database credentials to environment variables.
- Expand automated integration coverage, dependency documentation, and database failure handling.
- Consider optional intermediate checkpoints for long-running simulations.

The source shows these features have been coded; it does not by itself establish that the complete 10,000-agent configuration has been performance-tested or runs at a particular speed.

---

## Time Series Forecasting Specialization — Daniel O'Keefe

This specialization was developed on the
[`feature/time-series-forecasting` branch](https://github.com/dokeefe414/CPS310-Zombie-Game/tree/feature/time-series-forecasting)
and integrated through [pull request #3](https://github.com/dokeefe414/CPS310-Zombie-Game/pull/3).
It **preserves Owen's Game Theory / Thompson Sampling implementation**.
It observes the existing simulation's population history and does not change
the Thompson Sampling learner in `models.py`. The optional research-only
strategy intervention is described below; the normal GUI still uses the
original Thompson Sampling policy.

### Research question

**How does sliding-window length affect the accuracy and adaptability of
online zombie-population forecasting, especially when agent strategies change?**

### What has been implemented

| Component | Purpose |
| --- | --- |
| `forecasting.py` | Sliding-Window Adaptive Kalman Filter (AKF), population predictions, and online error tracking |
| `Zombie_Game.py` integration | Live 10-tick zombie forecast, dashed orange forecast line, 10-tick MAE, and 20/50/100-tick window controls |
| GUI performance controls | Draw every fourth tick; show average simulation-step and rendering times; start at 1,000 agents |
| `experiment_runner.py` | Reproducible, headless, seed-controlled experiments with full tick-by-tick population CSV exports |
| `plot_experiments.py` | Research figures for population trajectories and 10/25/50-tick forecast errors |
| `tests/test_forecasting.py` and `tests/test_experiments.py` | Forecasting and experiment regression tests |
| `tests/test_swarm_integration.py` | Regression tests for default Thompson action selection, all three actions, posterior updates, optional research intervention, clock advancement, and forecast-window replay |
| `docs/FORECASTING.md` | Detailed model assumptions, methodology, commands, and limitations |
| `docs/INTEGRATION.md` | Integration architecture, ownership boundaries, regression-test matrix, review instructions, and release checklist |

**Model:** A two-state Kalman Filter tracks zombie count and estimated
growth rate. Its rolling window (20, 50, or 100 observations) estimates recent
innovation variance **and** recent observed population changes. Forecasts
shrink noisy trends toward a persistence prediction and reduce excessive
long-horizon extrapolation. These adjustments are heuristic; performance must
be established empirically.

**Baseline:** Persistence (predict the population will remain unchanged).
We compare against this baseline with MAE, RMSE, and
`skill = 1 - model_MAE / baseline_MAE`; positive skill is better.

### Research experiments completed so far

1. **Initial three-seed experiment (1,000 agents, 250 ticks):** The first
   forecast implementation produced identical results for 20/50/100 windows
   and was worse than persistence at every reported horizon.
2. **Revised three-seed experiment:** Directly using rolling population
   changes and conservative trend extrapolation reduced forecasting errors
   substantially; windows now produce different predictions. The model
   still does **not** outperform persistence on every seed or horizon.
3. **Controlled strategy intervention (five seeds, 1,000 agents, 300 ticks):**
   At tick 150, the research runner optionally switches zombie action
   selection from Thompson Sampling to a fixed `rush_only` action.
   `phase_metrics.csv` compares pre/post forecasting performance using
   only forecast origin/target pairs from the same phase. Across the
   supplied five-seed results, performance varies by seed and horizon;
   many, but not all, comparisons have positive skill.

4. **Matched no-intervention control (five seeds, 1,000 agents, 300 ticks):**
   The same seeds were run without switching zombie strategies. For the
   50-observation window, mean model MAE versus persistence MAE was
   **2.66 vs 2.79** at 10 ticks, **4.86 vs 5.16** at 25 ticks, and
   **7.82 vs 8.33** at 50 ticks (pooled skill approximately +4.7%,
   +5.8%, and +6.1%, respectively). These are descriptive five-seed
   results, not statistical significance claims. The model is not better
   on every seed/window/horizon combination.

5. **Matched phase comparison (five seeds):** The no-intervention
   population histories and intervention `phase_metrics.csv` were compared
   using the same tick-150 phase boundary. Pre-intervention persistence
   MAEs match exactly. Post-intervention persistence MAE (control vs
   strategy switch) is **2.51 vs 2.61** at 10 ticks, **4.81 vs 5.32**
   at 25 ticks, and **8.10 vs 9.55** at 50 ticks. The corresponding
   relative increases are **4.1%, 10.6%, and 17.9%**. Importantly,
   the paired differences vary substantially across seeds and are not
   uniformly positive. These descriptive results do not establish a
   statistically significant strategy effect. The intervention model's
   post-phase MAEs for window 50 are 2.48, 5.05, and 9.17 respectively;
   its full matched-control model MAEs have not yet been calculated.

**Important:** The strategy intervention is not yet proof of a measurable
distribution shift. The matched no-intervention run is complete, but a
paired model-error comparisons, uncertainty estimates, and explicit
change-point analysis are still needed. The experiment does not reset the
forecaster at the intervention, so adaptation can be studied. Raw results
remain local under `results/` (ignored by Git) unless selected figures
are intentionally committed.

### Reproduce the experiments (Windows PowerShell)

```powershell
py -m pip install numpy psycopg2-binary matplotlib
py -m unittest discover -s tests -v

# Interactive game
py Zombie_Game.py

# Revised forecasting benchmark
py experiment_runner.py --agents 1000 --ticks 250 --seeds 1 2 3 --output results/forecasting_v2
py plot_experiments.py --input results/forecasting_v2

# Controlled strategy intervention
py experiment_runner.py --agents 1000 --ticks 300 --seeds 1 2 3 4 5 --shift-tick 150 --output results/shift_v1
py plot_experiments.py --input results/shift_v1

# Matched no-intervention control (completed locally; compare phase results next)
py experiment_runner.py --agents 1000 --ticks 300 --seeds 1 2 3 4 5 --output results/control_v1
```

Headless experiments do not require the PostgreSQL server to be running,
but the simulation module's Python imports still require the packages above.
The interactive GUI retains its existing PostgreSQL integration.

### Research figures

Selected figures belong in `figures/forecasting/`. **All six research images are committed on `main`.**

**1. Working game and live 10-tick forecast**

![Simulation with live zombie forecast](figures/forecasting/Simulation_forecast.png)

**2. Population dynamics**

![Human and zombie population over time](figures/forecasting/population_trajectory.png)

**3. 10-tick forecasting error versus persistence**

![Adaptive Kalman versus persistence MAE at 10 ticks](figures/forecasting/mae_h10.png)

**4. 25- and 50-tick forecasting errors**

![25-tick forecast error](figures/forecasting/mae_h25.png)

![50-tick forecast error](figures/forecasting/mae_h50.png)

**5. Strategy intervention and control comparison**

![Post-intervention persistence forecasting error: control versus strategy switch](figures/forecasting/strategy_shift_comparison.png)

*This comparison shows persistence-baseline error (population predictability),
not a direct comparison of Adaptive Kalman model errors.*

See [the forecasting research documentation](docs/FORECASTING.md)
for implementation details and experimental limitations.

### Next research milestones

- Compute matched control-versus-intervention **Adaptive Kalman model**
  error by seed and phase, in addition to the completed persistence comparison.
- Measure how soon forecast error changes after tick 150.
- Repeat across more seeds, report run-to-run variability and uncertainty,
  and benchmark 1k/5k/10k-agent runtime.
- Continue to regression-test the forecasting and Game Theory integration after future changes; have both contributors review substantive edits.

### Integration, ownership, and merge readiness

The normal GUI uses **Thompson Sampling by default**. `models.py` is unchanged on this branch; the simulation's only policy-selection change is an **opt-in** `rush_only` setting for the controlled experiment. The forecasting model reads population observations after each simulation tick and does not write to the learner or select zombie actions. Switching the 20/50/100 window replays observed zombie counts without restarting the simulation.

Additional regression tests in `tests/test_swarm_integration.py` specifically check the compatibility boundary: action dispatch for `rush`/`flank`/`swarm_rally`, reward/posterior updates after bites, learner sampling-clock advancement, research-mode opt-in, and forecaster-window replay. **CI verification:** GitHub Actions [Forecasting tests, run #37](https://github.com/dokeefe414/CPS310-Zombie-Game/actions/runs/43351907498) completed successfully on the feature branch, including the expanded regression suite. Tests do not replace a manual GUI smoke test, PostgreSQL verification, or teammate review.

**Integration verification and ongoing maintenance:**
1. Run `py -m unittest discover -s tests -v` after pulling new changes.
2. Run `py Zombie_Game.py`; verify agents move, armed civilians shoot, zombies pursue/bite, the orange forecast updates, and window controls work. Confirm persistence independently when PostgreSQL is configured.
3. Preserve the default Thompson Sampling policy and the original `models.py` implementation; coordinate future changes to the game-theory pathway with its contributor.
4. Review the regression-test and CI history in [PR #3](https://github.com/dokeefe414/CPS310-Zombie-Game/pull/3) and [the integration guide](docs/INTEGRATION.md).

See [integration architecture and review checklist](docs/INTEGRATION.md) and [forecasting research notes](docs/FORECASTING.md).

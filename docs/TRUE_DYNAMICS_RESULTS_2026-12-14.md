# Actual zombie-dynamics intervention — December 14, 2026

## Experiment and provenance

- [Successful 12-seed GitHub Actions run](https://github.com/dokeefe414/CPS310-Zombie-Game/actions/runs/49321442925).
- [Complete reproducible CSV histories, metrics and report](https://github.com/dokeefe414/CPS310-Zombie-Game/actions/runs/49321442925/artifacts/16773975725) (artifact subject to 30-day retention).
- 200 agents, 12 paired seed IDs (1–12), 160 requested ticks, tick-80 intervention.
- Three opt-in, **actual agent dynamics** perturbations:
  - Double zombie movement speed.
  - Halve zombie movement speed.
  - Double zombie bite damage.
- Unchanged Thompson Sampling game theory policy in every arm.
- Normal GUI mechanics and existing Kalman forecasting models remain intact.
- Compare the full population trajectories against same-seed control runs;
  exclude forecast origins before/targets after the intervention.
- Forecasts: persistence, current Adaptive Kalman and rolling trend,
  window 20 and horizons 5, 10 and 20.

## Outcome: doubling zombie speed matters substantially

Mean seed-paired final zombie increase: **+79.750**,
with exploratory 95% bootstrap interval **[+65.833, +93.500]**.

| Forecast horizon | Naive MAE increase | Adaptive Kalman MAE increase | Rolling-trend MAE increase |
| --- | ---: | ---: | ---: |
| 5 ticks | +4.841 | +3.184 | +2.650 |
| 10 ticks | +9.951 | +6.787 | +4.861 |
| 20 ticks | +19.292 | +14.348 | +9.477 |

These values are **post-intervention error differences versus the unchanged
control**, *not* absolute forecast MAEs or direct pairwise comparisons of
the three methods. All three forecasters faced a more dynamic trajectory
than the corresponding control; this does not by itself establish which
forecaster best identifies the true generator.

## Outcomes under other genuine changes

| Intervention | Average final zombie difference | Exploratory 95% seed-bootstrap interval |
| --- | ---: | ---: |
| Halve speed | +0.000 | [-0.667, +0.583] |
| Double bite damage | +0.083 | [+0.000, +0.250] |

Halving speed slightly reduced the post-shift Kalman MAE versus the matched
control: **-0.055, -0.089 and -0.147** at horizons 5/10/20.
Doubling bite damage had nearly zero mean effects on Kalman MAE:
**-0.001, -0.001 and -0.003** at horizons 5/10/20.

A mechanic can change without producing a large change in the measured
population dynamics. The mechanism applied is not the same as a
*demonstrated observable distribution shift*.

## Quality checks

- Automated unit and integration tests passed.
- CI executed all 12 seeds × 4 arms = **48** genuine simulation runs.
- Regression tests verify unchanged conversion mechanics by default,
  changed dynamics for newly converted zombies, invalid intervention
  rejection, and reproducible pre-shift trajectories.
- Research code saves population histories, per-seed pre/post model MAE,
  final populations and seed-level bootstrap summaries.
- Before tick 80, paired paths coincide; differences in pre-shift
  forecast MAE are exactly zero, as expected.

## Research limitations

1. The altered simulation can consume random draws differently after
   intervention, so seed pairing is not a clean causal experiment.
2. All confidence intervals are exploratory and uncorrected for multiple
   comparisons. Do not infer general results from this single configuration.
3. Comparisons are based on 12 seeds at 200 agents; fresh holdout seeds,
   1,000-agent runs and multiple change times are needed.
4. The forecasters only observe population counts; they are not directly
   given the intervention control input or the actual generator state.
5. All forecasts start from the observed current state, which can already
   reflect prior changes. Lower error is not proof of generator identification.
6. A follow-up study should compare **normalized prediction skill** and
   measure response latency, detectability, and approximate admissibility.

## Next research question

When speed changes at tick 80, does the forecaster adapt to the *new
dynamical law*, or does its subsequent accuracy simply improve after
it accumulates observations from the new distribution?

A strong next experiment would inspect forecast response vs
generator intervention, hold out new seeds/conditions, assess
detection delay, and compare a forecaster that does *not* receive
the intervention signal with one that explicitly observes the
intervention variable `u_t`.

No live-game model or Owen's original Thompson learner should be
modified until further independent validation.

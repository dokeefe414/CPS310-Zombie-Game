# Research pilot — 12 seeds, 200 agents, 160 ticks

**Date:** 2026-12-14. **Status:** Completed pilot, descriptive evidence,
not a generalizable or causal finding.

## Reproduction and provenance

- [GitHub Actions run 49313308438](https://github.com/dokeefe414/CPS310-Zombie-Game/actions/runs/49313308438):
  tests, all experiment stages, research report, dashboard, artifact upload passed.
- [Download full pilot dataset and offline dashboard](https://github.com/dokeefe414/CPS310-Zombie-Game/actions/runs/49313308438/artifacts/16766435183)
  (GitHub Actions artifact; 30-day retention, may require GitHub sign-in).
- The workflow and analyses are implemented by
  [research-pilot.yml](../.github/workflows/research-pilot.yml),
  [research_lab.py](../research_lab.py),
  [policy_lab.py](../policy_lab.py) and
  [research_report.py](../research_report.py).
- 12 independent seed IDs (1–12); 200 initial agents; up to 160 ticks;
  window 20; forecast horizons 5, 10 and 20; intervention at tick 80.
- Model comparisons use the same recorded trajectories within each seed.
  Interventions and strategy comparisons can diverge in random-number
  consumption. Seed matching is not a guarantee of causal comparability.

## Finding 1 — forecasting generalization is not established

MAE advantage is **naive MAE minus model MAE** (positive means the
candidate model is better). Mean paired seed differences:

| Prediction horizon | Adaptive Kalman MAE advantage | 95% seed bootstrap interval |
|---|---:|---:|
| 5 ticks | -0.015 | [-0.018, -0.012] |
| 10 ticks | -0.018 | [-0.023, -0.014] |
| 20 ticks | -0.015 | [-0.027, -0.003] |

The rolling-trend comparator also lost to persistence: -0.129, -0.204
and -0.357 MAE advantage at horizons 5, 10 and 20 respectively.

**Interpretation:** For this low-count, relatively short 200-agent
pilot, persistence is the strongest of these three tested models. This
does **not** contradict the earlier five-seed **1,000-agent** experiment
where the Adaptive Kalman model had modest positive MAE advantages at
10/25/50 ticks. Different workloads and horizons matter. Do not select
the winner from a pooled, unmatched mixture of those settings.

## Finding 2 — the learner has not proven policy superiority

Differences below are **Thompson minus fixed rush**:

| Outcome | Average seed-paired difference | 95% bootstrap interval |
|---|---:|---:|
| Final zombies | -3.833 | [-5.667, -1.833] |
| Sum of zombie populations over time | -304.500 | [-468.260, -143.400] |
| Zombie win indicator | 0.000 | [0.000, 0.000] |

In this pilot, fixed rush produced more zombies than contextual Thompson
Sampling. Differences versus fixed flank and rally on final zombie count
had intervals spanning zero. No victories were recorded within the
short trial conditions, so the win-rate measure is uninformative here.

**Interpretation:** Thompson Sampling is an implemented adaptive policy,
not an empirically established better policy. Next studies should
compare matched initial states over longer horizons and investigate
the effect of reward design, exploration and random-number streams.
Do not change Owen's model without review.

## Finding 3 — policy intervention effects are not clearly detectable

Switch-minus-control Adaptive Kalman **post-intervention** MAE differences:

| Horizon | Mean MAE difference | 95% seed bootstrap interval |
|---|---:|---:|
| 5 ticks | +0.031 | [-0.008, +0.075] |
| 10 ticks | +0.054 | [-0.012, +0.122] |
| 20 ticks | +0.050 | [-0.051, +0.153] |

All three intervals cross zero. Pre-intervention paired differences
are exactly zero, as expected from identical same-seed trajectories
before the strategy switch.

The adaptation-timecourse analysis also grouped errors by forecast
origin age after tick 80. Most intervals overlapped zero. Some small
horizon-5/10 windows showed positive pilot intervals, but **multiple
comparisons are uncorrected**, and these isolated buckets cannot
establish delayed adaptation or a causal shift effect.

## Methodological limitations

1. The experiment uses only 12 seeds, one agent count and one intervention
   time; confidence intervals are exploratory.
2. Forecast-origin observations overlap heavily; uncertainty resamples
   seeds, not individual ticks.
3. Fixed-policy and strategy-switch simulations can consume different
   random streams after diverging, confounding policy comparisons.
4. Strategy measures (zombie counts, wins) should not be confused with
   prediction accuracy (MAE).
5. Policy win rate is especially uninformative when no side reaches a
   decisive outcome during the requested 160 ticks.
6. Results do not justify automatically modifying the forecasting model
   or Thompson Sampling learner.

## Evidence-driven next experiment

Run a **multi-regime validation grid** using 200, 1,000, and if feasible
5,000 agents; multiple seeds, longer simulations and several shift ticks.
Compare persistence, Adaptive Kalman and optional ARIMA on exactly
the same observed trajectories. Report *per-regime* advantages, not
only aggregate rankings. For the policy comparison, measure
survival, exposure and strategy selection distribution, and make
randomness coupling explicit. Require an out-of-sample advantage
before changing the default forecasting or zombie policy.

The complete raw results and browser dashboard are in the workflow
artifact linked above. The repository does not commit raw experiment
histories to Git.

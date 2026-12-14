# Multi-regime validation results — December 14, 2026

## Status and reproducibility

- **CI run:** https://github.com/dokeefe414/CPS310-Zombie-Game/actions/runs/49314153788
- **Full data artifact:** https://github.com/dokeefe414/CPS310-Zombie-Game/actions/runs/49314153788/artifacts/16763889241
  (GitHub Actions artifact, 30-day retention; may require sign-in)
- **Settings:** 200 and 1,000 agents, seeds 1–3, 160 requested ticks,
  20-tick adaptive/rolling windows, horizons 5/10/20, with
  rush-only strategy interventions at ticks **64** and **96**.
- **Code:** `multi_regime.py`; `.github/workflows/multi-regime.yml`;
  `tests/test_multi_regime.py`.
- **Validation:** GitHub regression suite, full experiment and output verification
  all completed successfully. The optional 5,000-agent run was *not run*.

These runs are **exploratory, with only three independently seeded trials per
agent count**. Even bootstrap intervals excluding zero should not be treated
as proof of model superiority at this sample size.

## Main result: prediction performance depends on agent scale and intervention

Positive MAE advantage means the candidate forecasts better than
persistence (naive MAE minus model MAE). Selected **matched, control-arm,
post-boundary** findings:

| Agents | Boundary | Horizon | Adaptive Kalman advantage | 95% seed bootstrap interval |
|---|---:|---:|---:|---|
| 200 | 64 | 5 | -0.011 | [-0.026, -0.002] |
| 200 | 64 | 10 | -0.011 | [-0.020, -0.003] |
| 200 | 96 | 10 | -0.010 | [-0.017, 0.000] |
| 1,000 | 64 | 5 | +0.082 | [-0.032, +0.222] |
| 1,000 | 64 | 10 | +0.229 | [-0.104, +0.593] |
| 1,000 | 64 | 20 | +0.473 | [-0.126, +0.887] |
| 1,000 | 96 | 10 | +0.369 | [-0.142, +0.924] |
| 1,000 | 96 | 20 | +0.686 | [-0.245, +1.443] |

The 200-agent results often slightly favor persistence. The 1,000-agent
control trajectories show positive **mean** Adaptive Kalman MAE advantage,
but the intervals cross zero. Different agent counts, horizons and
post-boundary segments must be reported separately rather than pooled.

Rolling-trend forecasting was frequently worse than persistence in the
200-agent regime. In some 1,000-agent control segments, its average
advantage was positive but variable. No model is a guaranteed winner.

## Intervention comparison

For a 1,000-agent switch at tick 96, the switch-minus-control
post-intervention Adaptive Kalman MAE differences were:

| Horizon | Switch minus control MAE | 95% seed bootstrap interval |
|---|---:|---|
| 5 | +0.277 | [-0.378, +1.062] |
| 10 | +0.342 | [-0.151, +1.277] |
| 20 | -0.348 | [-1.218, +0.178] |

All three intervals include zero. With a tick-64 switch, results
also varied in sign, without a clear, consistent forecasting disadvantage.

Before the interventions, paired differences are exactly zero by
construction: a fixed seed produces the same history until the
policy is switched. **After** switching, the two simulations can consume
different random-number streams, so these are not clean causal effects.

## Improvements implemented

- Repeatable population-size/seed/intervention grid.
- Reuse matched no-intervention trajectories across proposed shift times.
- Evaluate persistence, current Adaptive Kalman and rolling-trend models
  using the same observations.
- Compare each agent size, change time, forecast horizon and phase
  **independently**; never combine incomparable MAE scales.
- Exclude forecast-origin/target pairs crossing the intervention boundary.
- Save `run_manifest.csv` (including early-extinction flags),
  `seed_metrics.csv`, `model_advantages_by_regime.csv`,
  `intervention_effects_by_regime.csv` and raw population histories.
- Upload exact data and a generated markdown report as a GitHub artifact.
- Do not alter normal gameplay, Owen's original model or the live
  Kalman Filter pending independent evaluation.

## Next research threshold

1. Repeat a **new**, independently seeded 30+ run validation set,
   with fixed settings and an honest holdout group.
2. Test additional intervention times and mechanisms, not just
   `rush_only`; assess whether an actual population distribution
   change occurred.
3. Examine normalized MAE or skill within each regime so that
   differences in population scale are not mistaken for adaptation.
4. Run the 5,000-agent experiment only when resource and runtime
   budgets are acceptable. The workflow exposes a manual `large`
   choice and has not claimed a completed 5,000-agent benchmark.
5. Preserve current behavior until evidence shows statistically
   and practically meaningful improvement.

The complete result CSV files and trajectory histories are in the
linked artifact rather than being committed into the Git repository.

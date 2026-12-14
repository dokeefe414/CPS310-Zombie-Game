# Held-out forecasting validation — December 14, 2026

## Experiment scope and provenance

- **Workflow:** [held-out validation CI run](https://github.com/dokeefe414/CPS310-Zombie-Game/actions/runs/49315193081).
- **Full raw histories and metrics:** [30-day GitHub Actions artifact](https://github.com/dokeefe414/CPS310-Zombie-Game/actions/runs/49315193081/artifacts/16766521828).
- **Code:** `holdout_validation.py` and `.github/workflows/heldout-validation.yml`.
- **Dataset:** Thirty independently seeded, headless 200-agent Zombie Game
  simulations, up to 160 ticks each.
- **Models actually executed:** persistence, unchanged Sliding-Window Adaptive
  Kalman Filter, and regularized ridge regression.
- **Horizon/window:** five, ten and twenty ticks ahead, with 20-tick
  observation windows.
- **Neural baselines:** optional GRU/LSTM implementations are included in
  `holdout_validation.py`, but **were not trained or validated** in this CI
  experiment. They require PyTorch and explicit manual activation.

## Strict evaluation protocol

The shuffled, fixed seed partitions were:

| Partition | Seed IDs | Number |
| --- | --- | ---: |
| Train | 1, 2, 4, 7, 10, 12, 13, 14, 17, 18, 19, 21, 22, 24, 25, 26, 27, 29 | 18 |
| Validation | 3, 9, 15, 16, 23, 28 | 6 |
| Final held-out test | 5, 6, 8, 11, 20, 30 | 6 |

The ridge model is fit solely on training seed trajectories. The candidate
with the best average **normalized** MAE is selected *per horizon* using
validation seeds. The final test seeds are evaluated after that selection,
without using their outcomes to retrain or choose a model. Forecasts at
origin tick `t` use only measurements available through `t`.

## Observed test results

| Horizon | Selected on validation | Mean MAE on six held-out seeds | Mean normalized MAE |
| --- | --- | ---: | ---: |
| 5 ticks | Naive persistence | 0.2822 | 0.00141 |
| 10 ticks | Naive persistence | 0.4684 | 0.00234 |
| 20 ticks | Naive persistence | 0.6626 | 0.00331 |

**Conclusion:** A trained ridge comparator did not displace naive
persistence in validation for any horizon. The test results therefore
measure the performance of the chosen naive model. The study does not
demonstrate improved generalization by a neural architecture, or show
that Kalman must always lose at other agent sizes/horizons.

## Prespecified measurement-offset stress scenario

The same simulation histories were also evaluated after applying a
**sensor-only step bias** of five percent of initial population capacity
from tick 80 onward. This is a changed measurement process: it does not
change individual zombie decisions, the simulation policy, or the actual
underlying game trajectory. Results:

| Horizon | Selected on validation | Mean held-out MAE | Mean normalized MAE |
| --- | --- | ---: | ---: |
| 5 ticks | Naive persistence | 0.6399 | 0.00320 |
| 10 ticks | Naive persistence | 1.1932 | 0.00597 |
| 20 ticks | Naive persistence | 2.1571 | 0.01079 |

The sensor offset substantially increases error for the naive model
around the discontinuity. These results are **not** evidence that the
zombie generator itself underwent a causal distribution shift.

## What the pipeline adds

- Reproducible, disjoint 18/6/6 simulation seed split.
- Causal inputs at forecasting time (no future trajectory access).
- Ridge baseline, optional standalone PyTorch GRU/LSTM definitions.
- Horizon-specific model selection on validation only.
- Per-seed and normalized test MAE on the untouched test group.
- Separate baseline and prespecified measurement-offset stress reports.
- Committed code/tests, downloadable raw histories, CI execution logs.

## Limits and the next scientific experiment

- A single 200-agent regime is not enough to establish scale-dependent
  generalization. Repeat with independently allocated 1,000-agent seeds.
- The 18 training, 6 validation, and 6 test trajectories are small samples
  for high-capacity neural models. If neural training is enabled, report
  training times, fit stability, and reproducibility, and do not claim
  superiority without fresh holdout evidence.
- This trial is not a formal hypothesis test, and overlapping forecast
  origins are dependent within each simulated trajectory.
- Avoid repeated tuning on the six test seeds; choose new seeds for a
  subsequent confirmatory run.
- The sensor bias uses observations as both forecast inputs and targets;
  it assesses measurement sensitivity, not recovery of an uncorrupted
  latent zombie count.
- For true generator-vs-forecaster research, next distinguish valid
  dynamics changes from observation perturbations, and evaluate which
  shifts remain admissible under the chosen simulation rules.

**Decision:** Preserve the existing game, forecasting engine and
Owen's Game Theory model without unsubstantiated tuning.

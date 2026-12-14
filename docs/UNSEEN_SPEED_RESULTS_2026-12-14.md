# Generalization to unseen zombie-speed strengths — December 14, 2026

## Reproducible trial

- [Successful GitHub Actions run](https://github.com/dokeefe414/CPS310-Zombie-Game/actions/runs/49329276648).
- [Raw histories, seed split, complete error tables](https://github.com/dokeefe414/CPS310-Zombie-Game/actions/runs/49329276648/artifacts/16774913620) (30-day artifact retention).
- **84 actual simulation runs** at 200 agents for 160 requested ticks, with changed physical speed from tick 80.
- Thirty fresh seeds (201–230), split into **18 training, six validation and six held-out test** seeds.
- Physical speed strengths known for training and model selection: **0.5×, 1.0× and 2.0×**.
- Physical strengths kept completely out of training and tuning: **0.75× and 1.5×**. Tested exclusively with held-out seeds.
- Comparison: blind population-history ridge, announced-change timing ridge, numeric-control ridge, unchanged Adaptive Kalman and persistence, all forecasting future counts for 5, 10 or 20 ticks.
- Ridge penalties are tuned on **validation seeds and known speed strengths only**. Test outcomes never select hyperparameters.
- All ordinary regression checks and legacy dynamics experiments passed.

## Unseen-multiplier test results

Values are **MAE advantage for the numeric-control model** (competitor MAE minus numeric MAE). Positive means the numeric model predicted better. A negative number means it predicted worse.

| Unseen speed | Horizon | vs blind ridge | vs announced ridge | vs Adaptive Kalman | vs persistence |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.75× | 5 | +0.312 | +0.400 | -0.054 | -0.067 |
| 0.75× | 10 | +0.861 | +0.860 | -0.087 | -0.101 |
| 0.75× | 20 | +1.797 | +1.661 | -0.144 | -0.143 |
| 1.50× | 5 | -0.203 | -0.204 | +0.008 | +0.565 |
| 1.50× | 10 | -0.476 | -0.379 | +0.433 | +1.623 |
| 1.50× | 20 | +0.550 | +0.263 | +3.916 | +5.887 |

At **0.75×**, numeric control generalizes enough to beat the two other trained ridge information levels, but *not* persistence or Kalman. At **1.5×**, numeric control beats persistence at each tested horizon, but falls behind the blind ridge method at five and ten ticks. The longest 20-tick comparison against blind has an interval that includes zero.

### Selected exploratory paired-seed bootstrap intervals

- 0.75× speed, horizon 10, numeric vs blind: **+0.861 [0.801, 0.915]**.
- 0.75× speed, horizon 10, numeric vs persistence: **-0.101 [-0.127, -0.070]**.
- 1.50× speed, horizon 10, numeric vs blind: **-0.476 [-1.049, -0.040]**.
- 1.50× speed, horizon 10, numeric vs persistence: **+1.623 [0.422, 2.601]**.
- 1.50× speed, horizon 20, numeric vs Kalman: **+3.916 [1.686, 5.818]**.

These comparisons are **exploratory**: six independent test seeds, overlapping within-seed forecast windows, uncorrected multiple comparisons and only one intervention tick and agent count. Bootstrap intervals may appear narrow on a low-noise regime but should not be interpreted as a guarantee of generalization.

## What this does and does not establish

- The forecaster **interpolated**, because both 0.75 and 1.5 are *inside* the training range of 0.5–2.0.
- It learned a measurable association between its numeric intervention input and future aggregate zombie counts. Its benefit was neither universal nor consistent across horizons.
- The numeric forecaster is *privileged*: it knows the true physical multiplier once applied, unlike blind and Kalman baselines. This is an information-budget study, not a same-information architecture competition.
- Even perfect count prediction would not identify the actual agent-level generator `G`; the model lacks positions, health, scent maps, and other latent simulator state.
- Seed matching does not remove random-number consumption differences caused by changes to agent dynamics after the intervention.
- This study does not test **extrapolation** to genuinely out-of-range speed settings, multi-change interventions, or the admissible/inadmissible perturbation concepts in your wider TSF research.

## Next milestone

Test an **out-of-training-range speed strength** with previously unobserved seeds, including a sensitivity sweep over the forecast origin time since the change. Study whether a response model can reconstruct a family of local controls, not merely interpolate between intervention labels. Keep the final test group untouched by tuning and preserve both the live game and Owen's learner.

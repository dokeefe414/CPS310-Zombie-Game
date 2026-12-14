# Known-control type and magnitude study — December 14, 2026

## Reproducibility

- [Successful GitHub Actions experiment](https://github.com/dokeefe414/CPS310-Zombie-Game/actions/runs/49327972397)
- [Download full dataset and evaluations](https://github.com/dokeefe414/CPS310-Zombie-Game/actions/runs/49327972397/artifacts/16775666630) (30-day retention).
- 30 new seeds (101–130), partitioned into 18 train, six validation and six held-out test seeds.
- 200 agents, 160 ticks; genuine simulation rules changed at tick 80.
- Four physical-dynamics arms: control, zombie speed ×2, speed ×0.5, and bite damage ×2.
- Forecast horizon 5, 10, 20 ticks. Five model families: blind history ridge, timing-informed ridge, type/magnitude-informed ridge, original Adaptive Kalman and persistence.
- Ridge penalties 0.01, 0.1, 1 and 10 chosen on validation only, separately per model and horizon. No held-out seed was used to train or select parameters.
- 120 true headless simulations completed, with the repository's regression tests passing.

## Doubled speed: additional control information was useful

Values are paired-seed held-out MAE advantage of the type/magnitude-aware model over the named comparison (positive favors the type-aware model).

| Horizon | Over blind | Over timing-only | Over Adaptive Kalman | Over persistence |
| --- | ---: | ---: | ---: | ---: |
| 5 | +0.482 | +0.360 | +1.282 | +3.919 |
| 10 | +1.558 | +1.125 | +4.603 | +9.548 |
| 20 | +3.506 | +2.642 | +13.065 | +20.536 |

Selected exploratory seed-bootstrap 95% intervals at horizon 10:
- Typed vs blind: **+1.558 [1.195, 1.869]**.
- Typed vs timing-only: **+1.125 [0.758, 1.431]**.
- Typed vs Adaptive Kalman: **+4.603 [4.175, 5.004]**.

## Limitations and counterexamples

The informed forecaster **did not outperform Kalman or persistence** reliably in the other arms:

| Arm | Horizon | Advantage vs Kalman | Advantage vs persistence |
| --- | ---: | ---: | ---: |
| Halved speed | 5 | -0.071 | -0.080 |
| Halved speed | 10 | -0.085 | -0.098 |
| Halved speed | 20 | -0.053 | -0.058 |
| Doubled bite damage | 5 | -0.071 | -0.083 |
| Doubled bite damage | 10 | -0.133 | -0.149 |
| Doubled bite damage | 20 | -0.199 | -0.226 |

In unchanged controls, it also lost slightly to Kalman and persistence. Giving a more flexible model more input information can make it less accurate when the population is nearly stationary.

**This does not establish identification of the underlying generator G.**
The predictor observes only aggregate counts, not individual positions, health, scent, learning state or the complete transition rules. Known controls are discrete and not yet evaluated at intermediate or new magnitudes. The blind and informed models have different feature dimensions, and independently selected regularization penalties. Seed matching does not remove post-intervention random-stream divergence. Six held-out seeds give exploratory rather than confirmatory uncertainty intervals.

This study supports the claim that knowing physical control type can improve prediction in the large observed speed-doubling regime, but not that it universally helps or enables reconstruction of the true dynamics.

## Next experiment

Train on a wider range of speed multipliers and **evaluate at unseen physical magnitudes**, on fresh seed groups and different intervention times. This interpolation/extrapolation experiment would more directly test whether the learned control response generalizes beyond the training labels.

Preserve the existing live GUI, original Kalman Filter, and Owen's Thompson Sampling learner until broader evidence justifies changing them.

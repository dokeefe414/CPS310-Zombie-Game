# Extrapolation and empirical sensitivity results — December 18, 2026

## Provenance and experiment

- [Successful GitHub Actions run](https://github.com/dokeefe414/CPS310-Zombie-Game/actions/runs/50224812178).
- [Download 108 simulation histories, fitted evaluation tables and empirical sensitivities](https://github.com/dokeefe414/CPS310-Zombie-Game/actions/runs/50224812178/artifacts/17194414130) (GitHub Actions artifact, subject to 30-day retention).
- 200 agents, 160 requested ticks, genuine zombie-speed intervention at tick 80.
- **Training and validation controls:** 0.5×, 1× and 2× physical zombie speed.
- **Strictly out-of-training-range test controls:** 0.35× and 2.5×.
- **Finite-difference neighbors on held-out seeds:** (0.30×, 0.40×) around 0.35× and (2.40×, 2.60×) around 2.5×.
- New seeds 301–330, split into 18 training, six validation and six held-out test seeds. Tests never choose ridge penalties.
- Compare population-history blind ridge, announced-change ridge, numeric-control ridge, original Adaptive Kalman and naive persistence over 5/10/20-tick horizons.
- **108 simulation runs** executed; all regression and research CI steps passed. The playable game, original Kalman and Owen's original strategy learner were not modified.

## Extrapolation failed to provide universal forecasting benefits

Values are MAE advantage of the numeric-control forecaster over each baseline (positive means numeric forecaster is more accurate).

| Unseen speed | Horizon | vs blind ridge | vs announced ridge | vs Adaptive Kalman | vs persistence |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.35× | 5 | -0.308 | -0.166 | -0.731 | -0.744 |
| 0.35× | 10 | -0.293 | -0.212 | -1.325 | -1.346 |
| 0.35× | 20 | -0.303 | -0.240 | -2.406 | -2.426 |
| 2.50× | 5 | -1.779 | -1.927 | -1.338 | +0.472 |
| 2.50× | 10 | -3.415 | -3.995 | -1.801 | +1.598 |
| 2.50× | 20 | -5.260 | -6.425 | +0.253 | +5.343 |

At 0.35×, the numeric model performed worse than Kalman and persistence on every horizon, and sometimes worse than the other trained models. At 2.5×, the numeric model outperformed persistence in *average* MAE but its bootstrap intervals crossed zero for these comparisons; it was worse than the two other ridge methods at all three horizons.

Selected exploratory paired-seed 95% intervals:
- 0.35×, 10-tick numeric vs Kalman: **-1.325 [-1.693, -0.900]**.
- 0.35×, 10-tick numeric vs persistence: **-1.346 [-1.701, -0.945]**.
- 2.5×, 10-tick numeric vs blind: **-3.415 [-4.923, -2.000]**.
- 2.5×, 10-tick numeric vs Kalman: **-1.801 [-5.036, +1.185]**.
- 2.5×, 20-tick numeric vs Kalman: **+0.253 [-8.616, +8.621]**.

These are descriptive results based on six held-out seeds, not multiplicity-corrected hypothesis tests.

## Response sensitivity: predictions need to capture the effect of u, not only counts

The study compares empirical matched-seed finite differences across genuine simulator trajectories:

```text
  observed response = (zombies_future(m_high) - zombies_future(m_low)) / (m_high - m_low)
  predicted response = (model_forecast(m_high path) - model_forecast(m_low path)) / (m_high - m_low)
```

Both forecasts are generated from their own past observations, so this measures a **total post-intervention path response**, not the fixed-state partial derivative of the generator.

Notable results:
- Around **0.35×**, at intervention age 0 and horizon 10, Kalman and blind forecasts had **0** mean absolute finite-difference error, while the numeric model had **12.986**; its response-direction agreement was **0%** on these six seeds. This reflects a particularly weak case for extrapolating a learned numerical response where realized population counts may not change measurably.
- Around **2.5×**, at age 10 and horizon 10, mean absolute sensitivity error was **21.127** for Kalman, **24.648** for blind ridge and **28.077** for numeric ridge. The numeric model did not consistently reproduce the empirical change.
- At age 20 and horizon 20 around 2.5×, mean absolute sensitivity error remained large: **58.363** for Kalman, **58.403** for blind ridge and **69.252** for numeric ridge.

These response magnitudes are differences per unit speed multiplier, not MAE of the original population forecasts.

## Scientific interpretation and next steps

The experiment distinguishes **prediction under unfamiliar generator controls** from **identification of generator response**. The numeric-control model used the actual exogenous speed multiplier and was tuned only on the known controls, yet it did not extrapolate reliably to out-of-range strengths. A count-only learner can be sensitive to input controls without matching the simulator's true response.

Limitations: changes in agent mechanics can alter subsequent random-number draws; seed matching is not a guarantee of common-noise coupling or a causal, fixed-state sensitivity. Only aggregate zombie counts are observed, while the game generator also evolves individual positions, health and other latent state. Six independent held-out seeds are a small exploratory sample. Bootstrap intervals are not adjusted for multiple comparisons. These results do not establish inadmissibility, analytically continued dynamics, or a Jacobian of G.

**Next research milestone:** implement state-matched counterfactual interventions that begin from identical stored agent states and as much shared randomness as practical. Compare intervention-response sensitivity at fixed initial states, assess different shift times and agent scales, and then study admissible versus inadmissible forecast response.

Do not replace the current live Kalman Filter, normal GUI controls, or Owen's strategy learner based on this pilot.

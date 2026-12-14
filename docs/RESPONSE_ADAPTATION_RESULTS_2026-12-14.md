# Forecast response and change-point detection — December 14, 2026

## Reproducible experiment

- **Successful full CI run:** https://github.com/dokeefe414/CPS310-Zombie-Game/actions/runs/49322582531
- **Full raw histories and evaluated forecasts:** https://github.com/dokeefe414/CPS310-Zombie-Game/actions/runs/49322582531/artifacts/16773167079 (30-day Actions artifact)
- **Code:** `response_lab.py`; `.github/workflows/response-research.yml`.
- **Fresh seed IDs:** 31–42 (12 independently seeded runs in each arm).
- **Agent count:** 200; **ticks:** 160; real zombie-dynamics change at tick 80.
- **Arms:** unchanged control, zombie speed ×2, speed ×0.5, bite damage ×2.
- **Forecasts:** naive persistence, unchanged Adaptive Kalman, blind rolling trend, and a trend informed of the intervention tick.
- **Detector:** two-sided CUSUM of observed single-tick zombie-count differences, fixed 25-difference calibration and threshold 5.0; no knowledge of intervention time.
- **Horizons:** 5, 10 and 20 ticks. Predictions that cross the real intervention boundary are *excluded*, and evaluation groups forecasts by origin-age after the intervention.
- **CI:** Full regression suite and 48 simulation runs passed.

## What the detector could see

| Actual game regime | Post-tick-80 detector alarms | Average first alarm delay |
|---|---:|---:|
| Control (no rule change) | 0/12 | Not applicable |
| Zombie speed ×2 | **12/12** | **14.25 ticks** |
| Zombie speed ×0.5 | 0/12 | No alarm |
| Zombie bite damage ×2 | 0/12 | No alarm |

Across all arms, the detector recorded **no pre-tick-80 alarms**.
For the unchanged control, all alarms would be false positives, so
reporting zero alarms is different from reporting zero "missed detections".

A missed alarm is not proof the physical rule failed to change: halving
speed or increasing bite damage may simply not produce sufficiently
large changes in the *observed population count* under these conditions.
The detector threshold was prespecified, not optimized using these outcomes.

## Does supplying the control input u help?

The informed trend is told that a genuine speed/bite intervention
occurred **at tick 80**, and resets its trend-estimation window at that
moment. It is *not* given the future zombie count, future outcomes,
or the physical parameter-to-population relationship. The blind
trend uses the same fixed 8-tick-damped extrapolation rule, but without
a window reset. The adaptive Kalman and persistence models also
receive only observed population counts.

The table below reports **competitor MAE minus informed-trend MAE**,
in zombie-count units, averaged across 12 seeds; positive indicates
lower error for the informed trend.

| Post-shift origin age | Horizon | Informed vs Adaptive Kalman | Informed vs Blind trend |
|---|---:|---:|---:|
| 0–9 ticks | 5 | +1.214 | +0.818 |
| 0–9 ticks | 10 | +2.395 | +1.687 |
| 0–9 ticks | 20 | +2.421 | +1.909 |
| 10–24 ticks | 5 | +0.085 | **-0.621** |
| 10–24 ticks | 10 | +3.300 | **-0.423** |
| 10–24 ticks | 20 | +4.165 | +1.524 |

Results are specifically for **doubling zombie speed**. Early
post-shift advantage over the blind trend falls away or reverses in
some later horizon/bucket combinations, so the correct finding is
**timing-dependent advantage**, not universal superiority.

### Selected 95% seed-bootstrap exploratory intervals

- First ten ticks, 10-tick horizon, informed vs Kalman:
  **+2.395 [1.498, 3.275]**.
- First ten ticks, 10-tick horizon, informed vs blind trend:
  **+1.687 [0.904, 2.437]**.
- Age 10–24 ticks, 10-tick horizon, informed vs blind trend:
  **-0.423 [-0.832, -0.013]**.
- Results are uncorrected for multiple comparisons and cannot be
  interpreted as confirmatory statistical significance.

## Scientific interpretation

This experiment distinguishes three different ideas:

1. **An actual generator-side perturbation:** the zombie speed or bite
   mechanics used by the real simulation have changed.
2. **Detectability:** a forecaster monitoring *only counts* may or may
   not infer that the dynamics have changed. The doubled-speed
   change triggered the CUSUM reliably, after a delay.
3. **Information and adaptation:** providing a binary control-change
   signal enables a trend-reset heuristic to react before enough
   post-change observations have accumulated. The informed model
   still does **not learn the physical state transition function**.

Critically, the known-control baseline receives the shift *timing*
without knowing the shift *magnitude or type*. For this study its
signal is not a fitted intervention-response model. The study is
not a proof of admissibility, inverse dynamics identification,
or learning the true generator G.

The CI workflow records detector false alarms and missed detections.
No attempt is made to cherry-pick a detector threshold to these same
held-out simulations.

## Limitations and next milestone

- Only 12 fresh seeds at 200 agents and one change time; extend to
  different agent populations, larger independent seed batches, and
  multiple randomly assigned intervention times.
- Pairing seeds does not eliminate confounding from altered random
  number consumption once the dynamics diverge.
- Differences between known-u and blind forecasts reflect an unequal
  information budget. Do **not** claim an equal-information model
  comparison.
- Error of a model on the changed path may decrease because it receives
  more recent observations; this does not establish it has recovered G.
- Estimate reaction delay and false alarm tradeoffs using a *new*
  detector-tuning set; preserve a final untouched holdout.
- Compare models provided the actual control **type/magnitude u_t**
  against those only given change timing and those given nothing.
- Keep the existing playable GUI, Owen's game-theoretic learner and
  Adaptive Kalman default unchanged.

The linked GitHub artifact contains exact origin-level prediction errors,
per-seed adaptation curves, detector outcomes, and provenance metadata.

# Executed GRU and LSTM comparison — December 14, 2026

## Verified run

- [Full GitHub Actions run](https://github.com/dokeefe414/CPS310-Zombie-Game/actions/runs/49320352210) — all stages passed.
- [Download histories, summaries and forecasts](https://github.com/dokeefe414/CPS310-Zombie-Game/actions/runs/49320352210/artifacts/16772455163) (30-day artifact retention).
- 30 independent seeds and 200 agents, 160 requested ticks; 18 train, 6 validation, 6 test seeds.
- Models evaluated: persistence, unchanged Adaptive Kalman, ridge regression, GRU, LSTM.
- Observation window 20; horizons 5, 10, 20; 8 epochs for each neural model.
- PyTorch was installed in CPU-only mode. No GPU or production deployment claim.
- Per-horizon selection is frozen on validation seeds before the final test.

## Held-out test MAE (lower is better)

| Model | 5 ticks | 10 ticks | 20 ticks |
| --- | ---: | ---: | ---: |
| Naive persistence | **0.2822** | **0.4684** | **0.6626** |
| Adaptive Kalman | 0.2958 | 0.4878 | 0.6831 |
| GRU | 0.3416 | 0.5645 | 0.7049 |
| LSTM | 0.3679 | 0.5672 | 0.7100 |
| Ridge | 0.3638 | 0.5583 | 0.7077 |

Validation selected **naive persistence at all three horizons**; the
diagnostic test table also favored persistence at all three horizons.
These test results were **not used to change model selection**.

## Interpretation and limitations

The 200-agent simulation has many periods of slowly changing counts,
which can favor persistence. This result does not establish that recurrent
models are intrinsically worse or that Adaptive Kalman loses at 1,000 agents.
This is a single architecture/hyperparameter/seed split with short training
and a limited number of independent holdout trajectories, and it does not
establish statistical significance. GRU/LSTM fit quality could vary with
window, capacity normalization, and model hyperparameters, but those must
be tuned on a *new training/validation set*, not on this test data.

A sensor-only offset test also ran separately, but the neural models were
not part of that shifted-sensor evaluation. Do not claim that GRU/LSTM
were tested under sensor shift or actual generator shifts.

## Decision

Do **not** replace the original live game forecaster or Owen's learning
policy. Next, evaluate a more dynamic 1,000-agent simulation using
fresh disjoint seeds and precommitted models. To measure genuinely changed
underlying dynamics, vary the game rules or generator inputs under
controlled conditions, rather than merely adding measurement offsets.

All exact evaluation data, reports and the original population histories
are downloadable from the Actions artifact linked above.

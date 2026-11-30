# Same-season chronological comparison

Validation and test use the earlier and later halves of the 2025–26 regular season, split at a full date. Training uses the longest preceding stretch of whole dates that leaves at least 10% of all selected games in each holdout. Player profiles use the previous regular season and the established earlier-game fallback. Minutes and shared court time come from the completed games.

| Set | Dates | Games | Share |
| --- | --- | ---: | ---: |
| Train | 2021-12-09 to 2025-06-22 | 4,858 | 79.91% |
| Validation | 2025-10-21 to 2026-01-16 | 612 | 10.07% |
| Test | 2026-01-17 to 2026-04-12 | 609 | 10.02% |

Ridge used all 4,858 training games. The first 935 games, from 2021-22, warmed up ridge. Each co-play fit used the remaining 3,923 games with ridge offsets generated from earlier dates. Each fit restored its minimum-validation-loss checkpoint. The five-fit model averages the home-win probabilities equally. The single fit is seed 42, chosen in advance.

| Model | Dev accuracy | Dev log loss | Test accuracy | Test near accuracy | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ridge | 64.87% | 0.6325 | 71.76% (437/609) | 73.89% | 0.5763 |
| Ridge + co-play, one fit (seed 42) | 64.54% | 0.6264 | 71.10% (433/609) | 74.06% | 0.5511 |
| Ridge + co-play, five fits | 66.67% | 0.5991 | 74.38% (453/609) | 76.35% | 0.5354 |

Near accuracy credits every correct pick and any wrong pick whose signed margin is within five points. The conversion to points uses only validation games. The paired 95% intervals resample the same test games for each model and hold the fitted weights fixed. Games in the evaluation season appeared in earlier project experiments.

| Test comparison | Accuracy change (pp) | Near change (pp) | Log-loss change |
| --- | ---: | ---: | ---: |
| One fit vs. ridge | -0.66 [-4.11, +2.96] | +0.16 [-3.28, +3.61] | -0.0252 [-0.0548, +0.0060] |
| Five fits vs. ridge | +2.63 [+0.00, +5.25] | +2.46 [-0.16, +5.09] | -0.0408 [-0.0562, -0.0245] |
| Five fits vs. one fit | +3.28 [+0.66, +5.91] | +2.30 [-0.49, +5.09] | -0.0156 [-0.0358, +0.0042] |

| Co-play seed | Selected epoch | Dev log loss | Test accuracy | Test log loss |
| --- | ---: | ---: | ---: | ---: |
| 42 | 12 | 0.6264 | 71.10% | 0.5511 |
| 142 | 0 | 0.6325 | 71.76% | 0.5763 |
| 242 | 13 | 0.6074 | 71.59% | 0.5573 |
| 342 | 3 | 0.6205 | 74.38% | 0.5465 |
| 442 | 20 | 0.6016 | 74.06% | 0.5598 |

Epoch 0 is the initial checkpoint, where the attention correction is zero and the model returns the ridge probability.

## Reproduction

```sh
export PYTHONPATH=project_demo:.
export TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m experiments.whole_game_capacity.same_season prepare
for seed in 42 142 242 342 442; do
  .venv/bin/python -m experiments.whole_game_capacity.same_season fit --seed "$seed"
done
.venv/bin/python -m experiments.whole_game_capacity.same_season report
```

Checkpoints, learning curves and per-game test predictions are in `artifacts/same_season/`.

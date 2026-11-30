# Same-season chronological comparison

Training includes the first third of the 2025–26 regular season. Validation uses the middle third and test uses the final third. All games on a date stay together. Training includes the most recent earlier dates that leave at least 10% of all selected games in each holdout. Player profiles use the previous regular season and the established earlier-game fallback. Minutes and shared court time come from the completed games.

| Set | Dates | All games (share of split) | 2025–26 games (share of season) |
| --- | --- | ---: | ---: |
| Train | 2023-03-23 to 2025-12-19 | 3,239 (79.88%) | 405 (33.17%) |
| Validation | 2025-12-20 to 2026-02-12 | 406 (10.01%) | 406 (33.25%) |
| Test | 2026-02-19 to 2026-04-12 | 410 (10.11%) | 410 (33.58%) |

Ridge used all 3,239 training games. The first 222 games, from 2022-23, warmed up ridge. Each co-play fit used the remaining 3,017 games with ridge offsets generated from earlier dates. Each fit restored its minimum-validation-loss checkpoint. The five-fit model averages the home-win probabilities equally. The single fit is seed 42, chosen in advance.

| Model | Dev accuracy | Dev log loss | Test accuracy | Test near accuracy | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ridge | 65.52% | 0.6428 | 77.32% (317/410) | 79.27% | 0.5513 |
| Ridge + co-play, one fit (seed 42) | 68.47% | 0.6249 | 77.56% (318/410) | 80.24% | 0.4830 |
| Ridge + co-play, five fits | 69.95% | 0.5855 | 80.98% (332/410) | 82.93% | 0.4470 |

Near accuracy credits every correct pick and any wrong pick whose signed margin is within five points. The conversion to points uses only validation games. The paired 95% intervals resample the same test games for each model and hold the fitted weights fixed. Games in the evaluation season appeared in earlier project experiments.

| Test comparison | Accuracy change (pp) | Near change (pp) | Log-loss change |
| --- | ---: | ---: | ---: |
| One fit vs. ridge | +0.24 [-3.41, +3.90] | +0.98 [-2.68, +4.88] | -0.0683 [-0.1021, -0.0344] |
| Five fits vs. ridge | +3.66 [+0.73, +6.83] | +3.66 [+0.49, +6.83] | -0.1043 [-0.1306, -0.0774] |
| Five fits vs. one fit | +3.41 [+0.49, +6.59] | +2.68 [-0.24, +5.61] | -0.0360 [-0.0581, -0.0147] |

| Co-play seed | Selected epoch | Dev log loss | Test accuracy | Test log loss |
| --- | ---: | ---: | ---: | ---: |
| 42 | 14 | 0.6249 | 77.56% | 0.4830 |
| 142 | 12 | 0.6125 | 77.80% | 0.4754 |
| 242 | 17 | 0.6061 | 80.98% | 0.4450 |
| 342 | 9 | 0.6191 | 77.32% | 0.4684 |
| 442 | 19 | 0.6064 | 77.07% | 0.4874 |

Epoch 0 is the initial checkpoint, where the attention correction is zero and the model returns the ridge probability.

## Reproduction

```sh
export PYTHONPATH=project_demo:.
export TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m experiments.whole_game_capacity.same_season --thirds prepare
for seed in 42 142 242 342 442; do
  .venv/bin/python -m experiments.whole_game_capacity.same_season --thirds fit --seed "$seed"
done
.venv/bin/python -m experiments.whole_game_capacity.same_season --thirds report
```

Checkpoints, learning curves and per-game test predictions are in `artifacts/same_season_thirds/`.

# 2026–27 winner accuracy through November 28

The 286 completed regular-season games run from 2026-10-20 to 2026-11-28. Both hybrids use the same underlying ridge predictions. The query model adds a dense layer with ReLU to the teammate query projection and applies tanh to the final teammate queries and keys.

Training included 10,790 games through 2026-01-22. The 325 validation games through 2026-03-12 selected epoch 49 for the original and epoch 12 for the query model, both at seed 42. Training, validation and evaluation use strictly previous-season player profiles. Players without one keep their minutes and receive the missing-profile vector. The hybrids also use observed court overlap. [Same split with the demo's season-end fallback](MIDSEASON_FALLBACK.md). This opening panel appeared in earlier project evaluations. The prospective confirmation window starts November 29. [Training protocol](MIDSEASON.md)

## Winner prediction

Each cell gives correct picks, accuracy and win log loss. Games are ordered by date and game ID. A date may appear in two consecutive 90-game blocks.

| Period | Dates | Games | Ridge alone | Original ridge + co-play | Ridge + co-play with tanh and two-layer queries |
| --- | --- | ---: | ---: | ---: | ---: |
| Full panel | 2026-10-20 to 2026-11-28 | 286 | 180 (62.94%) / 0.6185 | 184 (64.34%) / 0.5819 | 183 (63.99%) / 0.6106 |
| Games 1–90 | 2026-10-20 to 2026-11-01 | 90 | 62 (68.89%) / 0.5881 | 66 (73.33%) / 0.4936 | 62 (68.89%) / 0.5437 |
| Games 91–180 | 2026-11-01 to 2026-11-13 | 90 | 63 (70.00%) / 0.5461 | 62 (68.89%) / 0.5388 | 63 (70.00%) / 0.5777 |
| Games 181–270 | 2026-11-13 to 2026-11-25 | 90 | 46 (51.11%) / 0.7001 | 46 (51.11%) / 0.7027 | 49 (54.44%) / 0.6991 |
| Games 271–286 | 2026-11-27 to 2026-11-28 | 16 | 9 (56.25%) / 0.7372 | 10 (62.50%) / 0.6417 | 9 (56.25%) / 0.6749 |

## Differences on paired games

Intervals resample whole games 4,000 times with all three checkpoints fixed. Positive accuracy and negative log-loss changes favor the first model.

| First model minus comparison | Accuracy change, pp (95% interval) | Log-loss change (95% interval) |
| --- | ---: | ---: |
| Ridge + co-play with tanh and two-layer queries minus Original ridge + co-play | -0.35 (-4.55, +3.85) | +0.0287 (-0.0224, +0.0831) |
| Ridge + co-play with tanh and two-layer queries minus Ridge alone | +1.05 (-3.16, +5.24) | -0.0078 (-0.0617, +0.0460) |
| Original ridge + co-play minus Ridge alone | +1.40 (-3.50, +6.29) | -0.0365 (-0.0776, +0.0073) |

## Teammate attention

Each row represents one active player in one head with at least two eligible players. Both teams count.

| Model | Player–head rows | Mean largest weight | Rows assigning over 99% to one player |
| --- | ---: | ---: | ---: |
| Original ridge + co-play | 25,492 | 98.66% | 94.78% |
| Ridge + co-play with tanh and two-layer queries | 25,492 | 32.25% | 0.00% |

## Reproduction

From the repository root, use the environment and prepared data in [the training protocol](MIDSEASON.md#reproduce).

```sh
.venv/bin/python -m experiments.whole_game_capacity.midseason_fit --model hybrid_42
.venv/bin/python -m experiments.whole_game_capacity.teammate_projection_fit --split chronological_42 --variant tanh_q
.venv/bin/python -m experiments.whole_game_capacity.tanh_query_season_report
```

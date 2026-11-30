# Two-layer ReLU teammate keys and mild L2

The ReLU model computes the teammate key with a 32-unit dense layer, ReLU and a second 32-unit dense layer with a linear output. The teammate queries and values each retain one linear projection. The L2 variants add 0.0001 times the sum of squared teammate query and key kernel entries to the training objective. This covers both key kernels in the ReLU model. Each architecture uses four heads.

All runs use seed 42, matching chronological splits, the same frozen ridge and forward-only training offsets. Adam uses a learning rate of 0.001 and a batch size of 64. Dropout is 10% in attention and 25% in the scorer. Each run retains the checkpoint with the lowest predictive validation log loss. The models use actual player minutes and court overlap from completed games. All four season openings have appeared in earlier comparisons.

## Season-opening games

Each season cell gives correct picks, accuracy and win log loss. Earlier means weight the three earlier seasons equally.

| Model | Earlier mean accuracy / loss | 2023-24 | 2024-25 | 2025-26 | 2026-27 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ridge | 68.38% / 0.6081 | 200/287 (69.69%) / 0.6123 | 191/287 (66.55%) / 0.6113 | 195/283 (68.90%) / 0.6006 | 179/286 (62.59%) / 0.6114 |
| Original | 71.19% / 0.5418 | 198/287 (68.99%) / 0.5563 | 206/287 (71.78%) / 0.5391 | 206/283 (72.79%) / 0.5300 | 185/286 (64.69%) / 0.5830 |
| Original + L2 | 69.79% / 0.5396 | 199/287 (69.34%) / 0.5481 | 196/287 (68.29%) / 0.5572 | 203/283 (71.73%) / 0.5133 | 189/286 (66.08%) / 0.5975 |
| ReLU key | 68.74% / 0.5471 | 195/287 (67.94%) / 0.5757 | 195/287 (67.94%) / 0.5548 | 199/283 (70.32%) / 0.5108 | 184/286 (64.34%) / 0.5889 |
| ReLU key + L2 | 70.71% / 0.5486 | 199/287 (69.34%) / 0.5725 | 206/287 (71.78%) / 0.5241 | 201/283 (71.02%) / 0.5492 | 179/286 (62.59%) / 0.6720 |

On the 2026-27 opening, the number of incorrect picks assigned more than 90% probability was 3 for the original, 3 for the original with L2, 2 for the ReLU key, and 7 for the ReLU key with L2.

## Concentration of teammate attention

Each cell gives the mean largest weight in an attention row and the percentage of rows with a weight above 99%. Each row is one active player in one head with at least two eligible choices. Both teams contribute, and the player's own slot is eligible.

| Model | Earlier mean | 2023-24 | 2024-25 | 2025-26 | 2026-27 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 94.65% / 81.54% | 91.40% / 74.86% | 96.17% / 84.27% | 96.38% / 85.48% | 98.75% / 93.71% |
| Original + L2 | 92.89% / 80.11% | 92.08% / 79.94% | 89.83% / 74.76% | 96.76% / 85.63% | 96.95% / 87.52% |
| ReLU key | 90.47% / 71.42% | 87.89% / 62.82% | 90.04% / 72.15% | 93.47% / 79.29% | 96.36% / 85.76% |
| ReLU key + L2 | 79.47% / 44.30% | 66.07% / 13.35% | 85.25% / 56.64% | 87.09% / 62.91% | 88.55% / 60.94% |

During the 2026-27 opening, the following metrics describe trained teammate query/key kernels and the resulting scores. The median score gap measures the difference between the two largest scores before softmax, including the shared-time prior.

| Model | Combined kernel norm | Median score gap |
| --- | ---: | ---: |
| Original | 8.67 | 139.55 |
| Original + L2 | 6.60 | 69.26 |
| ReLU key | 10.36 | 60.47 |
| ReLU key + L2 | 7.66 | 7.64 |

## Validation checkpoints

Each cell gives the saved epoch and its validation log loss, excluding the L2 penalty.

| Model | 2023-24 | 2024-25 | 2025-26 | 2026-27 |
| --- | ---: | ---: | ---: | ---: |
| Original | 15 / 0.5991 | 19 / 0.5366 | 17 / 0.5464 | 27 / 0.5024 |
| Original + L2 | 38 / 0.5896 | 13 / 0.5290 | 35 / 0.5377 | 28 / 0.5117 |
| ReLU key | 21 / 0.6078 | 15 / 0.5316 | 23 / 0.5216 | 26 / 0.4990 |
| ReLU key + L2 | 9 / 0.5980 | 16 / 0.5242 | 10 / 0.5480 | 10 / 0.4988 |

On the 2026-27 fold, continued training after checkpoint selection gave the following predictive losses. Training loss is recorded with dropout active.

| Model | Saved / final epoch | Training loss at saved / final epoch | Validation loss at saved / final epoch |
| --- | ---: | ---: | ---: |
| Original | 27 / 47 | 0.5552 / 0.5278 | 0.5024 / 0.5437 |
| Original + L2 | 28 / 48 | 0.5511 / 0.5197 | 0.5117 / 0.5442 |
| ReLU key | 26 / 46 | 0.5596 / 0.5372 | 0.4990 / 0.5332 |
| ReLU key + L2 | 10 / 30 | 0.5602 / 0.5277 | 0.4988 / 0.5189 |

## Paired differences for the regularized ReLU key

Differences subtract the named comparison model. The 95% intervals resample games within each opening with the fitted checkpoints held fixed.

| Compared with | Openings | Accuracy change, percentage points (95% interval) | Log-loss change (95% interval) |
| --- | --- | ---: | ---: |
| Ridge | Earlier three | +2.33 (-0.12, +4.90) | -0.0595 (-0.0812, -0.0375) |
| Ridge | 2026-27 | +0.00 (-5.94, +5.60) | +0.0606 (-0.0091, +0.1369) |
| Original | Earlier three | -0.47 (-2.69, +1.86) | +0.0068 (-0.0116, +0.0251) |
| Original | 2026-27 | -2.10 (-6.99, +2.45) | +0.0891 (+0.0408, +0.1449) |
| Original + L2 | Earlier three | +0.93 (-1.41, +3.26) | +0.0090 (-0.0106, +0.0282) |
| Original + L2 | 2026-27 | -3.50 (-8.04, +1.05) | +0.0746 (+0.0219, +0.1351) |
| ReLU key | Earlier three | +1.98 (-0.24, +4.20) | +0.0015 (-0.0193, +0.0225) |
| ReLU key | 2026-27 | -1.75 (-6.64, +3.15) | +0.0831 (+0.0282, +0.1471) |

## Reproduction

Use the prepared data and ridge fits from the [chronological evaluation](OPENING_FORWARD_RIDGE.md#reproduction).

```sh
export PYTHONPATH=project_demo:.
export TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for season in 2023-24 2024-25 2025-26 2026-27; do
  for model in original key_mlp; do
    for penalty in 0 0.0001; do
      .venv/bin/python -m experiments.whole_game_capacity.opening_forward_fit --season "$season" --policy forward --model "$model" --teammate-qk-l2 "$penalty"
    done
  done
done
.venv/bin/python -m experiments.whole_game_capacity.opening_relu_key_l2_report
```

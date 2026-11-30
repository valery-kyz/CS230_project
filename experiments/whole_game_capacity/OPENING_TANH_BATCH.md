# Batch size for the two-layer query + tanh model

Batch size **32** had the lowest average best validation loss on the three earlier splits (0.5653). The comparison uses a single training seed (42).

All runs use Adam at 0.001, the same four chronological splits, frozen ridge, architecture, dropout and checkpoint selection. Batch 64 is the previous run. Changing batch size also changes the number of Adam updates per pass over the data. Early stopping uses 20 epochs of patience. The opening games have appeared in prior experiments.

Each training process sets four TensorFlow intra-op threads and one inter-op thread. The attention blocks use 10% dropout on attention weights, attention updates and feed-forward activations. The scorer uses 25% dropout after each hidden layer. The neural optimizer is Adam with weight decay disabled and no L2 kernel penalty. The frozen ridge fit uses an L2 coefficient penalty of 0.1 and a freely fitted intercept.

## Validation and opening performance

Each of the three earlier seasons has equal weight. Model selection uses their validation scores. Each opening cell gives the number of correct winners, accuracy and log loss.

| Batch | Earlier mean best validation loss | Earlier opening accuracy / loss | 2023-24 | 2024-25 | 2025-26 | 2026-27 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0.5653 | 71.29% / 0.5641 | 204/287 (71.08%) / 0.5561 | 208/287 (72.47%) / 0.5465 | 199/283 (70.32%) / 0.5898 | 191/286 (66.78%) / 0.5962 |
| 64 | 0.5780 | 70.81% / 0.5584 | 207/287 (72.13%) / 0.5577 | 210/287 (73.17%) / 0.5359 | 190/283 (67.14%) / 0.5814 | 197/286 (68.88%) / 0.5925 |
| 128 | 0.5795 | 68.85% / 0.5778 | 187/287 (65.16%) / 0.6237 | 208/287 (72.47%) / 0.5411 | 195/283 (68.90%) / 0.5686 | 188/286 (65.73%) / 0.6363 |

## Checkpoint and subsequent training

The selected epoch minimizes validation loss. The ten-epoch change measures validation loss ten epochs later minus its value at selection. A positive change means validation performance worsened. The update count includes the last, possibly partial, batch in each epoch.

| Opening | Batch | Saved / last epoch | Adam updates at saved epoch | Best validation loss | Change after 10 epochs | Last validation loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2023-24 | 32 | 5 / 25 | 870 | 0.6086 | +0.0336 | 0.6690 |
| 2023-24 | 64 | 3 / 23 | 261 | 0.6130 | +0.0403 | 0.6674 |
| 2023-24 | 128 | 2 / 22 | 88 | 0.6200 | +0.0758 | 0.8359 |
| 2024-25 | 32 | 4 / 24 | 860 | 0.5565 | +0.0299 | 0.6032 |
| 2024-25 | 64 | 6 / 26 | 648 | 0.5512 | +0.0419 | 0.5894 |
| 2024-25 | 128 | 5 / 25 | 270 | 0.5626 | +0.0768 | 0.7162 |
| 2025-26 | 32 | 20 / 40 | 5,120 | 0.5309 | +0.0160 | 0.6244 |
| 2025-26 | 64 | 5 / 25 | 640 | 0.5697 | +0.0959 | 0.7036 |
| 2025-26 | 128 | 6 / 26 | 384 | 0.5558 | +0.0247 | 0.6238 |
| 2026-27 | 32 | 11 / 31 | 3,267 | 0.4785 | +0.0665 | 0.5696 |
| 2026-27 | 64 | 4 / 24 | 596 | 0.5079 | +0.0302 | 0.5669 |
| 2026-27 | 128 | 8 / 28 | 600 | 0.4835 | +0.0285 | 0.5621 |

![Training and validation by batch size on the latest split](artifacts/opening_forward_ridge/2026-27/tanh-batch-sizes.png)

On the latest split, each epoch covers 9,484 attention-training games and takes 297 updates at batch 32, 149 updates at batch 64, 75 updates at batch 128.

The following diagnostic compares validation loss after approximately the same number of additional Adam updates beyond each saved checkpoint. Each run is measured at the epoch boundary nearest to four extra epochs at batch 64 for its split.

| Batch | Earlier mean change after comparable updates | Additional updates on latest split | Latest validation loss change |
| ---: | ---: | ---: | ---: |
| 32 | +0.0119 | 594 | +0.0484 |
| 64 | +0.0155 | 596 | +0.0027 |
| 128 | +0.0420 | 600 | +0.0149 |

## Paired comparisons

Differences subtract batch 64 from each alternative. The intervals use paired game resampling within each opening with the checkpoints held fixed.

| Batch | Openings | Accuracy change, percentage points (95% interval) | Log loss change (95% interval) |
| ---: | --- | ---: | ---: |
| 32 | Earlier three | +0.48 (-1.85, +2.92) | +0.0058 (-0.0180, +0.0300) |
| 32 | 2026-27 | -2.10 (-5.24, +1.40) | +0.0037 (-0.0340, +0.0426) |
| 128 | Earlier three | -1.97 (-4.19, +0.27) | +0.0194 (+0.0048, +0.0336) |
| 128 | 2026-27 | -3.15 (-6.64, +0.35) | +0.0437 (+0.0100, +0.0799) |

## Reproduction

Use the prepared data, environment and batch-64 fits from the [chronological ridge comparison](OPENING_FORWARD_RIDGE.md#reproduction).

```sh
export PYTHONPATH=project_demo
export TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for season in 2023-24 2024-25 2025-26 2026-27; do
  for batch in 32 128; do
    .venv/bin/python -m experiments.whole_game_capacity.opening_forward_fit --season "$season" --policy forward --model tanh_q --batch-size "$batch"
  done
done
.venv/bin/python -m experiments.whole_game_capacity.opening_tanh_batch_report
```

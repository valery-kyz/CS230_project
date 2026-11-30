# Learning rate for the two-layer query + tanh model

The lowest mean best validation loss on the three earlier splits was 0.5780 at a learning rate of 0.001. On the 2026-27 split the mean absolute validation step was 0.0157 at 0.001, 0.0128 at 0.0006, 0.0084 at 0.0003.

Each run uses seed 42, batch size 64, the same chronological ridge predictions and the same training, validation and opening games. Only Adam’s learning rate changes. Checkpoints are selected by minimum validation log loss, with 20 epochs of early-stopping patience. These season openings have been examined in earlier experiments. The first comparison used 0.001 and 0.0003. The intermediate rate of 0.0006 was added after examining the initial results.

## Training curves

The mean validation step is the average absolute change in validation loss over the 19 transitions from epoch 1 through epoch 20. The step measure uses the same epochs for all rates. The final validation loss is from the last epoch each fit ran.

| Opening | Learning rate | Mean validation step | Selected / last epoch | Best validation loss | Final validation loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2023-24 | 0.001 | 0.0121 | 3 / 23 | 0.6130 | 0.6674 |
| 2023-24 | 0.0006 | 0.0243 | 3 / 23 | 0.6187 | 0.7017 |
| 2023-24 | 0.0003 | 0.0074 | 3 / 23 | 0.6180 | 0.7009 |
| 2024-25 | 0.001 | 0.0118 | 6 / 26 | 0.5512 | 0.5894 |
| 2024-25 | 0.0006 | 0.0206 | 4 / 24 | 0.5556 | 0.6874 |
| 2024-25 | 0.0003 | 0.0097 | 6 / 26 | 0.5716 | 0.6620 |
| 2025-26 | 0.001 | 0.0163 | 5 / 25 | 0.5697 | 0.7036 |
| 2025-26 | 0.0006 | 0.0174 | 5 / 25 | 0.5736 | 0.6747 |
| 2025-26 | 0.0003 | 0.0096 | 5 / 25 | 0.5808 | 0.6864 |
| 2026-27 | 0.001 | 0.0157 | 4 / 24 | 0.5079 | 0.5669 |
| 2026-27 | 0.0006 | 0.0128 | 10 / 30 | 0.4993 | 0.6255 |
| 2026-27 | 0.0003 | 0.0084 | 9 / 29 | 0.5259 | 0.5858 |

| Learning rate | Mean validation step, earlier three | Mean best validation loss, earlier three |
| ---: | ---: | ---: |
| 0.001 | 0.0134 | 0.5780 |
| 0.0006 | 0.0208 | 0.5826 |
| 0.0003 | 0.0089 | 0.5901 |

![Epoch-by-epoch training and validation loss](artifacts/opening_forward_ridge/2026-27/tanh-learning-rates.png)

Epoch zero is the shared ridge-only validation score. Each line shows the recorded epoch losses.

## Opening games

Each season cell gives correct picks, accuracy and win log loss. The historical mean weights the three earlier seasons equally.

| Model | Historical mean accuracy / loss | 2023-24 | 2024-25 | 2025-26 | 2026-27 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original ridge + co-play | 71.19% / 0.5418 | 198/287 (68.99%) / 0.5563 | 206/287 (71.78%) / 0.5391 | 206/283 (72.79%) / 0.5300 | 185/286 (64.69%) / 0.5830 |
| Query + tanh, 0.001 | 70.81% / 0.5584 | 207/287 (72.13%) / 0.5577 | 210/287 (73.17%) / 0.5359 | 190/283 (67.14%) / 0.5814 | 197/286 (68.88%) / 0.5925 |
| Query + tanh, 0.0006 | 71.05% / 0.5546 | 211/287 (73.52%) / 0.5583 | 204/287 (71.08%) / 0.5322 | 194/283 (68.55%) / 0.5733 | 184/286 (64.34%) / 0.6300 |
| Query + tanh, 0.0003 | 68.73% / 0.5779 | 188/287 (65.51%) / 0.6240 | 208/287 (72.47%) / 0.5360 | 193/283 (68.20%) / 0.5737 | 184/286 (64.34%) / 0.6465 |

Paired differences below subtract the 0.001 model from each lower-rate model. The 95% intervals resample games within each opening with the fitted checkpoints held fixed.

| Lower rate | Openings | Accuracy change, percentage points (95% interval) | Log-loss change (95% interval) |
| ---: | --- | ---: | ---: |
| 0.0006 | Earlier three | +0.24 (-1.64, +2.11) | -0.0038 (-0.0162, +0.0078) |
| 0.0006 | 2026-27 | -4.55 (-9.44, +0.00) | +0.0374 (-0.0047, +0.0822) |
| 0.0003 | Earlier three | -2.09 (-4.30, +0.13) | +0.0196 (+0.0051, +0.0342) |
| 0.0003 | 2026-27 | -4.55 (-9.44, +0.35) | +0.0539 (+0.0149, +0.0942) |

## Reproduction

Use the prepared data and standard-rate fits from the [chronological ridge comparison](OPENING_FORWARD_RIDGE.md#reproduction).

```sh
for season in 2023-24 2024-25 2025-26 2026-27; do
  for rate in 0.0003 0.0006; do
    .venv/bin/python -m experiments.whole_game_capacity.opening_forward_fit --season "$season" --policy forward --model tanh_q --learning-rate "$rate"
  done
done
.venv/bin/python -m experiments.whole_game_capacity.opening_tanh_learning_rate_report
```

# Scorer dropout in the two-layer query + tanh model

Both hidden layers of the final scorer used either 25% or 10% dropout during training. The teammate and opponent attention blocks used 10% dropout on attention weights, output updates and both feed-forward layers in both runs. Each model used Adam at 0.001, batch size 64, seed 42, the same chronological ridge offsets and the same training and validation games. The minimum validation win log loss selected the checkpoint. The opening games have been used in earlier experiments.

## Winners and win probabilities

Each earlier opening receives equal weight in the historical mean. Season cells list correct winner picks, accuracy and win log loss.

| Scorer dropout | Earlier mean best validation loss | Earlier mean opening accuracy / loss | 2023-24 | 2024-25 | 2025-26 | 2026-27 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25% | 0.5780 | 70.81% / 0.5584 | 207/287 (72.13%) / 0.5577 | 210/287 (73.17%) / 0.5359 | 190/283 (67.14%) / 0.5814 | 197/286 (68.88%) / 0.5925 |
| 10% | 0.5666 | 71.63% / 0.5791 | 207/287 (72.13%) / 0.5627 | 214/287 (74.56%) / 0.5314 | 193/283 (68.20%) / 0.6433 | 190/286 (66.43%) / 0.6453 |

## Validation after the selected checkpoint

The ten-epoch change is validation loss ten epochs after the selected checkpoint minus its value at selection. Higher values indicate faster deterioration over this interval.

| Opening | Scorer dropout | Saved epoch | Best validation loss | Change after ten epochs |
| --- | ---: | ---: | ---: | ---: |
| 2023-24 | 25% | 3 | 0.6130 | +0.0403 |
| 2023-24 | 10% | 2 | 0.6167 | +0.0683 |
| 2024-25 | 25% | 6 | 0.5512 | +0.0419 |
| 2024-25 | 10% | 4 | 0.5547 | +0.0919 |
| 2025-26 | 25% | 5 | 0.5697 | +0.0959 |
| 2025-26 | 10% | 12 | 0.5285 | +0.0348 |
| 2026-27 | 25% | 4 | 0.5079 | +0.0302 |
| 2026-27 | 10% | 6 | 0.4840 | +0.0914 |

## Paired opening results

Differences compare 10% minus 25% dropout. The intervals resample games within each opening and condition on these fitted checkpoints.

| Openings | Accuracy change, percentage points (95% interval) | Log loss change (95% interval) |
| --- | ---: | ---: |
| Earlier three | +0.82 (-1.17, +2.81) | +0.0208 (-0.0002, +0.0424) |
| 2026-27 | -2.45 (-6.29, +1.40) | +0.0528 (+0.0113, +0.0971) |

## Reproduction

Use the prepared data and baseline fits from the [chronological ridge comparison](OPENING_FORWARD_RIDGE.md#reproduction).

```sh
for season in 2023-24 2024-25 2025-26 2026-27; do
  .venv/bin/python -m experiments.whole_game_capacity.opening_forward_fit --season "$season" --policy forward --model tanh_q --scorer-dropout 0.1
done
.venv/bin/python -m experiments.whole_game_capacity.opening_scorer_dropout_report
```

# Averaging two seeds of the original ridge + co-play model

Each fold uses the same training games, validation games, frozen ridge model and chronological ridge training offsets for both copies. The neural training seed changes from 42 to 142. Each copy uses its own minimum-validation-loss checkpoint. The ensemble assigns equal weight to each checkpoint’s home-win probability for the same game.

## Season-opening games

Each cell gives correct picks, accuracy and log loss. The earlier mean gives each of the three previous openings equal weight. These games use actual minutes and court overlap from completed games. All four openings have been examined during project development.

| Model | Earlier mean accuracy / log loss | 2023-24 | 2024-25 | 2025-26 | 2026-27 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single, seed 42 | 71.19% / 0.5418 | 198/287 (68.99%) / 0.5563 | 206/287 (71.78%) / 0.5391 | 206/283 (72.79%) / 0.5300 | 185/286 (64.69%) / 0.5830 |
| Single, seed 142 | 70.48% / 0.5476 | 191/287 (66.55%) / 0.6193 | 214/287 (74.56%) / 0.5203 | 199/283 (70.32%) / 0.5031 | 189/286 (66.08%) / 0.6002 |
| Two-seed ensemble | 72.46% / 0.5379 | 205/287 (71.43%) / 0.5770 | 213/287 (74.22%) / 0.5247 | 203/283 (71.73%) / 0.5119 | 188/286 (65.73%) / 0.5661 |

The single models picked different winners on 55/287 games in 2023-24, 20/287 games in 2024-25, 27/283 games in 2025-26, 36/286 games in 2026-27.

## Validation games

Each fold used this earlier chronological block for checkpoint selection.

| Model | Earlier mean accuracy / log loss | 2023-24 | 2024-25 | 2025-26 | 2026-27 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single, seed 42 | 69.59% / 0.5607 | 220/326 (67.48%) / 0.5991 | 232/326 (71.17%) / 0.5366 | 230/328 (70.12%) / 0.5464 | 239/325 (73.54%) / 0.5024 |
| Single, seed 142 | 68.88% / 0.5642 | 215/326 (65.95%) / 0.6233 | 235/326 (72.09%) / 0.5338 | 225/328 (68.60%) / 0.5354 | 243/325 (74.77%) / 0.5032 |
| Two-seed ensemble | 68.67% / 0.5564 | 216/326 (66.26%) / 0.6031 | 231/326 (70.86%) / 0.5303 | 226/328 (68.90%) / 0.5358 | 235/325 (72.31%) / 0.4920 |

The single models picked different winners on 67/326 games in 2023-24, 39/326 games in 2024-25, 25/328 games in 2025-26, 46/325 games in 2026-27.

## Paired differences on opening games

Each difference subtracts the named single model from the ensemble. The 95% bootstrap intervals resample matched games within each season and hold the two fitted checkpoints fixed.

| Compared with | Openings | Accuracy change in percentage points (95% interval) | Log-loss change (95% interval) |
| --- | --- | ---: | ---: |
| Seed 42 | Earlier three | +1.27 (-0.24, +2.91) | -0.0039 (-0.0118, +0.0040) |
| Seed 42 | 2026-27 | +1.05 (-2.45, +4.20) | -0.0169 (-0.0443, +0.0070) |
| Seed 142 | Earlier three | +1.98 (+0.24, +3.72) | -0.0097 (-0.0174, -0.0022) |
| Seed 142 | 2026-27 | -0.35 (-2.80, +2.10) | -0.0341 (-0.0810, +0.0012) |

## Reproduction

Prepare the chronological folds, frozen ridge and seed 42 runs using the [original comparison](OPENING_FORWARD_RIDGE.md#reproduction).

```sh
export PYTHONPATH=project_demo:.
for season in 2023-24 2024-25 2025-26 2026-27; do
  .venv/bin/python -m experiments.whole_game_capacity.opening_forward_fit --season "$season" --policy forward --model original --training-seed 142
done
.venv/bin/python -m experiments.whole_game_capacity.opening_original_ensemble_report
```

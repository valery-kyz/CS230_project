# Five runs of the original ridge + co-play model

The five runs used seeds 42, 142, 242, 342 and 442. The seeds and equal weights were fixed for this comparison. Each ensemble averages its members’ home-win probabilities for each game. Each run used the same training games, frozen ridge and chronological ridge offsets within each fold and retained its own checkpoint with the lowest predictive validation loss.

## Winner prediction

Each season cell gives correct picks, accuracy and log loss. The earlier mean weights the three prior openings equally. The final column covers the earlier validation window used to select checkpoints for the latest opening. The inputs include actual player minutes and court overlap from completed games. All four openings have been examined during project development.

| Model | Earlier mean accuracy / loss | 2023-24 | 2024-25 | 2025-26 | 2026-27 | Latest fold validation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ridge | 68.38% / 0.6081 | 200/287 (69.69%) / 0.6123 | 191/287 (66.55%) / 0.6113 | 195/283 (68.90%) / 0.6006 | 179/286 (62.59%) / 0.6114 | 227/325 (69.85%) / 0.6021 |
| Seed 42 | 71.19% / 0.5418 | 198/287 (68.99%) / 0.5563 | 206/287 (71.78%) / 0.5391 | 206/283 (72.79%) / 0.5300 | 185/286 (64.69%) / 0.5830 | 239/325 (73.54%) / 0.5024 |
| Seed 142 | 70.48% / 0.5476 | 191/287 (66.55%) / 0.6193 | 214/287 (74.56%) / 0.5203 | 199/283 (70.32%) / 0.5031 | 189/286 (66.08%) / 0.6002 | 243/325 (74.77%) / 0.5032 |
| Seed 242 | 68.86% / 0.5723 | 191/287 (66.55%) / 0.6120 | 194/287 (67.60%) / 0.5933 | 205/283 (72.44%) / 0.5116 | 192/286 (67.13%) / 0.5703 | 249/325 (76.62%) / 0.4909 |
| Seed 342 | 69.43% / 0.5372 | 198/287 (68.99%) / 0.5476 | 199/287 (69.34%) / 0.5139 | 198/283 (69.96%) / 0.5499 | 184/286 (64.34%) / 0.5741 | 237/325 (72.92%) / 0.4819 |
| Seed 442 | 69.32% / 0.5580 | 189/287 (65.85%) / 0.5652 | 204/287 (71.08%) / 0.5706 | 201/283 (71.02%) / 0.5382 | 184/286 (64.34%) / 0.5655 | 230/325 (70.77%) / 0.5123 |
| First two seeds | 72.46% / 0.5379 | 205/287 (71.43%) / 0.5770 | 213/287 (74.22%) / 0.5247 | 203/283 (71.73%) / 0.5119 | 188/286 (65.73%) / 0.5661 | 235/325 (72.31%) / 0.4920 |
| All five seeds | 71.53% / 0.5339 | 200/287 (69.69%) / 0.5641 | 207/287 (72.13%) / 0.5246 | 206/283 (72.79%) / 0.5131 | 192/286 (67.13%) / 0.5579 | 244/325 (75.08%) / 0.4818 |

## Five seeds compared with two

Differences subtract the two-seed ensemble. The paired 95% bootstrap intervals resample games within openings, keeping all fitted models fixed. A gain or loss is a game where the two ensembles picked different winners.

| Opening | Correct picks gained / lost | Accuracy change in percentage points (95% interval) | Log-loss change (95% interval) |
| --- | ---: | ---: | ---: |
| Earlier three | 20 / 28 | -0.92 (-2.45, +0.70) | -0.0040 (-0.0101, +0.0021) |
| 2026-27 | 12 / 8 | +1.40 (-1.40, +4.55) | -0.0082 (-0.0229, +0.0056) |

## Reproduction

The [two-seed comparison](OPENING_ORIGINAL_ENSEMBLE.md#reproduction) gives the data preparation and training instructions for the first two members.

```sh
export PYTHONPATH=project_demo:.
export TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for season in 2023-24 2024-25 2025-26 2026-27; do
  for seed in 242 342 442; do
    .venv/bin/python -m experiments.whole_game_capacity.opening_forward_fit --season "$season" --model original --policy forward --training-seed "$seed"
  done
done
.venv/bin/python -m experiments.whole_game_capacity.opening_original_ensemble_report --five-seeds
```

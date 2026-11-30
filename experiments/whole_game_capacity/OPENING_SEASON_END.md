# Final player statistics on three completed season openings

The target is the winner of each completed game. The season-end arm uses the player's final statistics for the game's own season and phase throughout training, checkpoint validation and opening evaluation. Final statistics include information from the game being evaluated and from games played later. For example, the feature list includes season plus-minus and net rating. These results describe retrospective classification. The as-of-game arm uses the prior regular-season profile and its date-aware fallback.

Across the three openings, matching final profiles cover 18,663/18,663 player-game appearances (100.00% of observed minutes). Immediately preceding regular-season profiles cover 16,492/18,663 appearances (91.92% of minutes). The as-of arm uses its older-profile or newcomer fallback for the rest. Individual columns can still require imputation.

Both arms use identical chronological games, rosters, observed minutes and shared court time. Each arm fits its own ridge, forward-only training offsets, attention models and validation-selected checkpoints. Ensembles average home-win probabilities with equal weights. The two-run ensemble uses 42 and 142. The five-run ensemble adds 242, 342 and 442.

All three season-opening samples have been examined in earlier experiments. The 2026–27 season is still in progress and has no final regular-season snapshot.

## Main models

Each opening cell gives correct winners, accuracy and binary log loss. The mean assigns equal weight to each season. Lower log loss favors more accurate probabilities.

| Model | Profiles | Mean accuracy / loss | 2023-24 | 2024-25 | 2025-26 |
| --- | --- | ---: | ---: | ---: | ---: |
| Ridge | As of game | 68.38% / 0.6081 | 200/287 (69.69%) / 0.6123 | 191/287 (66.55%) / 0.6113 | 195/283 (68.90%) / 0.6006 |
| Ridge | Season end | 71.64% / 0.5542 | 206/287 (71.78%) / 0.5489 | 206/287 (71.78%) / 0.5796 | 202/283 (71.38%) / 0.5341 |
| Original, seed 42 | As of game | 71.19% / 0.5418 | 198/287 (68.99%) / 0.5563 | 206/287 (71.78%) / 0.5391 | 206/283 (72.79%) / 0.5300 |
| Original, seed 42 | Season end | 74.10% / 0.4836 | 206/287 (71.78%) / 0.4857 | 214/287 (74.56%) / 0.5046 | 215/283 (75.97%) / 0.4604 |
| Two seeds | As of game | 72.46% / 0.5379 | 205/287 (71.43%) / 0.5770 | 213/287 (74.22%) / 0.5247 | 203/283 (71.73%) / 0.5119 |
| Two seeds | Season end | 74.33% / 0.4712 | 209/287 (72.82%) / 0.4792 | 216/287 (75.26%) / 0.4825 | 212/283 (74.91%) / 0.4519 |
| Five seeds | As of game | 71.53% / 0.5339 | 200/287 (69.69%) / 0.5641 | 207/287 (72.13%) / 0.5246 | 206/283 (72.79%) / 0.5131 |
| Five seeds | Season end | 73.98% / 0.4696 | 209/287 (72.82%) / 0.4758 | 216/287 (75.26%) / 0.4802 | 209/283 (73.85%) / 0.4529 |
| Seed 142 | As of game | 70.48% / 0.5476 | 191/287 (66.55%) / 0.6193 | 214/287 (74.56%) / 0.5203 | 199/283 (70.32%) / 0.5031 |
| Seed 142 | Season end | 75.15% / 0.4672 | 211/287 (73.52%) / 0.4854 | 215/287 (74.91%) / 0.4675 | 218/283 (77.03%) / 0.4487 |
| Seed 242 | As of game | 68.86% / 0.5723 | 191/287 (66.55%) / 0.6120 | 194/287 (67.60%) / 0.5933 | 205/283 (72.44%) / 0.5116 |
| Seed 242 | Season end | 73.86% / 0.4711 | 209/287 (72.82%) / 0.4830 | 215/287 (74.91%) / 0.4796 | 209/283 (73.85%) / 0.4509 |
| Seed 342 | As of game | 69.43% / 0.5372 | 198/287 (68.99%) / 0.5476 | 199/287 (69.34%) / 0.5139 | 198/283 (69.96%) / 0.5499 |
| Seed 342 | Season end | 73.27% / 0.4911 | 211/287 (73.52%) / 0.4878 | 213/287 (74.22%) / 0.4852 | 204/283 (72.08%) / 0.5005 |
| Seed 442 | As of game | 69.32% / 0.5580 | 189/287 (65.85%) / 0.5652 | 204/287 (71.08%) / 0.5706 | 201/283 (71.02%) / 0.5382 |
| Seed 442 | Season end | 72.94% / 0.4752 | 201/287 (70.03%) / 0.4877 | 211/287 (73.52%) / 0.4852 | 213/283 (75.27%) / 0.4525 |

## Paired differences

Each cell subtracts the as-of result from the season-end result. Accuracy changes are in percentage points. The mean 95% intervals resample paired games within each season and hold the fitted checkpoints fixed.

| Model | Mean accuracy change (95% interval) | Mean loss change (95% interval) | 2023-24 accuracy / loss change | 2024-25 accuracy / loss change | 2025-26 accuracy / loss change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ridge | +3.26 (+0.33, +6.30) | -0.0538 (-0.0748, -0.0334) | +2.09 / -0.0634 | +5.23 / -0.0317 | +2.47 / -0.0664 |
| Original, seed 42 | +2.92 (+0.11, +5.94) | -0.0582 (-0.0843, -0.0318) | +2.79 / -0.0706 | +2.79 / -0.0345 | +3.18 / -0.0695 |
| Two seeds | +1.87 (-1.04, +4.79) | -0.0667 (-0.0901, -0.0445) | +1.39 / -0.0978 | +1.05 / -0.0423 | +3.18 / -0.0600 |
| Five seeds | +2.44 (-0.35, +5.14) | -0.0643 (-0.0851, -0.0434) | +3.14 / -0.0883 | +3.14 / -0.0443 | +1.06 / -0.0602 |

## Benefit of attention within each profile policy

| Profiles | Comparison | Mean accuracy change in points (95% interval) | Mean log-loss change (95% interval) |
| --- | --- | ---: | ---: |
| As of game | Five seeds versus ridge | +3.15 (+0.71, +5.71) | -0.0741 (-0.0892, -0.0597) |
| As of game | Five seeds versus two seeds | -0.92 (-2.45, +0.70) | -0.0040 (-0.0101, +0.0021) |
| Season end | Five seeds versus ridge | +2.33 (+0.47, +4.20) | -0.0846 (-0.0997, -0.0690) |
| Season end | Five seeds versus two seeds | -0.35 (-1.29, +0.58) | -0.0016 (-0.0070, +0.0033) |

## Additional training configurations

All variants use seed 42. Defaults are Adam at 0.001, batch size 64, 25% scorer dropout and 10% attention dropout. The five original seeds appear above. Together the two tables cover 18 neural training configurations in each arm and season.

| Model | Profiles | Mean accuracy / loss | 2023-24 | 2024-25 | 2025-26 |
| --- | --- | ---: | ---: | ---: | ---: |
| Original, query/key L2 0.0001 | As of game | 69.79% / 0.5396 | 199/287 (69.34%) / 0.5481 | 196/287 (68.29%) / 0.5572 | 203/283 (71.73%) / 0.5133 |
| Original, query/key L2 0.0001 | Season end | 75.04% / 0.4674 | 211/287 (73.52%) / 0.4882 | 215/287 (74.91%) / 0.4701 | 217/283 (76.68%) / 0.4439 |
| Original, attention probability L2 0.01 | As of game | 70.25% / 0.5556 | 199/287 (69.34%) / 0.5552 | 202/287 (70.38%) / 0.5759 | 201/283 (71.02%) / 0.5359 |
| Original, attention probability L2 0.01 | Season end | 74.57% / 0.4693 | 212/287 (73.87%) / 0.4848 | 213/287 (74.22%) / 0.4793 | 214/283 (75.62%) / 0.4439 |
| Original, attention probability L2 0.05 | As of game | 70.82% / 0.5606 | 202/287 (70.38%) / 0.5580 | 207/287 (72.13%) / 0.5522 | 198/283 (69.96%) / 0.5716 |
| Original, attention probability L2 0.05 | Season end | 74.10% / 0.4837 | 212/287 (73.87%) / 0.4895 | 211/287 (73.52%) / 0.4923 | 212/283 (74.91%) / 0.4694 |
| Two-layer ReLU key | As of game | 68.74% / 0.5471 | 195/287 (67.94%) / 0.5757 | 195/287 (67.94%) / 0.5548 | 199/283 (70.32%) / 0.5108 |
| Two-layer ReLU key | Season end | 75.02% / 0.4689 | 215/287 (74.91%) / 0.4714 | 219/287 (76.31%) / 0.4731 | 209/283 (73.85%) / 0.4623 |
| Two-layer ReLU key, query/key L2 0.0001 | As of game | 70.71% / 0.5486 | 199/287 (69.34%) / 0.5725 | 206/287 (71.78%) / 0.5241 | 201/283 (71.02%) / 0.5492 |
| Two-layer ReLU key, query/key L2 0.0001 | Season end | 74.22% / 0.4716 | 206/287 (71.78%) / 0.4701 | 216/287 (75.26%) / 0.4812 | 214/283 (75.62%) / 0.4633 |
| Two-layer query + tanh | As of game | 70.81% / 0.5584 | 207/287 (72.13%) / 0.5577 | 210/287 (73.17%) / 0.5359 | 190/283 (67.14%) / 0.5814 |
| Two-layer query + tanh | Season end | 75.04% / 0.4644 | 210/287 (73.17%) / 0.4628 | 217/287 (75.61%) / 0.4695 | 216/283 (76.33%) / 0.4610 |
| Query + tanh, query/key L2 0.0001 | As of game | 70.35% / 0.5517 | 204/287 (71.08%) / 0.5513 | 206/287 (71.78%) / 0.5330 | 193/283 (68.20%) / 0.5708 |
| Query + tanh, query/key L2 0.0001 | Season end | 73.63% / 0.4803 | 202/287 (70.38%) / 0.4800 | 222/287 (77.35%) / 0.4731 | 207/283 (73.14%) / 0.4877 |
| Query + tanh, attention probability L2 0.05 | As of game | 71.74% / 0.5524 | 208/287 (72.47%) / 0.5355 | 215/287 (74.91%) / 0.5184 | 192/283 (67.84%) / 0.6032 |
| Query + tanh, attention probability L2 0.05 | Season end | 74.45% / 0.4857 | 209/287 (72.82%) / 0.4933 | 215/287 (74.91%) / 0.4797 | 214/283 (75.62%) / 0.4840 |
| Query + tanh, learning rate 0.0006 | As of game | 71.05% / 0.5546 | 211/287 (73.52%) / 0.5583 | 204/287 (71.08%) / 0.5322 | 194/283 (68.55%) / 0.5733 |
| Query + tanh, learning rate 0.0006 | Season end | 73.86% / 0.4954 | 210/287 (73.17%) / 0.5039 | 214/287 (74.56%) / 0.5061 | 209/283 (73.85%) / 0.4760 |
| Query + tanh, learning rate 0.0003 | As of game | 68.73% / 0.5779 | 188/287 (65.51%) / 0.6240 | 208/287 (72.47%) / 0.5360 | 193/283 (68.20%) / 0.5737 |
| Query + tanh, learning rate 0.0003 | Season end | 74.33% / 0.4895 | 215/287 (74.91%) / 0.4828 | 214/287 (74.56%) / 0.5090 | 208/283 (73.50%) / 0.4767 |
| Query + tanh, batch 32 | As of game | 71.29% / 0.5641 | 204/287 (71.08%) / 0.5561 | 208/287 (72.47%) / 0.5465 | 199/283 (70.32%) / 0.5898 |
| Query + tanh, batch 32 | Season end | 74.33% / 0.4765 | 211/287 (73.52%) / 0.4682 | 215/287 (74.91%) / 0.4767 | 211/283 (74.56%) / 0.4845 |
| Query + tanh, batch 128 | As of game | 68.85% / 0.5778 | 187/287 (65.16%) / 0.6237 | 208/287 (72.47%) / 0.5411 | 195/283 (68.90%) / 0.5686 |
| Query + tanh, batch 128 | Season end | 75.49% / 0.4745 | 215/287 (74.91%) / 0.4808 | 220/287 (76.66%) / 0.4730 | 212/283 (74.91%) / 0.4697 |
| Query + tanh, scorer dropout 0.10 | As of game | 71.63% / 0.5791 | 207/287 (72.13%) / 0.5627 | 214/287 (74.56%) / 0.5314 | 193/283 (68.20%) / 0.6433 |
| Query + tanh, scorer dropout 0.10 | Season end | 73.98% / 0.4802 | 206/287 (71.78%) / 0.4724 | 215/287 (74.91%) / 0.5043 | 213/283 (75.27%) / 0.4638 |

## Validation windows

These earlier games were used for checkpoint selection. Each column gives mean validation accuracy and log loss across the three folds.

| Model | As of game | Season end |
| --- | ---: | ---: |
| Ridge | 66.63% / 0.6140 | 69.79% / 0.5804 |
| Original, seed 42 | 69.59% / 0.5607 | 71.73% / 0.5111 |
| Two seeds | 68.67% / 0.5564 | 72.65% / 0.5017 |
| Five seeds | 69.59% / 0.5482 | 72.55% / 0.4989 |

[Five-seed attention comparison](OPENING_SEASON_END_ATTENTION.md)

## Reproduction

Use the [original five-seed study](OPENING_FIVE_SEED_ENSEMBLE.md) and the matched forward-run training settings in the experiment archive. Run from the repository root.

```sh
export PYTHONPATH=project_demo:.
export TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m experiments.whole_game_capacity.opening_final_data
for season in 2023-24 2024-25 2025-26; do
  .venv/bin/python -m experiments.whole_game_capacity.opening_forward_ridge --season-final --season "$season"
done
.venv/bin/python -m experiments.whole_game_capacity.opening_final_train --jobs 4
.venv/bin/python -m experiments.whole_game_capacity.opening_season_end_report
.venv/bin/python -m experiments.whole_game_capacity.opening_final_attention
```

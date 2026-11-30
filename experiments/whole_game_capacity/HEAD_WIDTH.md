# Four 32-dimensional attention heads on chronological NBA games

The two ridge + co-play models trained on 10,790 games through 2026-01-22 with seed 42. The baseline uses eight query, key and value dimensions per head. The challenger uses 32 per head in both the teammate and opponent blocks. Each block projects its four heads back to a 32-dimensional player vector. Both use the same ridge predictions, previous-season player profiles and actual game rotations.

Validation log loss selected epoch 49 for the baseline and epoch 74 for the challenger. The neural parameter counts were 43,714 and 68,866, respectively.

| Panel | Dates | Games | 4 × 8 correct | Accuracy | Log loss | 4 × 32 correct | Accuracy | Log loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Checkpoint validation | 2026-01-23 to 2026-03-12 | 325 | 242 | 74.46% | 0.4925 | 243 | 74.77% | 0.5020 |
| Late 2025–26 test | 2026-03-13 to 2026-06-13 | 324 | 246 | 75.93% | 0.4761 | 248 | 76.54% | 0.4956 |
| 2026–27 test | 2026-10-20 to 2026-11-28 | 286 | 184 | 64.34% | 0.5819 | 186 | 65.03% | 0.5821 |

## Attention concentration

For each player and each head, the peak is the largest weight across eligible players. Both teams are included. Rows require at least two eligible players. Each cell gives the mean peak and the percentage of head rows with a peak above 99%.

| Panel | 4 × 8 teammate | 4 × 32 teammate | 4 × 8 opponent | 4 × 32 opponent |
| --- | ---: | ---: | ---: | ---: |
| Checkpoint validation | 97.94% / 93.13% | 98.97% / 97.36% | 37.00% / 2.89% | 31.19% / 2.66% |
| Late 2025–26 test | 96.63% / 90.92% | 97.70% / 95.18% | 36.63% / 2.83% | 30.04% / 1.90% |
| 2026–27 test | 98.66% / 94.78% | 99.30% / 97.80% | 34.25% / 2.61% | 28.18% / 1.84% |

## Paired holdout differences

Changes are the wider model minus the baseline. The 95% intervals resample games in 4,000 paired bootstrap draws with both checkpoints fixed. Each holdout has appeared in earlier project analyses.

| Panel | Corrected picks | Newly wrong picks | Accuracy change, percentage points (95% interval) | Log-loss change (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| Late 2025–26 test | 18 | 16 | +0.62 (-3.09, +4.32) | +0.0195 (-0.0117, +0.0489) |
| 2026–27 test | 21 | 19 | +0.70 (-3.50, +5.24) | +0.0002 (-0.0329, +0.0345) |

## Reproduction

Run from the repository root with the chronological data and the thread settings in the [training protocol](MIDSEASON.md).

```sh
.venv/bin/python -m experiments.whole_game_capacity.midseason_fit --model hybrid_42
.venv/bin/python -m experiments.whole_game_capacity.midseason_fit --model hybrid_4x32_42
.venv/bin/python -m experiments.whole_game_capacity.midseason_head_width_report
```

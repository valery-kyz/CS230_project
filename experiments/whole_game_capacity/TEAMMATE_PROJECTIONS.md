# Teammate projection experiments in ridge + co-play

Each model has four 8-dimensional heads. The two-layer key uses a 32-unit dense layer, ReLU and a 32-unit linear output. The two-layer key and value applies that architecture separately to each projection. The tanh variant applies tanh after the linear query and key projections. The variants act in the teammate block. All fits within each split share ridge offsets, the opponent architecture, game inputs and checkpoint selection by validation win log loss.

Trainable parameters total 43,714 for original, 44,770 for two-layer key, 45,826 for two-layer key and value, 43,714 for tanh query and key.

The primary shuffled splits use seeds 42–44. Each trains on 10,267 games and uses 582 validation and 590 historical test games. The chronological fit uses seed 42 and trains on 10,790 games through January 22, 2026. Its 325 validation games end March 12. Its 324 historical test games run from March 13 through June 13. Every fit is also evaluated on the same 286 games from October 20 through November 28, 2026. Those games have appeared in previous project evaluations. All inputs use actual minutes and court overlap. The shuffled historical protocol uses a season-end fallback for missing opening profiles. The chronological fit and later-season tests use previous-season profiles.

## Winner prediction

Each cell gives accuracy and win log loss. Lower log loss is better. Shuffled scores average individual model evaluations across the indicated splits. Each split contributes the same number of games.

| Training | Evaluation | Games per fit | Original | Two-layer key | Two-layer key and value | Tanh query and key |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Shuffled 42–44 | Validation | 582 | 73.94% / 0.4914 | 73.42% / 0.4925 | 74.17% / 0.4904 | 72.57% / 0.5099 |
| Shuffled 42–44 | Historical test | 590 | 72.99% / 0.5136 | 72.20% / 0.5230 | 71.86% / 0.5272 | 72.77% / 0.5328 |
| Shuffled 42–44 | 2026–27 test | 286 | 66.43% / 0.5794 | 66.08% / 0.6057 | 65.50% / 0.5835 | 63.17% / 0.6270 |
| Chronological | Validation | 325 | 74.46% / 0.4925 | 73.85% / 0.5106 | 74.15% / 0.5179 | 74.46% / 0.4939 |
| Chronological | Historical test | 324 | 75.93% / 0.4761 | 76.23% / 0.4784 | 76.54% / 0.4742 | 78.70% / 0.4630 |
| Chronological | 2026–27 test | 286 | 64.34% / 0.5819 | 67.13% / 0.5609 | 66.43% / 0.5698 | 62.94% / 0.6156 |

## Attention concentration

Peaks are measured per player and head, pooling both rosters and all evaluated seeds. Only rows with at least two eligible players enter these statistics. Each cell gives the mean largest weight and the percentage of rows assigning more than 99% to one eligible player.

| Training | Evaluation | Stage | Original | Two-layer key | Two-layer key and value | Tanh query and key |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Shuffled 42–44 | Validation | Teammate | 99.85% / 99.03% | 99.90% / 99.39% | 99.41% / 96.29% | 34.34% / 0.00% |
| Shuffled 42–44 | Validation | Opponent | 47.63% / 8.28% | 49.89% / 12.54% | 45.29% / 9.66% | 45.03% / 1.69% |
| Shuffled 42–44 | Historical test | Teammate | 99.84% / 98.96% | 99.90% / 99.34% | 99.39% / 96.23% | 34.39% / 0.00% |
| Shuffled 42–44 | Historical test | Opponent | 47.46% / 8.20% | 49.75% / 12.15% | 45.09% / 9.63% | 44.94% / 1.72% |
| Shuffled 42–44 | 2026–27 test | Teammate | 98.80% / 95.36% | 98.61% / 95.77% | 97.51% / 91.28% | 31.60% / 0.00% |
| Shuffled 42–44 | 2026–27 test | Opponent | 45.45% / 8.70% | 46.84% / 11.68% | 42.44% / 10.20% | 42.57% / 1.52% |
| Chronological | Validation | Teammate | 97.94% / 93.13% | 92.33% / 76.10% | 93.47% / 82.02% | 33.16% / 0.00% |
| Chronological | Validation | Opponent | 37.00% / 2.89% | 41.18% / 2.99% | 39.93% / 4.62% | 45.28% / 2.14% |
| Chronological | Historical test | Teammate | 96.63% / 90.92% | 91.60% / 75.65% | 92.16% / 80.97% | 32.88% / 0.00% |
| Chronological | Historical test | Opponent | 36.63% / 2.83% | 39.40% / 2.48% | 38.81% / 3.53% | 42.78% / 1.44% |
| Chronological | 2026–27 test | Teammate | 98.66% / 94.78% | 93.59% / 77.66% | 95.41% / 84.44% | 32.91% / 0.00% |
| Chronological | 2026–27 test | Opponent | 34.25% / 2.61% | 37.05% / 2.35% | 37.78% / 3.81% | 41.30% / 1.71% |

## Paired test differences

Changes are the first model minus the second. The 95% intervals use 4,000 resamples of whole game IDs, keeping the models paired and including every appearance of a repeated game across seeds together. They condition on these trained checkpoints.

| Training | Evaluation | First minus second | Accuracy change, pp (95% interval) | Log-loss change (95% interval) |
| --- | --- | --- | ---: | ---: |
| Shuffled 42–44 | Historical test | Two-layer key minus Original | -0.79 (-2.25, +0.62) | +0.0094 (-0.0038, +0.0228) |
| Shuffled 42–44 | Historical test | Two-layer key and value minus Original | -1.13 (-2.61, +0.34) | +0.0136 (+0.0011, +0.0265) |
| Shuffled 42–44 | Historical test | Two-layer key and value minus Two-layer key | -0.34 (-1.84, +1.13) | +0.0041 (-0.0098, +0.0184) |
| Shuffled 42–44 | Historical test | Tanh query and key minus Original | -0.23 (-1.74, +1.35) | +0.0191 (+0.0012, +0.0372) |
| Shuffled 42–44 | Historical test | Tanh query and key minus Two-layer key | +0.56 (-1.12, +2.22) | +0.0097 (-0.0094, +0.0297) |
| Shuffled 42–44 | Historical test | Tanh query and key minus Two-layer key and value | +0.90 (-0.67, +2.53) | +0.0056 (-0.0115, +0.0226) |
| Shuffled 42–44 | 2026–27 test | Two-layer key minus Original | -0.35 (-2.68, +1.98) | +0.0263 (+0.0054, +0.0483) |
| Shuffled 42–44 | 2026–27 test | Two-layer key and value minus Original | -0.93 (-3.50, +1.52) | +0.0040 (-0.0155, +0.0236) |
| Shuffled 42–44 | 2026–27 test | Two-layer key and value minus Two-layer key | -0.58 (-3.61, +2.33) | -0.0222 (-0.0498, +0.0043) |
| Shuffled 42–44 | 2026–27 test | Tanh query and key minus Original | -3.26 (-6.18, -0.47) | +0.0476 (+0.0067, +0.0892) |
| Shuffled 42–44 | 2026–27 test | Tanh query and key minus Two-layer key | -2.91 (-5.94, +0.12) | +0.0213 (-0.0208, +0.0635) |
| Shuffled 42–44 | 2026–27 test | Tanh query and key minus Two-layer key and value | -2.33 (-5.36, +0.70) | +0.0435 (+0.0052, +0.0845) |
| Chronological | Historical test | Two-layer key minus Original | +0.31 (-3.09, +3.70) | +0.0022 (-0.0345, +0.0326) |
| Chronological | Historical test | Two-layer key and value minus Original | +0.62 (-2.47, +3.70) | -0.0020 (-0.0524, +0.0386) |
| Chronological | Historical test | Two-layer key and value minus Two-layer key | +0.31 (-2.16, +2.78) | -0.0042 (-0.0351, +0.0237) |
| Chronological | Historical test | Tanh query and key minus Original | +2.78 (-0.31, +5.86) | -0.0132 (-0.0390, +0.0144) |
| Chronological | Historical test | Tanh query and key minus Two-layer key | +2.47 (-0.31, +5.25) | -0.0154 (-0.0438, +0.0160) |
| Chronological | Historical test | Tanh query and key minus Two-layer key and value | +2.16 (-0.31, +4.63) | -0.0112 (-0.0514, +0.0369) |
| Chronological | 2026–27 test | Two-layer key minus Original | +2.80 (-1.40, +6.99) | -0.0210 (-0.0521, +0.0092) |
| Chronological | 2026–27 test | Two-layer key and value minus Original | +2.10 (-1.40, +5.59) | -0.0121 (-0.0420, +0.0160) |
| Chronological | 2026–27 test | Two-layer key and value minus Two-layer key | -0.70 (-3.85, +2.45) | +0.0089 (-0.0207, +0.0408) |
| Chronological | 2026–27 test | Tanh query and key minus Original | -1.40 (-5.59, +2.80) | +0.0337 (-0.0119, +0.0828) |
| Chronological | 2026–27 test | Tanh query and key minus Two-layer key | -4.20 (-8.39, +0.00) | +0.0547 (+0.0110, +0.1019) |
| Chronological | 2026–27 test | Tanh query and key minus Two-layer key and value | -3.50 (-7.69, +0.70) | +0.0458 (-0.0016, +0.0968) |

## Individual checkpoints

Each evaluation cell gives correct picks and log loss. The final columns give attention concentration on the 2026–27 test for that checkpoint.

| Training | Seed | Model | Epoch | Validation | Historical test | 2026–27 test | Teammate peak / rows >99% | Opponent peak / rows >99% |
| --- | ---: | --- | ---: | --- | --- | --- | ---: | ---: |
| Shuffled 42–44 | 42 | Original | 37 | 415/582 / 0.5063 | 427/590 / 0.5255 | 193/286 / 0.5677 | 98.27% / 93.44% | 44.02% / 5.52% |
| Shuffled 42–44 | 42 | Two-layer key | 68 | 425/582 / 0.5005 | 432/590 / 0.5197 | 188/286 / 0.5922 | 99.04% / 96.45% | 42.72% / 4.29% |
| Shuffled 42–44 | 42 | Two-layer key and value | 62 | 414/582 / 0.4912 | 419/590 / 0.5324 | 185/286 / 0.6027 | 99.46% / 97.94% | 56.92% / 20.53% |
| Shuffled 42–44 | 42 | Tanh query and key | 24 | 419/582 / 0.5186 | 420/590 / 0.5677 | 181/286 / 0.6691 | 31.57% / 0.00% | 38.76% / 0.94% |
| Shuffled 42–44 | 43 | Original | 46 | 438/582 / 0.4766 | 429/590 / 0.5174 | 189/286 / 0.5748 | 99.09% / 96.53% | 37.27% / 3.87% |
| Shuffled 42–44 | 43 | Two-layer key | 42 | 434/582 / 0.4881 | 423/590 / 0.5303 | 189/286 / 0.6048 | 97.82% / 93.88% | 40.40% / 6.35% |
| Shuffled 42–44 | 43 | Two-layer key and value | 13 | 443/582 / 0.4828 | 420/590 / 0.5394 | 195/286 / 0.5575 | 94.81% / 82.84% | 32.81% / 3.69% |
| Shuffled 42–44 | 43 | Tanh query and key | 18 | 424/582 / 0.4964 | 426/590 / 0.5324 | 186/286 / 0.6160 | 31.93% / 0.00% | 50.48% / 2.29% |
| Shuffled 42–44 | 44 | Original | 73 | 438/582 / 0.4913 | 436/590 / 0.4980 | 188/286 / 0.5959 | 99.04% / 96.11% | 55.06% / 16.70% |
| Shuffled 42–44 | 44 | Two-layer key | 111 | 423/582 / 0.4887 | 423/590 / 0.5192 | 190/286 / 0.6201 | 98.97% / 96.97% | 57.40% / 24.40% |
| Shuffled 42–44 | 44 | Two-layer key and value | 20 | 438/582 / 0.4972 | 433/590 / 0.5098 | 182/286 / 0.5902 | 98.28% / 93.06% | 37.59% / 6.37% |
| Shuffled 42–44 | 44 | Tanh query and key | 10 | 424/582 / 0.5146 | 442/590 / 0.4981 | 175/286 / 0.5959 | 31.32% / 0.00% | 38.46% / 1.34% |
| Chronological | 42 | Original | 49 | 242/325 / 0.4925 | 246/324 / 0.4761 | 184/286 / 0.5819 | 98.66% / 94.78% | 34.25% / 2.61% |
| Chronological | 42 | Two-layer key | 10 | 240/325 / 0.5106 | 247/324 / 0.4784 | 192/286 / 0.5609 | 93.59% / 77.66% | 37.05% / 2.35% |
| Chronological | 42 | Two-layer key and value | 18 | 241/325 / 0.5179 | 248/324 / 0.4742 | 190/286 / 0.5698 | 95.41% / 84.44% | 37.78% / 3.81% |
| Chronological | 42 | Tanh query and key | 14 | 242/325 / 0.4939 | 255/324 / 0.4630 | 180/286 / 0.6156 | 32.91% / 0.00% | 41.30% / 1.71% |

## Reproduction

Run from the repository root using the training environment described in [the chronological protocol](MIDSEASON.md).

```sh
for split in shuffled_42 shuffled_43 shuffled_44 chronological_42; do
  for variant in key_mlp key_value_mlp qk_tanh; do
    .venv/bin/python -m experiments.whole_game_capacity.teammate_projection_fit --split "$split" --variant "$variant"
  done
done
.venv/bin/python -m experiments.whole_game_capacity.teammate_projection_report
```

[Shuffled split protocol](DEMO_COMPARISON.md) · [Evaluation code](teammate_projection_report.py)

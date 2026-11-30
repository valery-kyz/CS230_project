# Attention with same-season final player statistics

The original five neural seeds use a separate refitted ridge for each feature policy. Each active query player with at least two eligible recipients counts equally. In each of the ten seed pairs, the four heads are matched on that fold’s earlier validation games. Agreement measures how often the matched heads select the same player in the opening games.

| Opening | Profiles | Stage | Player rows per head | Mean largest weight | Cross-seed agreement |
| --- | --- | --- | ---: | ---: | ---: |
| 2023-24 | As-of | Teammate | 6,178 | 91.69% | 27.01% |
| 2023-24 | Final | Teammate | 6,178 | 99.17% | 37.77% |
| 2023-24 | As-of | Opponent | 6,178 | 41.78% | 19.45% |
| 2023-24 | Final | Opponent | 6,178 | 42.15% | 29.44% |
| 2024-25 | As-of | Teammate | 6,250 | 95.58% | 29.47% |
| 2024-25 | Final | Teammate | 6,250 | 98.80% | 35.30% |
| 2024-25 | As-of | Opponent | 6,250 | 49.01% | 24.46% |
| 2024-25 | Final | Opponent | 6,250 | 40.20% | 28.89% |
| 2025-26 | As-of | Teammate | 6,235 | 97.21% | 31.38% |
| 2025-26 | Final | Teammate | 6,235 | 99.12% | 34.47% |
| 2025-26 | As-of | Opponent | 6,235 | 39.64% | 23.98% |
| 2025-26 | Final | Opponent | 6,235 | 46.11% | 31.45% |
| Equal-season mean | As-of | Teammate | — | 94.83% | 29.28% |
| Equal-season mean | As-of | Opponent | — | 43.48% | 22.63% |
| Equal-season mean | Final | Teammate | — | 99.03% | 35.85% |
| Equal-season mean | Final | Opponent | — | 42.82% | 29.93% |

## Recipient profiles on the 2025–26 opening

For both feature policies these contrasts describe the recipient using the same end-of-season basketball statistics, translated back from the training scaler. Individual fields can be clipped or imputed during preparation. Each entry is the shift from allocating attention by shared seconds, using the same eligible players. Rates are per 100 possessions. Usage and center-position weight are percentage-point differences. The table gives the median across the five fits, with all heads matched on validation to the as-of seed-42 reference.

| Stage | Head | Profiles | Points | Assists | Rebounds | Three-point attempts | Usage | Minutes/game | Center |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Teammate | 1 | As-of | +2.52 | +0.32 | +0.00 | +0.11 | +1.76 | +0.66 | -3.34 |
| Teammate | 1 | Final | +2.31 | +0.54 | +0.30 | -0.09 | +1.74 | -0.14 | -0.72 |
| Teammate | 2 | As-of | +1.11 | +0.16 | +0.68 | -0.86 | +0.49 | -1.02 | +8.62 |
| Teammate | 2 | Final | +3.17 | +0.68 | +0.77 | -0.56 | +2.05 | +2.13 | +1.19 |
| Teammate | 3 | As-of | +0.89 | -0.18 | +1.44 | -1.03 | +0.22 | -0.80 | +9.24 |
| Teammate | 3 | Final | -0.61 | -0.09 | -0.07 | -0.23 | -0.34 | -3.59 | -1.92 |
| Teammate | 4 | As-of | +2.11 | +0.38 | +0.72 | -0.47 | +1.49 | +0.94 | +6.69 |
| Teammate | 4 | Final | +2.58 | +0.62 | +0.30 | -0.16 | +2.18 | +0.37 | -0.09 |
| Opponent | 1 | As-of | -2.25 | -0.32 | -0.48 | -0.33 | -1.56 | -3.56 | -3.07 |
| Opponent | 1 | Final | -3.54 | -0.62 | -0.24 | -0.49 | -2.04 | -7.98 | -6.31 |
| Opponent | 2 | As-of | -0.85 | -0.21 | +0.55 | -0.57 | -0.61 | -1.11 | +3.88 |
| Opponent | 2 | Final | -0.91 | -0.33 | +0.04 | -0.34 | -0.69 | -2.67 | +0.69 |
| Opponent | 3 | As-of | -0.86 | -0.03 | -0.26 | -0.11 | -0.59 | -1.60 | -2.85 |
| Opponent | 3 | Final | -0.70 | -0.02 | -0.02 | -0.45 | -0.37 | -1.79 | -0.92 |
| Opponent | 4 | As-of | -1.23 | -0.33 | +0.28 | -0.45 | -0.96 | -1.94 | +2.34 |
| Opponent | 4 | Final | -1.54 | -0.36 | -0.12 | -0.16 | -1.07 | -2.45 | -1.22 |

## Observed assist recipients on the 2025–26 opening

The check covers 15,004 reconciled assists. Given the passer, each head ranks eligible teammates after excluding the passer. Picking by shared playing time achieved 23.36% top-choice accuracy. Exact ties split credit.

- As-of profiles yielded 9.83% to 17.97% across the 20 teammate heads.
- Final profiles yielded 7.20% to 17.75% across the 20 teammate heads.

## Concentration by training configuration

Each cell gives the mean largest attention weight, with equal weight for each opening. All configurations in this table used seed 42.

| Model | Teammate, as-of | Teammate, final | Opponent, as-of | Opponent, final |
| --- | ---: | ---: | ---: | ---: |
| Original, seed 42 | 94.65% | 98.79% | 42.32% | 41.72% |
| Original, query/key L2 0.0001 | 92.89% | 98.40% | 48.55% | 42.89% |
| Original, attention probability L2 0.01 | 91.21% | 97.94% | 46.07% | 50.89% |
| Original, attention probability L2 0.05 | 44.06% | 43.35% | 43.78% | 41.42% |
| Two-layer ReLU key | 90.47% | 98.46% | 42.77% | 43.23% |
| Two-layer ReLU key, query/key L2 0.0001 | 79.47% | 96.34% | 42.06% | 48.69% |
| Two-layer query + tanh | 32.70% | 31.09% | 41.09% | 39.76% |
| Query + tanh, query/key L2 0.0001 | 29.68% | 29.55% | 41.17% | 38.95% |
| Query + tanh, attention probability L2 0.05 | 27.82% | 26.98% | 49.18% | 38.98% |
| Query + tanh, learning rate 0.0006 | 29.41% | 28.60% | 36.67% | 35.03% |
| Query + tanh, learning rate 0.0003 | 27.25% | 27.43% | 32.15% | 31.13% |
| Query + tanh, batch 32 | 32.80% | 32.24% | 46.02% | 41.67% |
| Query + tanh, batch 128 | 29.55% | 29.95% | 36.47% | 35.85% |
| Query + tanh, scorer dropout 0.10 | 32.66% | 32.74% | 42.45% | 34.62% |

Run from the repository root once the checkpoints for both profile policies are available.

```sh
PYTHONPATH=project_demo:. .venv/bin/python -m experiments.whole_game_capacity.opening_final_attention
```

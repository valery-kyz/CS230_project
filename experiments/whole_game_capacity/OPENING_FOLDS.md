# Expanding-window comparison across three NBA season openings

**Original ridge + co-play** ranked first at **0.5357** mean opening log loss. Each season receives one third of the weight. The opening games determine architecture selection. An earlier validation window in each fold determines the training epoch.

| Season opening | Training range and games | Early-stopping range and games | Opening range and games |
| --- | --- | --- | --- |
| 2023-24 | 2017-10-17 to 2023-01-16 (6,874) | 2023-01-17 to 2023-03-08 (326) | 2023-10-24 to 2023-12-02 (287) |
| 2024-25 | 2017-10-17 to 2024-01-25 (8,173) | 2024-01-26 to 2024-03-14 (326) | 2024-10-22 to 2024-11-29 (287) |
| 2025-26 | 2017-10-17 to 2025-01-24 (9,478) | 2025-01-25 to 2025-03-13 (328) | 2025-10-21 to 2025-11-28 (283) |

The two preceding-season cutoffs use whole dates reaching 50% and 75% of eligible games. The opening includes all eligible regular-season games through the first date reaching 280. Each fold fits preprocessing and ridge on its training games. Ridge uses randomized five-fold out-of-fold training scores for the hybrid corrections. Every model uses previous-season player profiles and observed minutes. Attention models also use observed court overlap.

## Opening-game performance

Models are ordered by the unrounded mean log loss. Each season cell shows correct picks and log loss. Mean accuracy weights seasons equally. Paired 95% intervals compare mean log loss with the original hybrid by resampling games within each opening 4,000 times. They condition on these three seasons and fitted checkpoints.

| Model | Mean log loss | Mean accuracy | 2023-24 | 2024-25 | 2025-26 | Change vs. original (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original ridge + co-play | 0.5357 | 70.83% | 209/287 · 0.5296 | 196/287 · 0.5583 | 202/283 · 0.5192 | reference |
| Two-member standalone ensemble | 0.5451 | 71.54% | 202/287 · 0.5630 | 204/287 · 0.5457 | 207/283 · 0.5265 | +0.0094 (-0.0093, +0.0280) |
| Two-layer key and value | 0.5492 | 69.79% | 195/287 · 0.5700 | 199/287 · 0.5444 | 204/283 · 0.5333 | +0.0135 (-0.0045, +0.0318) |
| Tanh query and key | 0.5536 | 70.35% | 205/287 · 0.5564 | 203/287 · 0.5411 | 195/283 · 0.5633 | +0.0179 (-0.0061, +0.0412) |
| Standalone co-play | 0.5545 | 69.32% | 192/287 · 0.5979 | 201/287 · 0.5353 | 201/283 · 0.5304 | +0.0188 (-0.0021, +0.0398) |
| Two-layer key | 0.5568 | 69.79% | 194/287 · 0.6027 | 198/287 · 0.5448 | 206/283 · 0.5228 | +0.0210 (+0.0009, +0.0402) |
| Ridge alone | 0.6130 | 67.79% | 199/287 · 0.6134 | 190/287 · 0.6219 | 192/283 · 0.6038 | +0.0773 (+0.0576, +0.0959) |

## Attention concentration

Each cell gives the mean largest weight and the percentage of player–head rows giving one player over 99%. Rows require at least two eligible keys. The ensemble pools both members’ heads and averages their game probabilities.

| Model | Stage | 2023-24 | 2024-25 | 2025-26 |
| --- | --- | ---: | ---: | ---: |
| Original ridge + co-play | Teammate | 94.52% / 85.33% | 98.10% / 94.20% | 98.43% / 94.14% |
| Original ridge + co-play | Opponent | 49.09% / 7.13% | 44.24% / 5.26% | 42.04% / 5.17% |
| Two-member standalone ensemble | Teammate | 85.84% / 58.31% | 89.22% / 72.09% | 88.47% / 67.57% |
| Two-member standalone ensemble | Opponent | 47.15% / 2.45% | 44.30% / 2.21% | 42.48% / 2.46% |
| Two-layer key and value | Teammate | 92.80% / 82.89% | 97.08% / 90.38% | 97.93% / 93.49% |
| Two-layer key and value | Opponent | 42.58% / 3.82% | 42.71% / 5.91% | 39.16% / 4.25% |
| Tanh query and key | Teammate | 30.65% / 0.00% | 34.11% / 0.00% | 32.80% / 0.00% |
| Tanh query and key | Opponent | 43.35% / 1.64% | 52.79% / 3.72% | 53.86% / 6.87% |
| Standalone co-play | Teammate | 80.75% / 40.89% | 91.37% / 78.44% | 86.86% / 59.61% |
| Standalone co-play | Opponent | 40.23% / 0.50% | 48.19% / 2.94% | 39.86% / 2.06% |
| Two-layer key | Teammate | 94.50% / 86.65% | 97.19% / 89.72% | 97.61% / 91.36% |
| Two-layer key | Opponent | 45.73% / 3.21% | 45.08% / 4.34% | 54.79% / 13.02% |

## Checkpoint selection

Hybrids and the single standalone model use seed 42. The ensemble averages the standalone model with a second fit using seed 142. Each fit selected its own epoch by early-stopping-window log loss.

| Checkpoint | 2023-24 | 2024-25 | 2025-26 |
| --- | ---: | ---: | ---: |
| Original ridge + co-play | 18 | 67 | 45 |
| Two-layer key | 55 | 38 | 27 |
| Two-layer key and value | 15 | 54 | 54 |
| Tanh query and key | 8 | 25 | 25 |
| Standalone co-play | 8 | 41 | 15 |
| Standalone replica (seed 142) | 25 | 11 | 34 |

## Prospective confirmation

The ranking uses these three historical openings exclusively. Some historical games also appeared in earlier shuffled experiments. The confirmation block begins on November 29, 2026 and closes on the first whole date with at least 280 eligible completed games. The selection record pins the matching checkpoint trained through January 22, 2026 and its preprocessing. Confirmation is pending. [Selection record](artifacts/opening_folds/selection.json)

## Reproduction

Run from the repository root with the environment in [the chronological protocol](MIDSEASON.md).

```sh
.venv/bin/python -m experiments.whole_game_capacity.opening_fold_data
for season in 2023-24 2024-25 2025-26; do
  for model in original key_mlp key_value_mlp qk_tanh standalone_42 standalone_142; do
    .venv/bin/python -m experiments.whole_game_capacity.opening_fold_fit --season "$season" --model "$model"
  done
done
.venv/bin/python -m experiments.whole_game_capacity.opening_fold_report
.venv/bin/python -m experiments.whole_game_capacity.opening_fold_confirm
```

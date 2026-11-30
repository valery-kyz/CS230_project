# Tanh and two-layer teammate projections

**Tanh with a two-layer key** recorded 0.5352 mean log loss and 70.81% mean accuracy. Its log loss was below tanh alone in 3 of 3 openings (tanh alone averaged 0.5536). The original ridge + co-play model averaged 0.5357 and 70.83%. The mean largest teammate weight was 31.07% with the combined model and 97.01% with the original.

The primary comparison adds a two-layer key to the model with tanh on its teammate queries and keys. The other six combinations explore which projections benefit from extra depth. Each two-layer projection is a 32-unit dense layer, ReLU, and a 32-unit output layer. The ReLU layer learns a nonlinear key, and tanh on the final query and key limits how much their dot product can shift the softmax weights away from each player's share of court time with the query player. The final value output is linear. Each model has four eight-dimensional heads.

All fits used seed 42, the same game tensors and ridge offsets within each fold, and an earlier validation window for checkpoint selection. Player minutes and court overlap come from completed games. These three openings previously contributed to architecture selection. [Original expanding-window comparison](OPENING_FOLDS.md)

## Winner prediction on season openings

Models are ordered by mean log loss, with equal weight for each opening. Each season cell gives accuracy, correct picks and log loss.

| Teammate projection | Mean log loss | Mean accuracy | 2023-24 | 2024-25 | 2025-26 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tanh + two-layer query | 0.5307 | 72.10% | 74.22% (213/287) / 0.5277 | 71.78% (206/287) / 0.5193 | 70.32% (199/283) / 0.5451 |
| Tanh + all three two-layer projections | 0.5332 | 71.17% | 73.17% (210/287) / 0.5184 | 70.73% (203/287) / 0.5397 | 69.61% (197/283) / 0.5415 |
| Tanh + two-layer key | 0.5352 | 70.81% | 73.17% (210/287) / 0.5386 | 71.43% (205/287) / 0.5250 | 67.84% (192/283) / 0.5419 |
| Original | 0.5357 | 70.83% | 72.82% (209/287) / 0.5296 | 68.29% (196/287) / 0.5583 | 71.38% (202/283) / 0.5192 |
| Two-layer key and value | 0.5492 | 69.79% | 67.94% (195/287) / 0.5700 | 69.34% (199/287) / 0.5444 | 72.08% (204/283) / 0.5333 |
| Tanh + two-layer query and key | 0.5535 | 72.22% | 74.91% (215/287) / 0.5366 | 71.43% (205/287) / 0.5498 | 70.32% (199/283) / 0.5741 |
| Tanh alone | 0.5536 | 70.35% | 71.43% (205/287) / 0.5564 | 70.73% (203/287) / 0.5411 | 68.90% (195/283) / 0.5633 |
| Tanh + two-layer key and value | 0.5554 | 70.25% | 69.34% (199/287) / 0.6058 | 71.08% (204/287) / 0.5263 | 70.32% (199/283) / 0.5340 |
| Two-layer key | 0.5568 | 69.79% | 67.60% (194/287) / 0.6027 | 68.99% (198/287) / 0.5448 | 72.79% (206/283) / 0.5228 |
| Tanh + two-layer value | 0.5576 | 71.17% | 71.78% (206/287) / 0.5418 | 72.82% (209/287) / 0.5747 | 68.90% (195/283) / 0.5562 |
| Tanh + two-layer query and value | 0.5845 | 71.52% | 71.43% (205/287) / 0.6059 | 72.47% (208/287) / 0.5451 | 70.67% (200/283) / 0.6024 |

## Primary two-layer key comparison

Changes are paired within each game. Intervals use 4,000 bootstrap resamples within openings, weight the three seasons equally, and condition on these fits. Negative log-loss changes and positive accuracy changes favor the combined model. The interaction subtracts the effect of adding a second key layer to the original model from the effect of adding it to the tanh model.

| Contrast | Log-loss change (95% interval) | Accuracy change, pp (95% interval) |
| --- | ---: | ---: |
| Combined minus tanh alone | -0.0184 (-0.0360, -0.0010) | +0.46 (-1.64, +2.45) |
| Combined minus original | -0.0005 (-0.0206, +0.0198) | -0.02 (-2.12, +2.20) |
| Combined minus two-layer key alone | -0.0216 (-0.0423, -0.0003) | +1.02 (-1.09, +3.14) |
| Two-layer key × tanh interaction | -0.0394 (-0.0658, -0.0122) | +1.50 (-1.67, +4.64) |

The two-layer query with tanh had the lowest observed mean log loss. Its difference from the original was -0.0050 (95% interval -0.0240 to +0.0143). This exploratory interval does not adjust for selecting the best of seven combinations.

## Attention concentration

If a head used shared seconds alone, each eligible teammate would receive a weight proportional to their shared time, and the largest weight would average 20.00%. Each player's own slot on the diagonal is eligible. On the same rows, the mean total variation distance from those time shares was 0.863 for the original, 0.283 for tanh alone, and 0.263 for tanh with a two-layer key. This distance is the fraction of a head’s weight that must move between players to match their time shares.

Across all measured rows, the largest overlap share was 20.00%. Tanh bounds the learned score of an eight-dimensional head between −√8 and +√8. Even if one player received the highest possible score and every other player the lowest, the weight on that player could reach at most 98.62%. This accounts for the zero teammate rows above 99% in the tanh models.

Each cell gives the mean largest attention weight and the percentage of player–head rows assigning more than 99% to one eligible player. Both teams contribute rows with at least two eligible players. The mean column weights openings equally. [Anthony Edwards’s per-head weights](artifacts/opening_folds/tanh_key_edwards.png)

| Teammate projection | Measured stage | Mean peak / rows >99% | 2023-24 | 2024-25 | 2025-26 |
| --- | --- | ---: | ---: | ---: | ---: |
| Tanh + two-layer query | Teammate | 33.73% / 0.00% | 33.07% / 0.00% | 35.01% / 0.00% | 33.10% / 0.00% |
| Tanh + two-layer query | Opponent | 45.44% / 1.91% | 51.10% / 1.19% | 41.80% / 2.02% | 43.43% / 2.52% |
| Tanh + all three two-layer projections | Teammate | 29.94% / 0.00% | 29.01% / 0.00% | 29.17% / 0.00% | 31.63% / 0.00% |
| Tanh + all three two-layer projections | Opponent | 49.75% / 3.27% | 44.05% / 2.72% | 54.90% / 2.99% | 50.29% / 4.09% |
| Tanh + two-layer key | Teammate | 31.07% / 0.00% | 30.53% / 0.00% | 31.72% / 0.00% | 30.97% / 0.00% |
| Tanh + two-layer key | Opponent | 45.73% / 2.49% | 45.05% / 1.16% | 39.24% / 0.68% | 52.89% / 5.64% |
| Original | Teammate | 97.01% / 91.22% | 94.52% / 85.33% | 98.10% / 94.20% | 98.43% / 94.14% |
| Original | Opponent | 45.12% / 5.85% | 49.09% / 7.13% | 44.24% / 5.26% | 42.04% / 5.17% |
| Two-layer key and value | Teammate | 95.94% / 88.92% | 92.80% / 82.89% | 97.08% / 90.38% | 97.93% / 93.49% |
| Two-layer key and value | Opponent | 41.48% / 4.66% | 42.58% / 3.82% | 42.71% / 5.91% | 39.16% / 4.25% |
| Tanh + two-layer query and key | Teammate | 31.38% / 0.00% | 30.13% / 0.00% | 29.32% / 0.00% | 34.69% / 0.00% |
| Tanh + two-layer query and key | Opponent | 40.67% / 1.40% | 43.07% / 1.98% | 35.80% / 1.07% | 43.15% / 1.16% |
| Tanh alone | Teammate | 32.52% / 0.00% | 30.65% / 0.00% | 34.11% / 0.00% | 32.80% / 0.00% |
| Tanh alone | Opponent | 50.00% / 4.08% | 43.35% / 1.64% | 52.79% / 3.72% | 53.86% / 6.87% |
| Tanh + two-layer key and value | Teammate | 30.53% / 0.00% | 30.90% / 0.00% | 30.38% / 0.00% | 30.31% / 0.00% |
| Tanh + two-layer key and value | Opponent | 51.05% / 2.55% | 56.76% / 1.70% | 48.07% / 3.47% | 48.31% / 2.49% |
| Two-layer key | Teammate | 96.43% / 89.24% | 94.50% / 86.65% | 97.19% / 89.72% | 97.61% / 91.36% |
| Two-layer key | Opponent | 48.53% / 6.85% | 45.73% / 3.21% | 45.08% / 4.34% | 54.79% / 13.02% |
| Tanh + two-layer value | Teammate | 33.57% / 0.00% | 34.19% / 0.00% | 33.08% / 0.00% | 33.43% / 0.00% |
| Tanh + two-layer value | Opponent | 50.85% / 2.76% | 46.75% / 1.05% | 59.64% / 5.41% | 46.15% / 1.82% |
| Tanh + two-layer query and value | Teammate | 32.75% / 0.00% | 32.11% / 0.00% | 32.92% / 0.00% | 33.23% / 0.00% |
| Tanh + two-layer query and value | Opponent | 46.26% / 1.51% | 49.59% / 1.06% | 46.94% / 1.79% | 42.24% / 1.68% |

## Reproduction

Run from the repository root using the prepared historical folds. [Training environment](MIDSEASON.md#reproduce)

```sh
for season in 2023-24 2024-25 2025-26; do
  for model in tanh_k tanh_q tanh_v tanh_qk tanh_kv tanh_qv tanh_qkv; do
    .venv/bin/python -m experiments.whole_game_capacity.opening_fold_fit --season "$season" --model "$model"
  done
done
.venv/bin/python -m experiments.whole_game_capacity.opening_tanh_report
.venv/bin/python -m experiments.whole_game_capacity.opening_tanh_example
```

# Using earlier games to fill missing player profiles

With season-to-date profiles, **Two-layer query + tanh** had the lowest mean log loss across the three earlier season openings (0.5229). On the 2026–27 opening, **Two-layer query + tanh** had the lowest log loss (0.5620) and picked 194 of 286 winners.

The three models estimate winners using observed minutes. The hybrids also use observed teammate and opponent court overlap. All three profile policies use the same expanding-window game splits. Both hybrids train with seed 42, share the same ridge offset within a fold and policy, and select a checkpoint by log loss on a validation period before the season opening.

Prior season only uses a player's previous regular-season profile when available and a missing-profile vector otherwise. Season-end fallback fills absent profiles in training and validation with each player’s eventual final profile for the season and phase. It uses only prior-season profiles on the opening tests. Season to date applies the same missing-profile rule during training, validation and evaluation, using only games on earlier calendar dates.

With season-to-date profiles, players missing last year's profile start from their most recent older NBA regular-season profile if available. Otherwise their starting minutes and scoring rates come from earlier training appearances of players with no archived season profile. The model updates games played, minutes per game and points per game from that player’s earlier games that season. The starting minutes per game carry the weight of 5 appearances, and the starting points per minute carry the weight of 100 minutes. Other unavailable features use training-fold imputation. The immediately preceding-season availability flag and the fraction of missing source fields describe profile coverage. All policies have 507 features per player. [Feature construction](opening_asof_data.py)

On the 2026-27 opening panel, 718 player-game appearances used the fallback (9.30% of minutes). Of these, 120 had an older season profile, and 651 had personal box scores from at least one earlier date that season. Each profile policy includes its own refit of the model.

## Accuracy and win log loss

Each opening cell gives wins picked correctly, accuracy and win log loss. Lower log loss is better. The historical mean weights the three earlier openings equally. The 2026–27 opening ends November 28. These historical and 2026–27 games previously informed project experiments.

| Model | Profile policy | 2023–26 mean accuracy / loss | 2023-24 | 2024-25 | 2025-26 | 2026-27 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ridge | Prior season only | 67.79% / 0.6130 | 199/287 (69.34%) / 0.6134 | 190/287 (66.20%) / 0.6219 | 192/283 (67.84%) / 0.6038 | 180/286 (62.94%) / 0.6185 |
| Ridge | Season-end fallback | 67.09% / 0.6195 | 197/287 (68.64%) / 0.6141 | 190/287 (66.20%) / 0.6276 | 188/283 (66.43%) / 0.6168 | 186/286 (65.03%) / 0.6204 |
| Ridge | Season to date | 68.38% / 0.6077 | 200/287 (69.69%) / 0.6092 | 191/287 (66.55%) / 0.6155 | 195/283 (68.90%) / 0.5983 | 179/286 (62.59%) / 0.6098 |
| Original ridge + co-play | Prior season only | 70.83% / 0.5357 | 209/287 (72.82%) / 0.5296 | 196/287 (68.29%) / 0.5583 | 202/283 (71.38%) / 0.5192 | 184/286 (64.34%) / 0.5819 |
| Original ridge + co-play | Season-end fallback | 70.94% / 0.5386 | 201/287 (70.03%) / 0.5331 | 208/287 (72.47%) / 0.5314 | 199/283 (70.32%) / 0.5511 | 187/286 (65.38%) / 0.5946 |
| Original ridge + co-play | Season to date | 68.97% / 0.5447 | 185/287 (64.46%) / 0.5683 | 204/287 (71.08%) / 0.5270 | 202/283 (71.38%) / 0.5388 | 186/286 (65.03%) / 0.5865 |
| Two-layer query + tanh | Prior season only | 72.10% / 0.5307 | 213/287 (74.22%) / 0.5277 | 206/287 (71.78%) / 0.5193 | 199/283 (70.32%) / 0.5451 | 183/286 (63.99%) / 0.6106 |
| Two-layer query + tanh | Season-end fallback | 69.99% / 0.5479 | 207/287 (72.13%) / 0.5353 | 209/287 (72.82%) / 0.5174 | 184/283 (65.02%) / 0.5911 | 183/286 (63.99%) / 0.6077 |
| Two-layer query + tanh | Season to date | 71.52% / 0.5229 | 210/287 (73.17%) / 0.5164 | 208/287 (72.47%) / 0.5036 | 195/283 (68.90%) / 0.5485 | 194/286 (67.83%) / 0.5620 |

## Paired differences

Positive accuracy changes and negative log-loss changes favor the first model. The 95% intervals use 4,000 paired bootstrap draws of games within each opening and condition on the fitted checkpoints. Each earlier opening has equal weight.

| Comparison | Opening | Accuracy change, pp (95% interval) | Log-loss change (95% interval) |
| --- | --- | ---: | ---: |
| Ridge, season to date minus season-end fallback | Earlier three | +1.29 (-0.35, +2.81) | -0.0118 (-0.0174, -0.0064) |
| Ridge, season to date minus season-end fallback | 2026-27 | -2.45 (-5.59, +0.35) | -0.0106 (-0.0210, +0.0004) |
| Original ridge + co-play, season to date minus season-end fallback | Earlier three | -1.97 (-4.20, +0.35) | +0.0061 (-0.0132, +0.0259) |
| Original ridge + co-play, season to date minus season-end fallback | 2026-27 | -0.35 (-4.90, +3.85) | -0.0082 (-0.0427, +0.0268) |
| Two-layer query + tanh, season to date minus season-end fallback | Earlier three | +1.53 (-0.46, +3.41) | -0.0251 (-0.0471, -0.0025) |
| Two-layer query + tanh, season to date minus season-end fallback | 2026-27 | +3.85 (-0.35, +8.04) | -0.0456 (-0.0890, -0.0054) |
| Original ridge + co-play minus Ridge, both season to date | Earlier three | +0.59 (-1.86, +3.15) | -0.0630 (-0.0850, -0.0409) |
| Original ridge + co-play minus Ridge, both season to date | 2026-27 | +2.45 (-2.45, +7.34) | -0.0233 (-0.0621, +0.0163) |
| Two-layer query + tanh minus Ridge, both season to date | Earlier three | +3.14 (+0.56, +5.93) | -0.0848 (-0.1088, -0.0607) |
| Two-layer query + tanh minus Ridge, both season to date | 2026-27 | +5.24 (+0.35, +10.14) | -0.0477 (-0.0913, -0.0017) |
| Two-layer query + tanh minus Original ridge + co-play, both season to date | Earlier three | +2.54 (+0.09, +4.99) | -0.0218 (-0.0457, +0.0025) |
| Two-layer query + tanh minus Original ridge + co-play, both season to date | 2026-27 | +2.80 (-1.05, +6.99) | -0.0244 (-0.0584, +0.0097) |

## 2026–27 season-to-date profiles by game block

Games are ordered by date and game ID. The final block contains the remaining 16 games.

| Games | Dates | Ridge | Original ridge + co-play | Two-layer query + tanh |
| --- | --- | ---: | ---: | ---: |
| 1–90 | 2026-10-20 to 2026-11-01 | 61/90 (67.78%) / 0.5732 | 64/90 (71.11%) / 0.5278 | 65/90 (72.22%) / 0.5063 |
| 91–180 | 2026-11-01 to 2026-11-13 | 64/90 (71.11%) / 0.5408 | 64/90 (71.11%) / 0.5538 | 63/90 (70.00%) / 0.5652 |
| 181–270 | 2026-11-13 to 2026-11-25 | 45/90 (50.00%) / 0.6933 | 48/90 (53.33%) / 0.6656 | 55/90 (61.11%) / 0.6046 |
| 271–286 | 2026-11-27 to 2026-11-28 | 9/16 (56.25%) / 0.7341 | 10/16 (62.50%) / 0.6550 | 11/16 (68.75%) / 0.6185 |

## 2026–27 teammate attention

Rows include both teams and require at least two eligible players. Each head is measured separately before averaging over player–head rows.

| Season-to-date model | Mean largest teammate weight | Rows above 99% |
| --- | ---: | ---: |
| Original ridge + co-play | 99.29% | 96.70% |
| Two-layer query + tanh | 31.50% | 0.00% |

## Reproduction

Use the project environment and prepared controls in the [historical](OPENING_FOLDS.md) and [2026–27](MIDSEASON_FALLBACK.md) comparisons.

```sh
.venv/bin/python -m experiments.whole_game_capacity.opening_fallback_data
.venv/bin/python -m experiments.whole_game_capacity.opening_asof_data
for season in 2023-24 2024-25 2025-26 2026-27; do
  for model in original tanh_q; do
    .venv/bin/python -m experiments.whole_game_capacity.opening_fold_fit --season "$season" --model "$model" --training-profiles asof
    if [ "$season" != 2026-27 ]; then
      .venv/bin/python -m experiments.whole_game_capacity.opening_fold_fit --season "$season" --model "$model" --training-profiles opening-fill
    fi
  done
done
.venv/bin/python -m experiments.whole_game_capacity.opening_asof_report
```

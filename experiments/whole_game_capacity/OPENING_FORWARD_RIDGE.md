# Chronological ridge and co-play attention

Among the chronologically trained models, **Two-layer query + tanh** picked the most winners (197 of 286) from 2026-10-20 through 2026-11-28. **Original ridge + co-play** had the lowest log loss (0.5830).

All three models use the same season-to-date player profiles, observed minutes and opening games. Both attention models also use observed court overlap. The historical mean weights the three earlier openings equally. Each season cell gives correct picks, accuracy and win log loss. [Dataset and previous models](OPENING_ASOF.md)

## Winner prediction

| Model | Training protocol | Historical mean accuracy / loss | 2023-24 | 2024-25 | 2025-26 | 2026-27 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ridge | Previous shuffled, full attention training | 68.38% / 0.6077 | 200/287 (69.69%) / 0.6092 | 191/287 (66.55%) / 0.6155 | 195/283 (68.90%) / 0.5983 | 179/286 (62.59%) / 0.6098 |
| Ridge | Chronological | 68.38% / 0.6081 | 200/287 (69.69%) / 0.6123 | 191/287 (66.55%) / 0.6113 | 195/283 (68.90%) / 0.6006 | 179/286 (62.59%) / 0.6114 |
| Original ridge + co-play | Previous shuffled, full attention training | 68.97% / 0.5447 | 185/287 (64.46%) / 0.5683 | 204/287 (71.08%) / 0.5270 | 202/283 (71.38%) / 0.5388 | 186/286 (65.03%) / 0.5865 |
| Original ridge + co-play | Shuffled, matched attention training | 71.19% / 0.5430 | 195/287 (67.94%) / 0.6024 | 205/287 (71.43%) / 0.5099 | 210/283 (74.20%) / 0.5166 | 196/286 (68.53%) / 0.5544 |
| Original ridge + co-play | Chronological | 71.19% / 0.5418 | 198/287 (68.99%) / 0.5563 | 206/287 (71.78%) / 0.5391 | 206/283 (72.79%) / 0.5300 | 185/286 (64.69%) / 0.5830 |
| Two-layer query + tanh | Previous shuffled, full attention training | 71.52% / 0.5229 | 210/287 (73.17%) / 0.5164 | 208/287 (72.47%) / 0.5036 | 195/283 (68.90%) / 0.5485 | 194/286 (67.83%) / 0.5620 |
| Two-layer query + tanh | Shuffled, matched attention training | 70.58% / 0.5684 | 212/287 (73.87%) / 0.5406 | 203/287 (70.73%) / 0.5118 | 190/283 (67.14%) / 0.6527 | 207/286 (72.38%) / 0.5584 |
| Two-layer query + tanh | Chronological | 70.81% / 0.5584 | 207/287 (72.13%) / 0.5577 | 210/287 (73.17%) / 0.5359 | 190/283 (67.14%) / 0.5814 | 197/286 (68.88%) / 0.5925 |

## What changed during training

The first training season, 2017–18, initializes ridge and its probability calibration. The first part fits a margin model and the second part supplies out-of-time margins with known outcomes. Five subsequent blocks contain whole calendar dates. Before predicting each block, ridge fits its feature preprocessing and margin coefficients using earlier games. Calibration uses previously scored margins and outcomes, then later blocks extend that history. For evaluation the final ridge uses all outer training games and a positive probability scale calibrated on out-of-time margins.

The matched shuffled control trains the same two attention architectures on the same post-warm-up games and uses the previous randomized five-fold ridge offsets. The full shuffled control also includes the first season in attention training. Every architecture uses seed 42 and its earlier validation window for checkpoint selection. These openings have been used in earlier experiments.

| Opening | Trained through | Validation ended | Final ridge training games | Matched attention training games | Shuffled probability scale | Chronological probability scale |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 2023-24 | 2023-01-16 | 2023-03-08 | 6,874 | 5,568 | 0.14511 | 0.12107 |
| 2024-25 | 2024-01-25 | 2024-03-14 | 8,173 | 6,867 | 0.14512 | 0.12661 |
| 2025-26 | 2025-01-24 | 2025-03-13 | 9,478 | 8,172 | 0.14418 | 0.12217 |
| 2026-27 | 2026-01-22 | 2026-03-12 | 10,790 | 9,484 | 0.14249 | 0.12254 |

The two final ridge fits have the same margin coefficients and intercept. The positive scale maps margin to home-win probability and preserves the sign of the pick. Changing ridge's fold procedure can therefore change standalone log loss and the fitted attention corrections while leaving standalone winner accuracy equal.

## Paired differences

Positive accuracy changes and negative loss changes favor the first model. Intervals use 4,000 paired game bootstrap samples within openings and condition on the fitted checkpoints.

| Comparison | Openings | Accuracy change, pp (95% interval) | Log-loss change (95% interval) |
| --- | --- | ---: | ---: |
| Ridge vs. Ridge (previous shuffled, full attention training) | Earlier three | +0.00 (+0.00, +0.00) | +0.0004 (-0.0036, +0.0045) |
| Ridge vs. Ridge (previous shuffled, full attention training) | 2026-27 | +0.00 (+0.00, +0.00) | +0.0017 (-0.0037, +0.0070) |
| Original ridge + co-play vs. Original ridge + co-play (shuffled, matched attention training) | Earlier three | -0.01 (-2.35, +2.33) | -0.0012 (-0.0168, +0.0146) |
| Original ridge + co-play vs. Original ridge + co-play (shuffled, matched attention training) | 2026-27 | -3.85 (-8.39, +0.70) | +0.0285 (-0.0019, +0.0615) |
| Two-layer query + tanh vs. Two-layer query + tanh (shuffled, matched attention training) | Earlier three | +0.23 (-1.76, +2.33) | -0.0100 (-0.0429, +0.0193) |
| Two-layer query + tanh vs. Two-layer query + tanh (shuffled, matched attention training) | 2026-27 | -3.50 (-7.69, +0.70) | +0.0341 (-0.0072, +0.0735) |
| Original ridge + co-play vs. Ridge (chronological) | Earlier three | +2.81 (+0.34, +5.29) | -0.0663 (-0.0838, -0.0485) |
| Original ridge + co-play vs. Ridge (chronological) | 2026-27 | +2.10 (-3.15, +7.34) | -0.0285 (-0.0722, +0.0181) |
| Two-layer query + tanh vs. Ridge (chronological) | Earlier three | +2.43 (-0.14, +5.24) | -0.0497 (-0.0713, -0.0281) |
| Two-layer query + tanh vs. Ridge (chronological) | 2026-27 | +6.29 (+1.05, +11.54) | -0.0189 (-0.0641, +0.0307) |
| Two-layer query + tanh vs. Original ridge + co-play (chronological) | Earlier three | -0.37 (-2.84, +2.20) | +0.0166 (-0.0025, +0.0357) |
| Two-layer query + tanh vs. Original ridge + co-play (chronological) | 2026-27 | +4.20 (+0.00, +8.39) | +0.0096 (-0.0314, +0.0530) |

## Accuracy with five-point near misses

Every correct winner counts. A wrong winner also counts if the predicted home-minus-away margin is within 5 points of the actual margin. For example, predicting home by 2 when away wins by 3 qualifies. Each model uses a positive multiplier fitted on its earlier validation games to convert its score to points. The table uses the chronological fits. Counts in parentheses show correct picks plus credited near misses.

| Model | Earlier three, mean | 2023-24 | 2024-25 | 2025-26 | 2026-27 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ridge | 70.48% | 71.08% (200 + 4) | 70.03% (191 + 10) | 70.32% (195 + 4) | 65.73% (179 + 9) |
| Original ridge + co-play | 74.69% | 72.82% (198 + 11) | 74.22% (206 + 7) | 77.03% (206 + 12) | 68.88% (185 + 12) |
| Two-layer query + tanh | 75.13% | 75.61% (207 + 10) | 78.40% (210 + 15) | 71.38% (190 + 12) | 71.68% (197 + 8) |

## Chronological models on the 2026–27 opening

| Games | Dates | Ridge | Original ridge + co-play | Two-layer query + tanh |
| --- | --- | ---: | ---: | ---: |
| 1–90 | 2026-10-20 to 2026-11-01 | 61/90 (67.78%) / 0.5792 | 66/90 (73.33%) / 0.5077 | 66/90 (73.33%) / 0.5255 |
| 91–180 | 2026-11-01 to 2026-11-13 | 64/90 (71.11%) / 0.5523 | 60/90 (66.67%) / 0.5285 | 64/90 (71.11%) / 0.5771 |
| 181–270 | 2026-11-13 to 2026-11-25 | 45/90 (50.00%) / 0.6838 | 48/90 (53.33%) / 0.7045 | 56/90 (62.22%) / 0.6908 |
| 271–286 | 2026-11-27 to 2026-11-28 | 9/16 (56.25%) / 0.7183 | 11/16 (68.75%) / 0.6299 | 11/16 (68.75%) / 0.5041 |

## Teammate attention on the 2026–27 opening

Each row summarizes the attention one player assigns to eligible teammates in one head. The averages include rows with at least two eligible players on both teams.

| Model | Mean largest teammate weight | Rows with a weight above 99% |
| --- | ---: | ---: |
| Original ridge + co-play | 98.75% | 93.71% |
| Two-layer query + tanh | 32.13% | 0.00% |

## Reproduction

Run from the repository root using the [season-to-date training environment](OPENING_ASOF.md#reproduction).

```sh
.venv/bin/python -m experiments.whole_game_capacity.opening_forward_ridge
for season in 2023-24 2024-25 2025-26 2026-27; do
  for policy in shuffled_matched forward; do
    for model in original tanh_q; do
      .venv/bin/python -m experiments.whole_game_capacity.opening_forward_fit --season "$season" --policy "$policy" --model "$model"
    done
  done
done
.venv/bin/python -m experiments.whole_game_capacity.opening_forward_ridge_report
```

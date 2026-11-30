# Standalone co-play on the matched season openings

The selected standalone recipe averages the win probabilities of two fits of the original co-play architecture, using seeds 42 and 142. The recipe follows the [earlier chronological and standalone results](STANDALONE.md). Each fit uses the same outer training partition, inputs, and validation games as its comparison models. The standalone branch trains on the entire partition. The hybrids use 2017–18 to initialize ridge before learning their neural corrections. Validation log loss selects checkpoints.

Each cell gives winner accuracy, binary log loss, and accuracy including five-point near misses. A wrong winner counts as a near miss when the predicted point margin is within five points of the actual margin. Positive margin multipliers are fit on earlier validation games using each predictor's own score. For ensembles, the score is the logit of the average win probability.

Minutes and court overlap come from completed games. Same-season final profiles also include box-score information through the end of the game’s season. These openings have appeared in earlier experiments.

## Earlier three openings with as of game profiles

| Model | Equal-season mean | 2023-24 | 2024-25 | 2025-26 |
| --- | ---: | ---: | ---: | ---: |
| Ridge | 68.38% / 0.6081 / 70.48% | 69.69% / 0.6123 / 71.08% | 66.55% / 0.6113 / 70.03% | 68.90% / 0.6006 / 70.32% |
| Original ridge + co-play, seed 42 | 71.19% / 0.5418 / 74.69% | 68.99% / 0.5563 / 72.82% | 71.78% / 0.5391 / 74.22% | 72.79% / 0.5300 / 77.03% |
| Ridge + co-play, two seeds | 72.46% / 0.5379 / 75.85% | 71.43% / 0.5770 / 73.17% | 74.22% / 0.5247 / 76.66% | 71.73% / 0.5119 / 77.74% |
| Ridge + co-play, five seeds | 71.53% / 0.5339 / 75.74% | 69.69% / 0.5641 / 74.22% | 72.13% / 0.5246 / 75.26% | 72.79% / 0.5131 / 77.74% |
| Ridge + two-layer query + tanh | 70.81% / 0.5584 / 75.13% | 72.13% / 0.5577 / 75.61% | 73.17% / 0.5359 / 78.40% | 67.14% / 0.5814 / 71.38% |
| Ridge + ReLU key with L2 | 70.71% / 0.5486 / 74.91% | 69.34% / 0.5725 / 74.91% | 71.78% / 0.5241 / 74.91% | 71.02% / 0.5492 / 74.91% |
| Standalone co-play, two seeds | 69.90% / 0.5332 / 74.57% | 69.69% / 0.5533 / 73.52% | 70.03% / 0.5200 / 74.56% | 69.96% / 0.5262 / 75.62% |
| Standalone co-play, seed 42 | 70.00% / 0.5437 / 74.79% | 71.43% / 0.5542 / 74.91% | 70.03% / 0.5224 / 75.61% | 68.55% / 0.5544 / 73.85% |
| Standalone co-play, seed 142 | 68.74% / 0.5458 / 73.63% | 69.69% / 0.5680 / 72.82% | 66.20% / 0.5440 / 73.17% | 70.32% / 0.5253 / 74.91% |

## Earlier three openings with season end profiles

| Model | Equal-season mean | 2023-24 | 2024-25 | 2025-26 |
| --- | ---: | ---: | ---: | ---: |
| Ridge | 71.64% / 0.5542 / 74.80% | 71.78% / 0.5489 / 74.22% | 71.78% / 0.5796 / 73.52% | 71.38% / 0.5341 / 76.68% |
| Original ridge + co-play, seed 42 | 74.10% / 0.4836 / 79.71% | 71.78% / 0.4857 / 80.14% | 74.56% / 0.5046 / 77.00% | 75.97% / 0.4604 / 81.98% |
| Ridge + co-play, two seeds | 74.33% / 0.4712 / 79.48% | 72.82% / 0.4792 / 77.70% | 75.26% / 0.4825 / 78.40% | 74.91% / 0.4519 / 82.33% |
| Ridge + co-play, five seeds | 73.98% / 0.4696 / 78.19% | 72.82% / 0.4758 / 76.66% | 75.26% / 0.4802 / 77.35% | 73.85% / 0.4529 / 80.57% |
| Ridge + two-layer query + tanh | 75.04% / 0.4644 / 80.29% | 73.17% / 0.4628 / 78.40% | 75.61% / 0.4695 / 79.79% | 76.33% / 0.4610 / 82.69% |
| Ridge + ReLU key with L2 | 74.22% / 0.4716 / 78.77% | 71.78% / 0.4701 / 76.66% | 75.26% / 0.4812 / 78.40% | 75.62% / 0.4633 / 81.27% |
| Standalone co-play, two seeds | 74.80% / 0.4729 / 81.11% | 73.17% / 0.4850 / 79.79% | 74.56% / 0.4691 / 79.79% | 76.68% / 0.4646 / 83.75% |
| Standalone co-play, seed 42 | 73.76% / 0.4788 / 80.41% | 71.08% / 0.4991 / 79.79% | 73.52% / 0.4695 / 78.40% | 76.68% / 0.4677 / 83.04% |
| Standalone co-play, seed 142 | 74.57% / 0.4792 / 80.87% | 73.52% / 0.4940 / 80.84% | 73.87% / 0.4763 / 79.44% | 76.33% / 0.4673 / 82.33% |

## The 2026–27 opening

The newest fits trained through Jan 22, 2026. The two matched transfer columns use the same training games through Jan 24, 2025. All three columns use 2025–26 regular-season profiles on the opening games and the established date-aware fallback for absent profiles.

| Model | Newest game-date fit | Matched game-date training | Matched season-end training |
| --- | ---: | ---: | ---: |
| Ridge | 62.59% / 0.6114 / 65.73% | 63.29% / 0.6056 / 67.13% | 65.38% / 0.6200 / 68.18% |
| Original ridge + co-play, seed 42 | 64.69% / 0.5830 / 68.88% | 65.38% / 0.5854 / 69.58% | 65.38% / 0.5799 / 68.53% |
| Ridge + co-play, two seeds | 65.73% / 0.5661 / 70.98% | 68.18% / 0.5688 / 72.73% | 65.73% / 0.5724 / 69.93% |
| Ridge + co-play, five seeds | 67.13% / 0.5579 / 71.33% | 66.43% / 0.5742 / 70.63% | 65.38% / 0.5637 / 69.58% |
| Ridge + two-layer query + tanh | 68.88% / 0.5925 / 71.68% | 68.18% / 0.5870 / 72.38% | 68.18% / 0.6224 / 72.73% |
| Ridge + ReLU key with L2 | 62.59% / 0.6720 / 67.48% | 66.43% / 0.5815 / 70.63% | 66.08% / 0.5599 / 69.93% |
| Standalone co-play, two seeds | 65.73% / 0.5588 / 70.98% | 69.23% / 0.5514 / 75.52% | 66.08% / 0.5824 / 68.53% |
| Standalone co-play, seed 42 | 68.88% / 0.5861 / 73.43% | 67.13% / 0.5833 / 72.73% | 65.03% / 0.5891 / 67.48% |
| Standalone co-play, seed 142 | 64.34% / 0.5765 / 70.28% | 66.78% / 0.5555 / 72.73% | 64.69% / 0.5902 / 69.23% |

## Standalone ensemble relative to ridge and the ridge ensemble

Differences subtract the named reference from the standalone ensemble. Accuracy changes are in percentage points. Intervals resample paired games within openings and hold the trained checkpoints fixed.

| Games | Reference | Accuracy change (95% interval) | Log-loss change (95% interval) | Accuracy with near misses, change (95% interval) |
| --- | --- | ---: | ---: | ---: |
| Earlier three, game-date profiles | Ridge | +1.51 (-1.27, +4.32) | -0.0749 (-0.0945, -0.0556) | +4.09 (+1.40, +6.99) |
| Earlier three, game-date profiles | Ridge + co-play, two seeds | -2.56 (-5.01, -0.00) | -0.0047 (-0.0202, +0.0104) | -1.29 (-3.63, +1.28) |
| Earlier three, game-date profiles | Ridge + co-play, five seeds | -1.64 (-4.10, +0.94) | -0.0007 (-0.0148, +0.0134) | -1.17 (-3.61, +1.39) |
| Earlier three, season-end profiles | Ridge | +3.16 (+0.83, +5.49) | -0.0813 (-0.1017, -0.0596) | +6.30 (+3.97, +8.64) |
| Earlier three, season-end profiles | Ridge + co-play, two seeds | +0.47 (-1.50, +2.36) | +0.0017 (-0.0105, +0.0150) | +1.63 (-0.25, +3.61) |
| Earlier three, season-end profiles | Ridge + co-play, five seeds | +0.83 (-1.15, +2.70) | +0.0033 (-0.0088, +0.0170) | +2.92 (+1.05, +4.90) |
| 2026–27, newest game-date fit | Ridge | +3.15 (-1.75, +8.04) | -0.0527 (-0.0924, -0.0092) | +5.24 (+0.35, +10.49) |
| 2026–27, newest game-date fit | Ridge + co-play, two seeds | +0.00 (-4.20, +4.20) | -0.0073 (-0.0409, +0.0279) | +0.00 (-4.20, +4.20) |
| 2026–27, newest game-date fit | Ridge + co-play, five seeds | -1.40 (-5.24, +2.45) | +0.0008 (-0.0267, +0.0332) | -0.35 (-4.55, +3.50) |
| 2026–27, matched game-date training | Ridge | +5.94 (+0.70, +11.19) | -0.0542 (-0.0970, -0.0095) | +8.39 (+3.15, +13.64) |
| 2026–27, matched game-date training | Ridge + co-play, two seeds | +1.05 (-3.15, +5.24) | -0.0174 (-0.0459, +0.0121) | +2.80 (-1.40, +6.99) |
| 2026–27, matched game-date training | Ridge + co-play, five seeds | +2.80 (-1.75, +7.34) | -0.0228 (-0.0510, +0.0068) | +4.90 (+0.35, +9.44) |
| 2026–27, matched season-end training | Ridge | +0.70 (-3.50, +5.24) | -0.0376 (-0.0754, +0.0024) | +0.35 (-3.85, +4.55) |
| 2026–27, matched season-end training | Ridge + co-play, two seeds | +0.35 (-3.50, +3.85) | +0.0100 (-0.0126, +0.0306) | -1.40 (-4.55, +1.75) |
| 2026–27, matched season-end training | Ridge + co-play, five seeds | +0.70 (-2.80, +4.20) | +0.0186 (+0.0005, +0.0366) | -1.05 (-4.20, +2.10) |

## Reproduction

First prepare the matched [game-date and season-end inputs and ridge fits](OPENING_SEASON_END.md#reproduction).

```sh
export PYTHONPATH=project_demo:.
export TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for season in 2023-24 2024-25 2025-26 2026-27; do
  for seed in 42 142; do
    .venv/bin/python -m experiments.whole_game_capacity.opening_standalone_fit --season "$season" --profiles asof --seed "$seed"
    if [ "$season" != 2026-27 ]; then
      .venv/bin/python -m experiments.whole_game_capacity.opening_standalone_fit --season "$season" --profiles final --seed "$seed"
    fi
  done
done
.venv/bin/python -m experiments.whole_game_capacity.opening_standalone_report
```

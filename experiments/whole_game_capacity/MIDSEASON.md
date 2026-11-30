# Chronological comparison with half of 2025–26 in training

All three predictors use 10,790 training games through 2026-01-22. The first 656 of 1,305 eligible games in 2025–26 enter training. Two whole-date cutoffs at 50% and 75% separate training, validation and the late-season test. The cutoffs use game counts. Each model selects its epoch by validation win log loss. The second test follows in 2026–27. Player profiles come from the previous regular season and preprocessing uses the training games. The inputs include actual game minutes and rotations.

The ridge hybrid and regular standalone model use their original architectures with seed 42. The ensemble averages the home-win probabilities from that standalone model and another with seed 142. All use the original shared-time prior, with a fixed attention blend of 0%.

| Set | Dates | Games | Ridge + co-play | Standalone | Standalone ensemble |
| --- | --- | ---: | ---: | ---: | ---: |
| Checkpoint validation | 2026-01-23 to 2026-03-12 | 325 | 242 (74.46%) / 0.4925 | 234 (72.00%) / 0.5412 | 238 (73.23%) / 0.5066 |
| Late 2025–26 test | 2026-03-13 to 2026-06-13 | 324 | 246 (75.93%) / 0.4761 | 252 (77.78%) / 0.4756 | 258 (79.63%) / 0.4499 |
| 2026–27 test | 2026-10-20 to 2026-11-28 | 286 | 184 (64.34%) / 0.5819 | 180 (62.94%) / 0.6042 | 185 (64.69%) / 0.5774 |

Cells give correct picks (accuracy) / win log loss. Lower log loss is better. Both test panels were excluded from training and checkpoint selection. The 2026–27 panel also appeared in earlier project experiments.

## Attention sharpness

For each player and head, take the largest weight among eligible players. Rows with fewer than two eligible players are excluded. Both teams are included. Each table cell gives the mean largest weight and, after the slash, the percentage of head rows whose largest weight exceeds 99%. The ensemble pools the native heads from both members, four per stage per member. Each member uses its own matrices to compute its prediction.

| Set | Model | Teammate mean max / rows >99% | Opponent mean max / rows >99% |
| --- | --- | ---: | ---: |
| Late 2025–26 test | Ridge + co-play attention | 96.63% / 90.92% | 36.63% / 2.83% |
| Late 2025–26 test | Standalone co-play attention | 88.85% / 76.03% | 47.20% / 5.55% |
| Late 2025–26 test | Two standalone models, averaged | 89.46% / 76.62% | 43.26% / 3.95% |
| 2026–27 test | Ridge + co-play attention | 98.66% / 94.78% | 34.25% / 2.61% |
| 2026–27 test | Standalone co-play attention | 90.91% / 76.52% | 45.93% / 4.96% |
| 2026–27 test | Two standalone models, averaged | 91.86% / 78.68% | 42.18% / 3.75% |

The latest 2026–27 game in this panel in which Anthony Edwards played is an example of one player's query row in every head of the refitted models. [Teammate heads](artifacts/chronological_midseason_2026_27/edwards_teammate_attention.png) · [Opponent heads](artifacts/chronological_midseason_2026_27/edwards_opponent_attention.png)

## Differences on the same games

| Test panel | First model minus comparison | Accuracy change, pp (95% interval) | Log-loss change (95% interval) |
| --- | --- | ---: | ---: |
| Late 2025–26 test | Ridge + co-play attention minus Standalone co-play attention | -1.85 (-5.87, +2.47) | +0.0006 (-0.0399, +0.0416) |
| Late 2025–26 test | Two standalone models, averaged minus Standalone co-play attention | +1.85 (-0.62, +4.33) | -0.0256 (-0.0509, -0.0032) |
| Late 2025–26 test | Two standalone models, averaged minus Ridge + co-play attention | +3.70 (+0.00, +7.42) | -0.0262 (-0.0650, +0.0084) |
| 2026–27 test | Ridge + co-play attention minus Standalone co-play attention | +1.40 (-3.85, +6.64) | -0.0223 (-0.0783, +0.0285) |
| 2026–27 test | Two standalone models, averaged minus Standalone co-play attention | +1.75 (-1.05, +4.90) | -0.0268 (-0.0504, -0.0056) |
| 2026–27 test | Two standalone models, averaged minus Ridge + co-play attention | +0.35 (-4.55, +5.24) | -0.0045 (-0.0430, +0.0364) |
| 2026–27 test | New standalone minus earlier chronological standalone | +0.00 (-5.59, +5.59) | +0.0097 (-0.0354, +0.0614) |
| 2026–27 test | New ensemble minus earlier chronological ensemble | +0.35 (-4.20, +4.90) | -0.0031 (-0.0349, +0.0322) |

Intervals use 4,000 paired bootstrap draws of games for these fixed checkpoints. The earlier chronological ensemble trained through 2024–25 and used the full 2025–26 season for checkpoint selection. The new runs extend training and shorten validation.

| 2026–27 attention | Earlier teammate mean max | Updated teammate mean max | Earlier opponent mean max | Updated opponent mean max |
| --- | ---: | ---: | ---: | ---: |
| Standalone co-play attention | 91.71% | 90.91% | 47.51% | 45.93% |
| Two standalone models, averaged | 93.31% | 91.86% | 51.44% | 42.18% |

## Original checkpoint reference

These predictors use the earlier seed-42 shuffled training split and its own preprocessor. The single-model rows use the exact checkpoints distributed with the app. This comparison uses only the 286 games from 2026–27, which follow the original training data.

| Model | Correct | Accuracy | Log loss | Mean largest teammate weight | Mean largest opponent weight |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ridge + co-play attention | 193 | 67.48% | 0.5677 | 98.27% | 44.02% |
| Standalone co-play attention | 194 | 67.83% | 0.5836 | 98.10% | 50.22% |
| Two standalone models, averaged | 193 | 67.48% | 0.5752 | 97.76% | 48.39% |

[Per-head results, entropy, counts and individual seeds](midseason.json)

## Reproduce

```sh
export PYTHONPATH=project_demo TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m experiments.whole_game_capacity.midseason_data
for model in hybrid_42 standalone_42 standalone_142; do
  .venv/bin/python -m experiments.whole_game_capacity.midseason_fit --model "$model"
done
.venv/bin/python -m experiments.whole_game_capacity.midseason_report
.venv/bin/python -m experiments.whole_game_capacity.midseason_heatmap
```

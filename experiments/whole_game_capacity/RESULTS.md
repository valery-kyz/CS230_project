# Whole-game capacity experiments

The study used separate random game splits with 1,701 for seed 42, 1,701 for seed 43, 1,701 for seed 44 in validation. Across the splits, 4,369 distinct games appeared in validation. Each split drew from the same nine-season cohort and used prior-season player profiles and observed game rotations.

## Validation results

The frozen ridge alone scored **0.6039 log loss** and **67.72% accuracy** on these games. Variant 0 refits the demo architecture on this study's splits and scores **0.5508** and **69.66%**. The selected demo's 72.99% test accuracy uses a different training cohort and profile policy. [Comparison on the demo's original splits](DEMO_COMPARISON.md)

The table ranks models by mean validation log loss. Each seed contributes one fitted model and receives equal weight. Accuracy breaks an exact tie. Changes are relative to variant 0. A negative loss change or positive accuracy change favors the variant.

| Rank | ID | Model | Trainable parameters | Log loss | Accuracy | Loss change [95% CI] | Accuracy change, pp [95% CI] |
|---:|:---|:---|---:|---:|---:|---:|---:|
| 1 | 4 | Nonlinear player encoder | 62,050 | 0.5375 | 70.59% | -0.0133 [-0.0208, -0.0061] | +0.92 [-0.05, +1.87] |
| 2 | 3 | Wider player vectors with eight heads | 101,506 | 0.5397 | 70.31% | -0.0111 [-0.0179, -0.0042] | +0.65 [-0.31, +1.56] |
| 3 | 2 | Wider attention only | 52,098 | 0.5399 | 70.41% | -0.0108 [-0.0188, -0.0031] | +0.74 [-0.25, +1.74] |
| 4 | 8b | Remove opponent attention skip | 43,714 | 0.5441 | 69.68% | -0.0066 [-0.0139, +0.0007] | +0.02 [-0.89, +0.93] |
| 5 | 7 | Leaky ReLU in the pair scorer | 43,714 | 0.5446 | 70.14% | -0.0062 [-0.0134, +0.0012] | +0.47 [-0.51, +1.44] |
| 6 | 5 | Wider per-player feed-forward layers | 52,034 | 0.5472 | 69.72% | -0.0036 [-0.0116, +0.0042] | +0.06 [-0.88, +1.03] |
| 7 | 1 | Wider player and attention vectors | 101,506 | 0.5488 | 70.04% | -0.0020 [-0.0100, +0.0057] | +0.37 [-0.62, +1.31] |
| 8 | 6 | Deeper per-player feed-forward layers | 43,874 | 0.5504 | 70.19% | -0.0004 [-0.0081, +0.0073] | +0.53 [-0.44, +1.45] |
| 9 | 0 | Demo control | 43,714 | 0.5508 | 69.66% | +0.0000 [+0.0000, +0.0000] | +0.00 [+0.00, +0.00] |
| 10 | 8a | Remove teammate attention skip | 43,714 | 0.5632 | 69.27% | +0.0125 [+0.0039, +0.0211] | -0.39 [-1.42, +0.57] |

The two lowest-loss models were variants 4 and 3. Their paired log-loss difference (first minus second) was -0.0022 [-0.0093, +0.0049]. The 95% interval treats this choice of models as fixed.

Intervals use 4,000 paired bootstrap draws of unique validation game IDs. Whenever a game appears in multiple splits, the bootstrap resamples it jointly across those fits. Each interval is conditional on the fitted checkpoints. Choosing both epochs and variants on these validation results can make the winning score optimistic.

## Width and head count

Both comparisons were specified before ranking. A negative value favors the first variant.

| Variants | Comparison | Paired log-loss change [95% CI] |
|:---|:---|---:|
| 1 minus 2 | Player width 64 vs. 32 with four 16-dimensional heads | +0.0088 [+0.0013, +0.0163] |
| 3 minus 1 | Eight 8-dimensional vs. four 16-dimensional heads at width 64 | -0.0091 [-0.0165, -0.0016] |

## Individual fits

Each cell gives validation log loss, accuracy and selected epoch. Epoch 0 uses the initial ridge prediction before learning any co-play correction.

| ID | Seed 42 | Seed 43 | Seed 44 |
|:---|---:|---:|---:|
| Ridge | 0.6092, 67.02% | 0.6033, 68.78% | 0.5994, 67.37% |
| 0 | 0.5493, 69.55%, ep. 54 | 0.5498, 70.31%, ep. 32 | 0.5532, 69.14%, ep. 50 |
| 1 | 0.5515, 70.78%, ep. 49 | 0.5533, 69.66%, ep. 45 | 0.5415, 69.66%, ep. 44 |
| 2 | 0.5366, 70.84%, ep. 87 | 0.5431, 70.43%, ep. 75 | 0.5401, 69.96%, ep. 39 |
| 3 | 0.5352, 70.49%, ep. 51 | 0.5446, 70.90%, ep. 23 | 0.5393, 69.55%, ep. 42 |
| 4 | 0.5361, 70.37%, ep. 62 | 0.5333, 71.43%, ep. 23 | 0.5431, 69.96%, ep. 36 |
| 5 | 0.5444, 69.49%, ep. 91 | 0.5482, 70.84%, ep. 54 | 0.5491, 68.84%, ep. 62 |
| 6 | 0.5527, 68.84%, ep. 59 | 0.5532, 71.96%, ep. 50 | 0.5452, 69.78%, ep. 37 |
| 7 | 0.5493, 70.08%, ep. 48 | 0.5405, 71.08%, ep. 38 | 0.5440, 69.25%, ep. 30 |
| 8a | 0.5460, 70.55%, ep. 62 | 0.5498, 70.02%, ep. 84 | 0.5939, 67.25%, ep. 18 |
| 8b | 0.5460, 69.25%, ep. 46 | 0.5439, 70.49%, ep. 58 | 0.5425, 69.31%, ep. 35 |

## Fourth-quarter matchups

We shifted the away rotation forward by six minutes, wrapping within the fourth quarter. Player minutes, teammate lineups, the other quarters and overtime stayed fixed. This reassigned 5.79% of all opponent-pair seconds on average. The same validation games were rescored using the original outcome labels. This tests prediction sensitivity to which opponents shared the floor. It cannot estimate what the score would have been under a different rotation.

The comparison covers the control, the leading challengers, and the completed head-width and skip interventions (2, 8a and 8b). Probability and accuracy changes use percentage points. The absolute probability change shows how far a typical prediction moved, averaged over games.

| ID | Shifted log loss | Shifted accuracy | Loss change [95% CI] | Accuracy change, pp [95% CI] | Mean home win probability change, pp | Mean absolute change, pp | Winner flipped |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.6290 | 64.94% | +0.0782 [+0.0673, +0.0894] | -4.72 [-5.53, -3.95] | -1.09 | 6.08 | 7.51% |
| 4 | 0.6175 | 66.22% | +0.0800 [+0.0691, +0.0920] | -4.37 [-5.14, -3.60] | -1.15 | 6.48 | 7.04% |
| 3 | 0.6177 | 66.06% | +0.0780 [+0.0676, +0.0892] | -4.25 [-5.07, -3.50] | -0.99 | 6.28 | 7.27% |
| 2 | 0.6222 | 65.55% | +0.0822 [+0.0719, +0.0938] | -4.86 [-5.70, -4.08] | -1.01 | 6.64 | 8.11% |
| 8a | 0.6107 | 66.73% | +0.0474 [+0.0383, +0.0571] | -2.55 [-3.19, -1.95] | -0.53 | 4.68 | 4.82% |
| 8b | 0.6262 | 65.22% | +0.0821 [+0.0703, +0.0946] | -4.47 [-5.28, -3.70] | -0.82 | 6.60 | 7.52% |

## Where attention heads agree

On the observed rotations, we measured how often two different heads assigned their highest attention weight to the same player. We included both teams, required at least two eligible players per query and kept self-attention when eligible. Each pair of distinct heads received equal weight within a fit. Heads can use overlapping features even when they select different players.

| ID | Teammate heads agree | Opponent heads agree |
|:---|---:|---:|
| 0 | 26.44% | 25.95% |
| 4 | 21.54% | 25.46% |
| 3 | 29.20% | 20.56% |
| 2 | 21.42% | 23.75% |
| 8a | 24.47% | 29.02% |
| 8b | 18.54% | 26.56% |

The query projection gives a second measure of overlap. For each head pair we compare the directions in the learned player representation that their query weights use. Zero means orthogonal subspaces and one means both heads span the same subspace. The geometric reference is the expected overlap of random independent subspaces with the same ranks and player width. The measured directions are mixtures of the original player statistics learned by the encoder.

| ID | Teammate query overlap | Random reference | Opponent query overlap | Random reference |
|:---|---:|---:|---:|---:|
| 0 | 0.277 | 0.250 | 0.257 | 0.250 |
| 4 | 0.278 | 0.250 | 0.257 | 0.250 |
| 3 | 0.156 | 0.125 | 0.139 | 0.125 |
| 2 | 0.516 | 0.500 | 0.502 | 0.500 |
| 8a | 0.271 | 0.250 | 0.256 | 0.250 |
| 8b | 0.280 | 0.250 | 0.252 | 0.250 |

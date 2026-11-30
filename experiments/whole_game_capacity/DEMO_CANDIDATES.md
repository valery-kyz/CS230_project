# Strong candidates on the project demo splits

The six challengers comprise the top five rivals by validation accuracy or by lowest validation log loss in the earlier nine-season capacity study. This extends the previous matched comparison of the nonlinear encoder. The five additional candidates were chosen before their demo-split fits. Each was fitted on the original demo assignments for seeds 42, 43 and 44, with the same frozen ridge, observed rotation inputs and checkpoint selection by validation log loss. Rows follow the original shortlist order after the demo. [Earlier study](RESULTS.md)

## How the random splits differ

| Per seed | Earlier capacity study | Project demo |
|:---|:---|:---|
| Games eligible for random assignment | All nine seasons, 2017–18 to 2025–26 | Only 2023–24 through 2025–26. The six older seasons enter training. |
| Train / validation / test | 8,017 / 1,701 / 1,721 | 10,267 / 582 / 590. Training includes 2,745 recent and 7,522 older games. |
| Player profiles | Preceding regular season only | Preceding regular season where available, with the current season’s final profile for that phase as a fallback |
| Preprocessing fit | Distinct profiles represented in the 8,017 training games | Distinct profiles represented in the 2,745 recent training games |

The unit of random assignment is a whole game in both studies. Each seed has disjoint training, validation and test games. A game can change partitions across seeds. On seed 42, 73 of the demo's 590 test games also belonged to the earlier study's test set. The change in accuracy between studies can reflect the training sample, the games evaluated and the profile policy.

## Validation results

| ID | Model | Accuracy | Log loss | Accuracy change, pp [95% CI] | Log-loss change [95% CI] |
|:---|:---|---:|---:|---:|---:|
| 0 | Demo · 32-wide players, 4 × 8 heads | 73.94% | 0.4914 | — | — |
| 4 | Nonlinear player encoder · 507 → 64 → 32 | 73.08% | 0.4985 | -0.86 [-2.30, +0.51] | +0.0071 [-0.0052, +0.0193] |
| 3 | 64-wide players · 8 × 8 heads | 72.62% | 0.4907 | -1.32 [-2.61, +0.01] | -0.0008 [-0.0122, +0.0100] |
| 2 | 32-wide players · 4 × 16 heads | 73.08% | 0.4977 | -0.86 [-2.20, +0.50] | +0.0063 [-0.0052, +0.0175] |
| 8b | Remove opponent attention skip | 72.68% | 0.4967 | -1.26 [-2.56, +0.00] | +0.0053 [-0.0052, +0.0149] |
| 7 | LeakyReLU in the scorer · slope 0.01 | 74.28% | 0.4906 | +0.34 [-0.94, +1.67] | -0.0008 [-0.0124, +0.0106] |
| 6 | Deeper block MLP · two 40-unit hidden layers | 74.51% | 0.4839 | +0.57 [-0.86, +1.98] | -0.0075 [-0.0183, +0.0035] |

## Test results

| ID | Model | Accuracy | Log loss | Accuracy change, pp [95% CI] | Log-loss change [95% CI] |
|:---|:---|---:|---:|---:|---:|
| 0 | Demo · 32-wide players, 4 × 8 heads | 72.99% | 0.5136 | — | — |
| 4 | Nonlinear player encoder · 507 → 64 → 32 | 72.20% | 0.5210 | -0.79 [-2.16, +0.58] | +0.0073 [-0.0056, +0.0200] |
| 3 | 64-wide players · 8 × 8 heads | 72.43% | 0.5146 | -0.56 [-1.91, +0.77] | +0.0010 [-0.0118, +0.0143] |
| 2 | 32-wide players · 4 × 16 heads | 72.82% | 0.5196 | -0.17 [-1.53, +1.24] | +0.0060 [-0.0062, +0.0179] |
| 8b | Remove opponent attention skip | 71.58% | 0.5157 | -1.41 [-2.74, -0.06] | +0.0021 [-0.0089, +0.0130] |
| 7 | LeakyReLU in the scorer · slope 0.01 | 72.71% | 0.5150 | -0.28 [-1.65, +1.07] | +0.0014 [-0.0109, +0.0137] |
| 6 | Deeper block MLP · two 40-unit hidden layers | 71.30% | 0.5238 | -1.69 [-3.19, -0.28] | +0.0102 [-0.0018, +0.0229] |

## Test accuracy by seed

| ID | Model | Seed 42 | Seed 43 | Seed 44 |
|:---|:---|---:|---:|---:|
| 0 | Demo · 32-wide players, 4 × 8 heads | 72.37% | 72.71% | 73.90% |
| 4 | Nonlinear player encoder · 507 → 64 → 32 | 71.53% | 71.53% | 73.56% |
| 3 | 64-wide players · 8 × 8 heads | 72.54% | 70.85% | 73.90% |
| 2 | 32-wide players · 4 × 16 heads | 71.53% | 72.88% | 74.07% |
| 8b | Remove opponent attention skip | 71.86% | 70.51% | 72.37% |
| 7 | LeakyReLU in the scorer · slope 0.01 | 72.03% | 72.54% | 73.56% |
| 6 | Deeper block MLP · two 40-unit hidden layers | 71.02% | 70.00% | 72.88% |

Each seed receives equal weight. Changes are candidate minus demo. Positive accuracy change and negative log-loss change favor the candidate. The 95% intervals use 4,000 paired bootstrap draws from unique game IDs in each partition, sharing a game’s draw wherever it recurs across seeds. They describe individual model comparisons at the fitted checkpoints. Examining six challengers increases the chance of observing a favorable result from sampling variation.

The models share one historical benchmark. Of its 1,521 distinct test games, 581 appeared in at least one validation set used during the earlier architecture search. Both that reuse and the repeated benchmark comparisons matter when interpreting small gains.

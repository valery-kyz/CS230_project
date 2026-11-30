# Model comparison on three additional random game splits

Before fitting, we chose the equal-weight average of the wider-head and LeakyReLU models’ home-win probabilities as the primary challenger to the original demo architecture. Each blend pairs predictions for the same seed and game. The other models are exploratory comparisons.

Each seed (45, 46, 47) determines the game assignment, the ridge cross-validation folds and the neural initialization. Every model was retrained. Each split has 10,267 training, 582 validation and 590 test games. Games from 2023–24 through 2025–26 were shuffled. The six older seasons stayed in training. Player profiles, observed minutes and overlap, and checkpoint selection by validation log loss follow the project demo protocol.

Across these splits, the primary blend’s mean test accuracy change versus the demo was **+0.79 [-0.46, +2.04] percentage points**. Its test log-loss change was **-0.0075 [-0.0155, +0.0002]**. Brackets give paired 95% intervals.

| Model | Validation accuracy | Validation log loss | Test accuracy | Test log loss | Test accuracy change, pp [95% CI] | Test log-loss change [95% CI] |
|:---|---:|---:|---:|---:|---:|---:|
| Current demo | 74.17% | 0.4777 | 71.69% | 0.5155 | — | — |
| Wider heads + LeakyReLU, 50/50 blend | 74.86% | 0.4682 | 72.49% | 0.5081 | +0.79 [-0.46, +2.04] | -0.0075 [-0.0155, +0.0002] |
| Deeper MLP + LeakyReLU, 50/50 blend | 74.63% | 0.4730 | 72.60% | 0.5091 | +0.90 [-0.29, +2.13] | -0.0065 [-0.0153, +0.0020] |
| Four 16-channel heads | 74.40% | 0.4768 | 71.86% | 0.5164 | +0.17 [-1.00, +1.42] | +0.0009 [-0.0083, +0.0098] |
| LeakyReLU scorer | 74.00% | 0.4729 | 71.53% | 0.5152 | -0.17 [-1.57, +1.25] | -0.0003 [-0.0111, +0.0104] |
| Two 40-unit hidden layers per block | 74.63% | 0.4867 | 71.36% | 0.5178 | -0.34 [-1.72, +1.01] | +0.0022 [-0.0084, +0.0124] |
| 64-wide player vectors, eight 8-channel heads | 74.28% | 0.4724 | 71.69% | 0.5204 | +0.00 [-1.24, +1.21] | +0.0049 [-0.0056, +0.0145] |
| Wider heads + LeakyReLU, jointly trained | 74.63% | 0.4766 | 71.58% | 0.5157 | -0.11 [-1.37, +1.14] | +0.0001 [-0.0100, +0.0105] |

Previously, on seeds 42–44, the demo scored 72.99% test accuracy and 0.5136 log loss. The primary blend scored 73.22% and 0.5113, a +0.23 percentage-point accuracy change (paired 95% interval −1.02 to +1.54). The deeper-MLP blend scored 72.66% and 0.5121. [Earlier matched results](DEMO_COMBINATIONS.md)

## Test results by seed

Each cell gives winner accuracy and log loss.

| Model | Seed 45 | Seed 46 | Seed 47 |
|:---|---:|---:|---:|
| Current demo | 71.69%, 0.5283 | 72.20%, 0.5003 | 71.19%, 0.5180 |
| Wider heads + LeakyReLU, 50/50 blend | 72.20%, 0.5203 | 73.05%, 0.5030 | 72.20%, 0.5010 |
| Deeper MLP + LeakyReLU, 50/50 blend | 72.71%, 0.5243 | 73.39%, 0.4864 | 71.69%, 0.5166 |
| Four 16-channel heads | 71.69%, 0.5213 | 71.19%, 0.5249 | 72.71%, 0.5030 |
| LeakyReLU scorer | 70.17%, 0.5404 | 73.56%, 0.4889 | 70.85%, 0.5165 |
| Two 40-unit hidden layers per block | 72.03%, 0.5267 | 72.37%, 0.4957 | 69.66%, 0.5308 |
| 64-wide player vectors, eight 8-channel heads | 71.36%, 0.5346 | 72.54%, 0.4877 | 71.19%, 0.5389 |
| Wider heads + LeakyReLU, jointly trained | 71.69%, 0.5335 | 72.20%, 0.4885 | 70.85%, 0.5251 |

## Previously evaluated games

The 1,770 test predictions cover 1,525 distinct games. Of these, 592 appeared in the original demo test sets. These are new random assignments of the same historical cohort.

Removing every game that appeared in the earlier strict-study validation sets or the original demo validation or test sets leaves 307 distinct games and 347 test predictions (105, 131, 111 by seed).

On this smaller subset the demo scored 73.71% accuracy and 0.5022 log loss. The primary blend scored 75.27% and 0.4952. The paired accuracy change was +1.56 [-0.81, +4.04] percentage points and the log-loss change was -0.0070 [-0.0258, +0.0098]. This subset is descriptive. Its games can have appeared in earlier training sets.

Means weight each seed equally. Intervals use 4,000 paired bootstrap draws of unique game IDs, resampling a game together wherever it recurs across seeds. The intervals are pointwise and conditional on the fitted models. Performance on a new season remains an open question.

# Jointly trained changes and 50/50 prediction blends

Each experiment combines a scorer using LeakyReLU (slope 0.01) with one other change. The first widens four attention heads from 8 to 16 channels within a 32-dimensional player representation. The second replaces the 64-unit hidden layer in each attention block’s MLP with two 40-unit layers. Both retain the frozen ridge and both attention skip connections.

The joint models fit both changes together. Each 50/50 blend averages the two separately trained models’ home-win probabilities for the same game and seed. All models use the original demo splits and the same observed rotations. Checkpoints were selected by validation log loss. [Individual architectures on these splits](DEMO_CANDIDATES.md)

| Model | Validation accuracy | Validation log loss | Test accuracy | Test log loss |
|:---|---:|---:|---:|---:|
| Current demo | 73.94% | 0.4914 | 72.99% | 0.5136 |
| Four 16-channel heads | 73.08% | 0.4977 | 72.82% | 0.5196 |
| Two 40-unit hidden layers per block | 74.51% | 0.4839 | 71.30% | 0.5238 |
| LeakyReLU scorer | 74.28% | 0.4906 | 72.71% | 0.5150 |
| Wider heads + LeakyReLU, 50/50 blend | 75.09% | 0.4878 | 73.22% | 0.5113 |
| Wider heads + LeakyReLU, jointly trained | 73.37% | 0.4916 | 72.43% | 0.5215 |
| Deeper MLP + LeakyReLU, 50/50 blend | 74.23% | 0.4805 | 72.66% | 0.5121 |
| Deeper MLP + LeakyReLU, jointly trained | 73.48% | 0.5077 | 71.58% | 0.5347 |

## Paired test comparisons

Each row subtracts the comparison model’s score from the first model’s score. Positive accuracy changes and negative log-loss changes favor the first model.

| Model | Comparison | Accuracy change, pp [95% CI] | Log-loss change [95% CI] |
|:---|:---|---:|---:|
| Wider heads + LeakyReLU, jointly trained | Current demo | -0.56 [-2.01, +0.87] | +0.0079 [-0.0069, +0.0232] |
| Wider heads + LeakyReLU, jointly trained | Four 16-channel heads | -0.40 [-1.78, +0.98] | +0.0019 [-0.0099, +0.0143] |
| Wider heads + LeakyReLU, jointly trained | LeakyReLU scorer | -0.28 [-1.63, +1.07] | +0.0065 [-0.0060, +0.0193] |
| Wider heads + LeakyReLU, jointly trained | Wider heads + LeakyReLU, 50/50 blend | -0.79 [-2.12, +0.51] | +0.0102 [-0.0005, +0.0215] |
| Wider heads + LeakyReLU, 50/50 blend | Current demo | +0.23 [-1.02, +1.54] | -0.0023 [-0.0133, +0.0085] |
| Deeper MLP + LeakyReLU, jointly trained | Current demo | -1.41 [-2.98, +0.12] | +0.0211 [+0.0077, +0.0350] |
| Deeper MLP + LeakyReLU, jointly trained | Two 40-unit hidden layers per block | +0.28 [-1.31, +1.88] | +0.0109 [-0.0032, +0.0244] |
| Deeper MLP + LeakyReLU, jointly trained | LeakyReLU scorer | -1.13 [-2.67, +0.40] | +0.0197 [+0.0069, +0.0326] |
| Deeper MLP + LeakyReLU, jointly trained | Deeper MLP + LeakyReLU, 50/50 blend | -1.07 [-2.61, +0.45] | +0.0227 [+0.0106, +0.0345] |
| Deeper MLP + LeakyReLU, 50/50 blend | Current demo | -0.34 [-1.66, +0.98] | -0.0016 [-0.0124, +0.0093] |

## Interaction in log loss

The interaction is joint loss − first single loss − second single loss + demo loss. Zero means the two changes have additive effects on this scale. A negative value means the joint model’s loss is lower than the two individual changes would predict. A model can show a favorable interaction and still have higher loss than the demo.

| Joint model | Validation interaction [95% CI] | Test interaction [95% CI] |
|:---|---:|---:|
| Wider heads + LeakyReLU, jointly trained | -0.0054 [-0.0192, +0.0090] | +0.0005 [-0.0156, +0.0167] |
| Deeper MLP + LeakyReLU, jointly trained | +0.0246 [+0.0085, +0.0412] | +0.0095 [-0.0091, +0.0275] |

## Test results by seed

Each cell gives winner accuracy and win log loss. Each seed has 590 test games.

| Model | Seed 42 | Seed 43 | Seed 44 |
|:---|---:|---:|---:|
| Current demo | 72.37%, 0.5255 | 72.71%, 0.5174 | 73.90%, 0.4980 |
| Four 16-channel heads | 71.53%, 0.5414 | 72.88%, 0.5080 | 74.07%, 0.5093 |
| Two 40-unit hidden layers per block | 71.02%, 0.5432 | 70.00%, 0.5275 | 72.88%, 0.5008 |
| LeakyReLU scorer | 72.03%, 0.5285 | 72.54%, 0.5112 | 73.56%, 0.5054 |
| Wider heads + LeakyReLU, 50/50 blend | 72.03%, 0.5298 | 73.39%, 0.5026 | 74.24%, 0.5013 |
| Wider heads + LeakyReLU, jointly trained | 70.68%, 0.5328 | 73.39%, 0.5150 | 73.22%, 0.5167 |
| Deeper MLP + LeakyReLU, 50/50 blend | 71.53%, 0.5276 | 72.54%, 0.5111 | 73.90%, 0.4975 |
| Deeper MLP + LeakyReLU, jointly trained | 73.22%, 0.5275 | 69.15%, 0.5754 | 72.37%, 0.5013 |

The reported averages give the three fits equal weight. The intervals use 4,000 paired bootstrap draws by game ID within each partition. Each sampled game receives the same draw wherever it recurs across seeds. Intervals are pointwise and conditional on the fitted models. The demo test games have been used in previous architecture comparisons, and the blends’ validation results motivated these joint fits. A fresh set of games would provide an independent check on any apparent gain.

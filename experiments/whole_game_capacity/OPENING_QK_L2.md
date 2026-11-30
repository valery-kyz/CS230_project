# L2 penalties on teammate attention

On the 2026-27 opening, the original model’s largest teammate weight averaged **98.75%** without a penalty, **96.95%** with L2 on its query/key projection parameters, and **92.92%** or **41.98%** with direct probability penalty coefficients 0.01 or 0.05.

The two architectures use four teammate attention heads. The original has linear query and key projections. The second model adds a hidden layer to the query and applies tanh at the output of both projections. Both add log shared-court-time share to the scaled dot product before masking and applying softmax. The analysis uses actual player minutes and observed court overlap from completed games.

The kernel penalty adds 0.0001 times the sum of squared teammate query and key kernel parameters to training loss. For the two-layer query this includes both query kernels. The probability penalty adds its coefficient times the mean sum of squared teammate weights after softmax and before dropout. The mean covers heads and active players on both teams with two or more eligible keys. With K eligible players, the row term is 1/K for a uniform distribution and 1 when all weight goes to one player. Each run uses seed 42, Adam at 0.001, batch size 64, 25% scorer dropout, the same chronological ridge offsets and the same games. Checkpoint selection and the reported log losses use predictive binary cross-entropy. These season openings have appeared in previous experiments. The 0.01 original-model probability penalty was added after examining the 0.05 result.

## Winner prediction

Historical means give the three earlier openings equal weight. Each season cell gives correct picks, accuracy and log loss.

| Architecture | Penalty | Earlier mean best validation loss | Earlier opening accuracy / loss | 2023-24 | 2024-25 | 2025-26 | 2026-27 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original ridge + co-play | None | 0.5607 | 71.19% / 0.5418 | 198/287 (68.99%) / 0.5563 | 206/287 (71.78%) / 0.5391 | 206/283 (72.79%) / 0.5300 | 185/286 (64.69%) / 0.5830 |
| Original ridge + co-play | Q/K kernel L2 | 0.5521 | 69.79% / 0.5396 | 199/287 (69.34%) / 0.5481 | 196/287 (68.29%) / 0.5572 | 203/283 (71.73%) / 0.5133 | 189/286 (66.08%) / 0.5975 |
| Original ridge + co-play | Probability L2 (0.01) | 0.5642 | 70.25% / 0.5556 | 199/287 (69.34%) / 0.5552 | 202/287 (70.38%) / 0.5759 | 201/283 (71.02%) / 0.5359 | 189/286 (66.08%) / 0.5769 |
| Original ridge + co-play | Probability L2 (0.05) | 0.5718 | 70.82% / 0.5606 | 202/287 (70.38%) / 0.5580 | 207/287 (72.13%) / 0.5522 | 198/283 (69.96%) / 0.5716 | 183/286 (63.99%) / 0.6928 |
| Two-layer query + tanh | None | 0.5780 | 70.81% / 0.5584 | 207/287 (72.13%) / 0.5577 | 210/287 (73.17%) / 0.5359 | 190/283 (67.14%) / 0.5814 | 197/286 (68.88%) / 0.5925 |
| Two-layer query + tanh | Q/K kernel L2 | 0.5737 | 70.35% / 0.5517 | 204/287 (71.08%) / 0.5513 | 206/287 (71.78%) / 0.5330 | 193/283 (68.20%) / 0.5708 | 189/286 (66.08%) / 0.6012 |
| Two-layer query + tanh | Probability L2 (0.05) | 0.5772 | 71.74% / 0.5524 | 208/287 (72.47%) / 0.5355 | 215/287 (74.91%) / 0.5184 | 192/283 (67.84%) / 0.6032 | 191/286 (66.78%) / 0.6043 |

On the latest opening, the original model gave its incorrect pick over 90% probability on 3 games without a penalty, 3 with the kernel penalty, 1 with the 0.01 probability penalty and 18 with the 0.05 probability penalty. Each such game contributes more than 2.30 to the sum of game log losses.

## Teammate attention concentration

Each cell gives **mean largest weight / percentage of rows above 99% / mean normalized entropy**. Rows include each active player in each of four heads, across both teams, with at least two eligible keys. Entropy ranges from 0 for weight on a single player to 1 for equal weight across eligible players. Calculations use the pre-dropout inference weights.

| Architecture | Penalty | Earlier equal-season mean | 2023-24 | 2024-25 | 2025-26 | 2026-27 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original ridge + co-play | None | 94.65% / 81.54% / 0.065 | 91.40% / 74.86% / 0.104 | 96.17% / 84.27% / 0.046 | 96.38% / 85.48% / 0.044 | 98.75% / 93.71% / 0.014 |
| Original ridge + co-play | Q/K kernel L2 | 92.89% / 80.11% / 0.087 | 92.08% / 79.94% / 0.098 | 89.83% / 74.76% / 0.123 | 96.76% / 85.63% / 0.039 | 96.95% / 87.52% / 0.038 |
| Original ridge + co-play | Probability L2 (0.01) | 91.21% / 73.30% / 0.107 | 87.98% / 61.28% / 0.144 | 90.78% / 75.12% / 0.112 | 94.88% / 83.49% / 0.063 | 92.92% / 79.67% / 0.087 |
| Original ridge + co-play | Probability L2 (0.05) | 44.06% / 0.87% / 0.700 | 44.56% / 1.27% / 0.693 | 40.83% / 0.45% / 0.739 | 46.80% / 0.89% / 0.667 | 41.98% / 0.40% / 0.724 |
| Two-layer query + tanh | None | 32.70% / 0.00% / 0.824 | 31.63% / 0.00% / 0.834 | 34.04% / 0.00% / 0.815 | 32.43% / 0.00% / 0.824 | 32.13% / 0.00% / 0.824 |
| Two-layer query + tanh | Q/K kernel L2 | 29.68% / 0.00% / 0.853 | 28.48% / 0.00% / 0.870 | 30.57% / 0.00% / 0.845 | 29.99% / 0.00% / 0.844 | 32.04% / 0.00% / 0.822 |
| Two-layer query + tanh | Probability L2 (0.05) | 27.82% / 0.00% / 0.879 | 27.36% / 0.00% / 0.888 | 27.37% / 0.00% / 0.885 | 28.72% / 0.00% / 0.864 | 29.07% / 0.00% / 0.858 |

## Where the 2026–27 scores concentrate

The score gap is the difference between the two largest combined scores on each of 25,492 player–head rows. The learned-only column recomputes softmax from the scaled query–key dot products. The overlap-only column uses the recorded shared-time shares. Both keep the same eligible players. The kernel norm is the square root of the sum of squared parameters across the teammate query and key kernels. The initial rows reconstruct each architecture at the training seed before the first update, with the same game inputs and frozen ridge.

| Architecture | Penalty | Q/K kernel norm | Median Q / K activation norms | Median score gap | 90th percentile gap | Full mean peak | Learned-only mean peak | Overlap-only mean peak |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original ridge + co-play | Initial weights | 8.03 | 3.26 / 3.28 | 0.54 | 2.11 | 44.95% | 41.85% | 20.00% |
| Original ridge + co-play | None | 8.67 | 35.37 / 33.91 | 139.55 | 744.82 | 98.75% | 98.77% | 20.00% |
| Original ridge + co-play | Q/K kernel L2 | 6.60 | 26.57 / 25.61 | 69.26 | 352.66 | 96.95% | 96.97% | 20.00% |
| Original ridge + co-play | Probability L2 (0.01) | 7.71 | 16.95 / 14.48 | 23.23 | 125.57 | 92.92% | 92.89% | 20.00% |
| Original ridge + co-play | Probability L2 (0.05) | 5.91 | 3.35 / 3.21 | 0.50 | 1.82 | 41.98% | 39.37% | 20.00% |
| Two-layer query + tanh | Initial weights | 9.84 | 1.51 / 1.92 | 0.21 | 0.62 | 24.18% | 17.29% | 20.00% |
| Two-layer query + tanh | None | 10.05 | 2.53 / 2.58 | 0.33 | 0.94 | 32.13% | 27.27% | 20.00% |
| Two-layer query + tanh | Q/K kernel L2 | 7.00 | 2.35 / 2.50 | 0.30 | 0.97 | 32.04% | 26.98% | 20.00% |
| Two-layer query + tanh | Probability L2 (0.05) | 9.72 | 2.44 / 2.56 | 0.28 | 0.82 | 29.07% | 24.25% | 20.00% |

On the latest opening the mean squared row norm, the directly penalized quantity, changed from 0.983 to 0.295 for the original architecture and from 0.209 to 0.188 for the query model when adding the probability penalty.

Swapping the original model’s trained layers back to their seed-42 initial weights isolates how each layer affects the attention calculation with fixed game inputs. The mean peak was 44.95% with both layers at initialization, 95.43% with the trained player-feature projection and initial Q/K, 51.06% with the initial player projection and trained Q/K, and 98.75% with both trained. These swaps describe the fitted checkpoint and its original initialization.

![Home teammate weights from the first game of the 2026-27 opening](artifacts/opening_forward_ridge/2026-27/teammate-attention-l2.png)

The fixed example uses the first home roster in the opening. Gray marks pairs that shared no court time. Rows distribute weight across eligible columns, including self. Head numbers follow each checkpoint’s native order and individual heads may take on different roles after retraining.

The rows and columns, in order, are John Collins, Kevin Huerter, Duncan Robinson, Javonte Green, Paul Reed, Isaiah Joe, Cade Cunningham, Jalen Duren, Ausar Thompson, Ronald Holland II, Daniss Jenkins.

## Paired differences from the unpenalized architecture

Positive accuracy change and negative log-loss change favor the penalty. The 95% intervals use 4,000 paired bootstrap samples of games within openings, with the fitted checkpoints held fixed.

| Architecture | Penalty | Openings | Accuracy change, percentage points (95% interval) | Log-loss change (95% interval) |
| --- | --- | --- | ---: | ---: |
| Original ridge + co-play | Q/K kernel L2 | Earlier three | -1.40 (-3.39, +0.70) | -0.0022 (-0.0189, +0.0135) |
| Original ridge + co-play | Q/K kernel L2 | 2026-27 | +1.40 (-2.80, +5.59) | +0.0145 (-0.0217, +0.0534) |
| Original ridge + co-play | Probability L2 (0.01) | Earlier three | -0.94 (-3.17, +1.40) | +0.0138 (-0.0078, +0.0351) |
| Original ridge + co-play | Probability L2 (0.01) | 2026-27 | +1.40 (-2.80, +5.59) | -0.0060 (-0.0406, +0.0285) |
| Original ridge + co-play | Probability L2 (0.05) | Earlier three | -0.36 (-2.47, +1.97) | +0.0188 (-0.0080, +0.0471) |
| Original ridge + co-play | Probability L2 (0.05) | 2026-27 | -0.70 (-5.59, +4.20) | +0.1098 (+0.0431, +0.1803) |
| Two-layer query + tanh | Q/K kernel L2 | Earlier three | -0.46 (-2.90, +1.77) | -0.0066 (-0.0226, +0.0095) |
| Two-layer query + tanh | Q/K kernel L2 | 2026-27 | -2.80 (-6.65, +1.05) | +0.0087 (-0.0291, +0.0452) |
| Two-layer query + tanh | Probability L2 (0.05) | Earlier three | +0.93 (-1.63, +3.39) | -0.0060 (-0.0252, +0.0136) |
| Two-layer query + tanh | Probability L2 (0.05) | 2026-27 | -2.10 (-5.94, +1.75) | +0.0117 (-0.0265, +0.0490) |

## Reproduction

Use the prepared data and unpenalized fits from the [chronological ridge comparison](OPENING_FORWARD_RIDGE.md#reproduction).

```sh
export PYTHONPATH=project_demo TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for season in 2023-24 2024-25 2025-26 2026-27; do
  for model in original tanh_q; do
    .venv/bin/python -m experiments.whole_game_capacity.opening_forward_fit --season "$season" --policy forward --model "$model" --teammate-qk-l2 0.0001
    .venv/bin/python -m experiments.whole_game_capacity.opening_forward_fit --season "$season" --policy forward --model "$model" --teammate-row-l2 0.05
  done
  .venv/bin/python -m experiments.whole_game_capacity.opening_forward_fit --season "$season" --policy forward --model original --teammate-row-l2 0.01
done
.venv/bin/python -m experiments.whole_game_capacity.opening_qk_l2_report
```

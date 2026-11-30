# Standalone attention with wider heads and a LeakyReLU scorer

The primary candidate averages the home-win probabilities of two separately trained standalone models. One widens all four heads from 8 to 16 channels in both attention blocks. The other uses LeakyReLU with slope 0.01 in both hidden layers of the matchup scorer. Both retain 32-dimensional player vectors. The probability average and its weights were chosen before these standalone fits using the earlier [ridge experiments](NEW_SPLITS.md).

Each architecture uses the original game assignments, winner loss, and player profiles for seeds 42–44. Validation log loss selects each checkpoint. An additional two-model control averages the original standalone model with the same architecture independently trained on the same games. Its second training seed equals the split seed plus 100. The ridge hybrid is included for context.

| Model | Validation accuracy / log loss | Historical test accuracy / log loss | Later accuracy / log loss |
| --- | ---: | ---: | ---: |
| Original standalone attention | 73.48% / 0.4973 | 72.82% / 0.5221 | 66.32% / 0.5839 |
| Standard architecture, second initialization | 72.74% / 0.4959 | 72.66% / 0.5194 | 64.80% / 0.6030 |
| Four 16-channel heads | 73.08% / 0.4950 | 71.69% / 0.5133 | 65.15% / 0.6086 |
| LeakyReLU scorer | 72.74% / 0.5003 | 71.47% / 0.5284 | 65.50% / 0.6001 |
| Average of two standard models | 73.20% / 0.4852 | 73.05% / 0.5093 | 67.37% / 0.5756 |
| Average of wider heads and LeakyReLU scorer | 73.94% / 0.4886 | 71.47% / 0.5094 | 66.55% / 0.5833 |
| Original ridge + attention | 73.94% / 0.4914 | 72.99% / 0.5136 | 66.43% / 0.5794 |

## Paired changes for the primary ensemble

| Games | Comparison | Accuracy change in pp [95% interval] | Log-loss change [95% interval] |
| --- | --- | ---: | ---: |
| Historical test | Original standalone attention | -1.36 [-2.89, +0.06] | -0.0127 [-0.0237, -0.0020] |
| Historical test | Average of two standard models | -1.58 [-2.98, -0.17] | +0.0001 [-0.0093, +0.0090] |
| Later season | Original standalone attention | +0.23 [-2.57, +2.91] | -0.0006 [-0.0205, +0.0182] |
| Later season | Average of two standard models | -0.82 [-3.73, +1.98] | +0.0077 [-0.0105, +0.0249] |

## Two standard models versus one

Historical test log loss changed by -0.0128 (95% interval -0.0196 to -0.0060) and winner accuracy by +0.23 percentage points (-0.84 to +1.32).

Later-season log loss changed by -0.0083 (95% interval -0.0221 to +0.0041) and winner accuracy by +1.05 percentage points (-0.93 to +3.03).


Each split uses 582 validation and 590 historical test games. The three test splits contain 1,521 distinct games. Each later-season fit scores the same 286 regular-season games played October 20–November 28, 2026. All sets use observed game rotations. The later panel uses prior-season player profiles and each fit’s frozen preprocessor. Both test panels have been used for earlier experiments. The 95% intervals use 4,000 game-level paired bootstrap draws, keeping repeated predictions for each game together and holding fitted checkpoints fixed. [Metrics by seed and paired winner counts](standalone.json)

A secondary comparison averaged the probabilities from two ordinary models trained on identical inputs with batch sizes 64 and 128. [Batch-size comparison and checkpoint hashes](standalone_batch_blend.json)

## Reproduce

Run from the repository root with the original demo checkpoints and game data.

```sh
export PYTHONPATH=project_demo TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for seed in 42 43 44; do
  export TF_NUM_INTRAOP_THREADS=4
  if [ "$seed" = 44 ]; then export TF_NUM_INTRAOP_THREADS=3; fi
  for variant in 2 7 0; do
    .venv/bin/python -m experiments.whole_game_capacity.standalone_fit --seed "$seed" --variant "$variant"
  done
done
TF_NUM_INTRAOP_THREADS=4 .venv/bin/python -m experiments.whole_game_capacity.standalone_report
.venv/bin/python -m experiments.whole_game_capacity.standalone_export
```

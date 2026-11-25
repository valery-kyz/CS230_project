# Stint attention regression in Keras

This separate experiment predicts the **home minus away points scored during a
stint**. It uses Keras with the TensorFlow backend and the existing prepared
dataset at `project/data/processed/stints_6seasons_unfiltered_features_v2/`. Negative margins,
zero-point ties, short stints, and garbage time remain in the data. The label is
the archive's `margin`, checked against the audit's `home_points - away_points`;
legacy win/tie/loss labels are ignored.

Existing player preprocessing is reused without fitting it again. Preparation is
unnecessary when the prepared dataset exists. The loader requires the `all`
stint policy and rejects invalid or misaligned records instead of dropping them.
This experiment has its own model, training, loss, configuration, dependencies,
tests, and outputs; existing project models and earlier experiments are separate.

## Architecture

The default network has **51,713 trainable parameters**:

```text
Home players (5 × 507)                  Away players (5 × 507)
          │                                      │
          └── shared player encoder: 507 → 64 → 32 ┘
                         ReLU after each Dense
          │                                      │
          └── shared teammate self-attention ────┘
          │                                      │
          └── shared opponent cross-attention ────┘
          │                                      │
          └── shared linear player score: 32 → 1 ─┘
          │                                      │
      sum of home scores − sum of away scores + learned home bias
                              │
                     predicted point difference
```

Each attention block has four heads, residual connections, layer normalization,
and a `32 → 64 → 32` feed-forward network. Default dropout is `0.1`. Both
cross-attention directions read the same states from self-attention. There are
no positional encodings, so reordering players within either lineup leaves the
prediction unchanged during inference.

The home bias is one trainable scalar initialized to zero. Swapping lineups
negates the lineup contribution: `prediction(H,A) + prediction(A,H) = 2 × bias`
during inference. The final output is an unrestricted point difference. The
saved inference network takes only `home` and `away` tensors of shape
`(batch, 5, 507)`; score, clock, duration, and starter metadata affect the training
loss rather than the prediction inputs.

`--use-context` adds the `StartingContext` layer after the lineup readout and
before the home bias. Its three coefficients start at zero, giving **51,716**
parameters in total. For lineup contribution `delta`, starting home score margin
`m = margin / 20`, and elapsed game time `t = minutes / 48`, it computes:

```text
delta + a*m + b*m*t + c*delta*t
```

This variant also needs a `context` tensor of shape `(batch, 2)` at prediction
time. Swapping teams requires negating the starting score margin while keeping
elapsed time fixed; the prediction-pair sum remains twice the home bias. Both
architectures predict without realized stint duration.

## Corrected feature dataset

The `profiles_v2` dataset corrects stale source descriptors for signed
`sp_work` ratings/pace and points per drive/touch, and applies the effective
field-goal percentage bound consistently. It refits clipping, imputation, and
normalization on the same unique training profiles. Raw source files and the
original prepared dataset remain available.

To create it once in a fresh destination:

```bash
python -m experiments.stints_attention_regression.rebuild_features \
  --data-dir project/data/processed/stints_6seasons_unfiltered \
  --output-dir project/data/processed/stints_6seasons_unfiltered_features_v2
```

The rebuild streams player tensors in bounded chunks. It preserves all 232,656
six-season stints, split assignments, audits, margins, durations, starting
context, and legacy outcome-label arrays. `rebuild_report.json` records source
hashes, changed preprocessing fields, and byte equality for copied fields.

## Loss and weighting

For duration `L` in seconds, combined starter count `S` from zero to ten, and
garbage-time indicator `G`, the sample weight is:

```text
weight = alpha ** max(0, 1 - L / 120) * beta ** (G * (1 - S / 10))
loss   = sum(weight * (prediction - margin) ** 2) / sum(weight)
```

`alpha` is `short_stint_weight`; `beta` is `garbage_time_weight`. Both must be in
`(0, 1]` and **default to `1`**, giving every stint equal weight. Smaller values
discount shorter stints and garbage-time stints with fewer starters. Both
discounts apply when the conditions overlap; no rows are removed.

The loss computes `G` from starting-state metadata. It requires period four,
at most two starters across the ten players, and an absolute starting score
margin at least:

| Time remaining in period four | Margin threshold |
|---|---:|
| More than 9 minutes | 25 |
| More than 6, up to 9 minutes | 20 |
| At most 6 minutes | 10 |

Overtime is not flagged. These thresholds and the 120-second short-stint scale
are configurable in `loss_config`. Weights depend on metadata; large prediction
errors still receive the quadratic MSE penalty.

Training minimizes weighted MSE. Checkpoint selection and early stopping use
**unweighted dev MSE** (`val_mse`), so changing weights does not change the
comparison metric. Reports include unweighted MSE, MAE, RMSE, and weighted MSE,
alongside a constant baseline equal to the training mean point difference.

## Run

Run from the repository root in an environment with this experiment's
dependencies:

```bash
python -m pip install -r experiments/stints_attention_regression/requirements.txt
python -m unittest discover -s experiments/stints_attention_regression/tests

python -m experiments.stints_attention_regression.train \
  --data-dir project/data/processed/stints_6seasons_unfiltered_features_v2 \
  --output-dir experiments/stints_attention_regression/outputs/run1
```

Training reads only train and dev. It checks game separation and strict
chronological date boundaries. Defaults in `config.json` are Adam with learning
rate `0.001`, batch size `256`, up to `100` epochs, patience `12`, minimum dev-MSE
improvement `0.0001`, seed `42`, and four TensorFlow threads. Use a fresh output
directory for each run. For example, enable both discounts with:

```bash
python -m experiments.stints_attention_regression.train \
  --data-dir project/data/processed/stints_6seasons_unfiltered_features_v2 \
  --output-dir experiments/stints_attention_regression/outputs/weighted_run \
  --short-stint-weight 0.8 --garbage-time-weight 0.8 --epochs 100
```

Each run writes `best.keras`, `config.json`, `history.csv`, `metrics.json`, and
`model_summary.txt`, plus a feature manifest describing the regression target
and a copy of `preprocessing.json`. `best.keras` contains the inference network and does not
require weighting metadata at prediction time. Add `--use-context` to train the
score/clock variant in a separate output directory:

```bash
python -m experiments.stints_attention_regression.train \
  --data-dir project/data/processed/stints_6seasons_unfiltered_features_v2 \
  --output-dir experiments/stints_attention_regression/outputs/run1_with_context \
  --use-context
```

### One-time shuffle of the whole dataset

The default training iterator reshuffles training rows each epoch. To shuffle
the **entire** dataset once instead, first create a fresh random stint split:

```bash
python -m experiments.stints_attention_regression.shuffle_once \
  --data-dir project/data/processed/stints_6seasons_unfiltered_features_v2 \
  --output-dir project/data/processed/stints_6seasons_shuffled_once_seed43 \
  --seed 43

python -m experiments.stints_attention_regression.train \
  --data-dir project/data/processed/stints_6seasons_shuffled_once_seed43 \
  --output-dir experiments/stints_attention_regression/outputs/shuffled_once/attention_with_context \
  --no-shuffle-each-epoch --use-context
```

This concatenates all source train/dev/test rows, applies one seeded NumPy
permutation, and takes consecutive slices with the original partition sizes.
It saves the permutation and each row's original assignment, retains every
stint, and refits normalization using unique player profiles in the new training
slice. The training iterator then preserves that saved order every epoch.
`shuffle_seed` can independently control per-epoch shuffling when enabled;
`seed` still controls model initialization and dropout.

The explicit `random_stint_once` policy allows games and dates to span
partitions, while requiring unique stint identities and disjoint source rows.
It measures performance on random held-out stints, so its scores have a different
interpretation from the chronological runs. The old datasets and results stay
available. The new test slice remains excluded from fitting and selection.

The matched reruns are saved under `outputs/shuffled_once_seed43/`. After both
finish, generate their comparison and learning curves with:

```bash
python -m experiments.stints_attention_regression.shuffle_report \
  --run-root experiments/stints_attention_regression/outputs/shuffled_once_seed43
```

The report uses the constant baseline measured on the new random partition.

Evaluate a saved network on an explicitly selected partition:

```bash
python -m experiments.stints_attention_regression.evaluate \
  --checkpoint experiments/stints_attention_regression/outputs/run1/best.keras \
  --data-dir project/data/processed/stints_6seasons_unfiltered_features_v2 --split dev
```

Use `--split test` only for an explicit final evaluation. Training and checkpoint
selection do not evaluate test performance.

## Optimization check and linear comparison

The memorization diagnostic fits 32 selected training examples with neutral
weights and zero dropout. It excludes repeated or reversed effective matchups
for this diagnostic only. A low training-subset error checks optimization; it
does not estimate validation performance or remove rows from the main dataset.

```bash
python -m experiments.stints_attention_regression.memorization \
  --data-dir project/data/processed/stints_6seasons_unfiltered_features_v2 \
  --output-dir experiments/stints_attention_regression/outputs/memorization_run1 \
  --examples 32 --max-steps 2000

python -m experiments.stints_attention_regression.linear_baseline \
  --data-dir project/data/processed/stints_6seasons_unfiltered_features_v2 \
  --output-dir experiments/stints_attention_regression/outputs/linear_run1
```

The ridge baseline compares mean home minus mean away player features, with and
without starting margin and its interaction with elapsed time. It selects the
regularization penalty by unweighted dev MSE and reads only train/dev.

The completed follow-up bundle uses directories `attention_players_only/`,
`attention_with_context/`, `linear/`, `memorization/`, and `feature_audit/` under
`outputs/followup_features_v2/`. Build its comparison after both neural fits and
the supporting checks finish:

```bash
python -m experiments.stints_attention_regression.followup_report \
  --root experiments/stints_attention_regression/outputs/followup_features_v2
```

This writes `comparison.csv`, `summary.json`, `comparison.png`,
`learning_curves.png`, and `memorization_curve.png`. It compares the constant,
original-feature attention reference, corrected ridge baselines, and both
corrected attention variants. Plots mark checkpoint epochs and show dev-MSE
reduction relative to the same constant baseline. The memorization curve is
explicitly a training-subset diagnostic. The report requires matching partition
counts and baseline MSE and does not read models, tensors, or test performance.
Single-seed neural comparisons do not measure variation across random seeds.

Generate comparison plots for the original, preserved sweep with:

```bash
python -m experiments.stints_attention_regression.report \
  --sweep-dir experiments/stints_attention_regression/outputs/six_seasons_sweep
```

The `report/` directory contains a ranked CSV, validation-MSE heatmap, and a
ranking plot with the constant baseline. `learning_curves.png` compares train/dev
unweighted MSE; `weighted_loss_curves.png` shows train/dev normalized weighted
MSE from `loss`/`val_loss`. Both mark the checkpoint selected by unweighted dev
MSE. Incomplete runs are excluded. A single-seed sweep compares these particular
fits; it does not measure variation across random seeds.

## Resumable weight sweep

The default sweep fits the nine combinations of `short_stint_weight` and
`garbage_time_weight` in `{1.0, 0.8, 0.5}`, using the base architecture, learning
rate, and seed `42`. Fits run sequentially in separate subprocesses. A plan-only
invocation records all configurations without starting training:

```bash
python -m experiments.stints_attention_regression.sweep \
  --data-dir project/data/processed/stints_6seasons_unfiltered_features_v2 \
  --output-dir experiments/stints_attention_regression/outputs/features_v2_sweep \
  --plan-only

python -m experiments.stints_attention_regression.sweep \
  --data-dir project/data/processed/stints_6seasons_unfiltered_features_v2 \
  --output-dir experiments/stints_attention_regression/outputs/features_v2_sweep \
  --resume
```

`sweep_plan.json` freezes the grid, configurations, training/dev input hashes,
and training source hashes. Each run has its own `configs/`, `logs/`, and `runs/`
paths. Completed matching runs are reused on resume; interrupted attempts are
preserved and retried in a fresh directory. A lock prevents concurrent runners
from using the same sweep directory.

`status.json`, `leaderboard.csv`, and `summary.json` track completed runs, their
train/dev regression metrics, and differences from the training-mean baseline.
Ranking uses **unweighted dev MSE**; when multiple seeds are requested, the final
configuration ranking averages matching seeds. A final configuration is selected
only after every planned run completes. No test partition is loaded or evaluated.

The CLI also accepts `--short-stint-weights`, `--garbage-time-weights`,
`--dropouts`, `--learning-rates`, and `--seeds` as lists, plus `--epochs` and
`--patience` overrides. Choose a fresh sweep directory when changing its plan.

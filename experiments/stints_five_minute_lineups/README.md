# Five-minute windows with every actual on-court lineup

This corrects the starting-lineup-only representation in
[`stints_five_minute_windows`](../stints_five_minute_windows/README.md).
Every five-minute window now includes **all actual 5-vs-5 stints inside it**,
including the players who enter after its starting clock. Each player remains
paired with the teammates and opponents actually present in that stint.

The same shared Keras model processes each matchup. Predictions are integrated:

```text
window prediction = sum(stint_overlap_seconds / 300 * matchup_prediction)
```

The matchup prediction represents a five-minute-equivalent margin. For example,
two minutes with lineup A and three minutes with lineup B contribute `2/5` and
`3/5` of their respective predictions. With one unchanged lineup, the result is
exactly the original model's prediction. Player vectors from different stints
are never averaged before the model processes their actual matchups.

For a batch, `home` and `away` have shape `(B, S, 5, 452)`, where `S` is the
number of source stints, with padding as necessary. `duration_weights` is
`(B, S)` and `context` is `(B, 2)`. Padding has zero weight and is not evaluated
by attention. Only the actual ten players for each positive-duration stint
enter its matchup model.

## What changed

- Every actual on-court player is represented, including appearances entirely
  between the one-minute window anchors.
- All positive-duration regulation stints are included: no duration, tie, or
  garbage-time cutoff. A 0.1-second appearance remains eligible.
- Self-attention and bidirectional opponent cross-attention operate within each
  actual 5-vs-5 matchup. Zero-duration padding is never passed to the inner model.
- Only the **window-start** score and clock enter the model. Intermediate and
  ending scores are labels or audit fields, never features.
- Player preprocessing is refitted on unique previous-season Regular Season
  profiles of all actual training-window players, including replacements.
  Missing profiles remain included with the presence flag and training imputation.

The parent data's 288,068 window IDs, score labels, starting contexts and shuffled
whole-game partitions are preserved exactly: 4,583 train games, 982 dev games,
and 982 test games, with 44 windows per game. Target seasons remain 2021–22
through 2025–26, using 2020–21 as the first prior-season profile source.
The feature selection remains the same 452 regular-season columns.

**This experiment estimates scores conditional on the supplied rotation
sequence and durations.** Historical evaluation supplies observed rotations.
Prediction before an interval begins would require planned or predicted
rotations; those future rotations cannot be assumed known. Consequently, a
gain over the starting-lineup-only models does not establish improved advance
forecasting. This experiment answers the question of whether the model captures
information about the players who actually played.

## Models

| Variant | Inner matchup model | Parameters |
| --- | --- | ---: |
| `linear` | Shared linear player scores plus starting context | 456 |
| `attention` | Original stint MLP, self-attention, opponent cross-attention | 48,196 |
| `linear_encoder` | Single linear projection, self-attention, opponent cross-attention | 31,620 |
| `attention_residual` | Linear scores plus gated attention correction | 48,649 |

The inner models are reused directly from the earlier experiment. The wrapper
adds no trainable parameters. All three attention variants include the same
bidirectional cross-attention against the actual opposing players.

The completed comparison is in [RESULTS.md](outputs/seed_42/RESULTS.md), with
[learning curves](outputs/seed_42/learning_curves.png). The corrected runs have
test MSEs of 31.42–31.75 against 32.07 for the constant baseline, so overall
predictive gains remain small. The linear arm had the lowest dev MSE; its test
MSE is 31.4444. The attention-correction arm has the lowest observed test MSE,
31.4226. It was not selected using test performance.

The run uses batch size 128 rather than the parent's 256 to accommodate multiple
matchups per window. Preprocessing also includes all actual training players.
The paired report compares the completed runs; it does not isolate the input
representation from these associated training changes.

## Run

From the repository root:

```bash
.venv/bin/python -m experiments.stints_five_minute_lineups.prepare
.venv/bin/python -m experiments.stints_five_minute_lineups.train --workers 3
```

Preparation requires the completed parent sliding-window dataset. It uses local
raw stints and profiles, preserves parent artifacts, and writes a separate
compact dataset under `data/seed_42/`. Integer segment references and a shared
profile table avoid duplicating player tensors across overlapping windows.
Existing output directories are never overwritten.

Defaults are seed 42, Adam 0.001, batch size 128, maximum 40 epochs, early-stop
patience 8 and three CPU threads per worker. Training windows are shuffled once;
the same order is used by all models and preserved every epoch. Selection uses
dev MSE. All checkpoints and train/dev evidence are frozen before test inference.

Smoke-fit all models without test evaluation:

```bash
.venv/bin/python -m experiments.stints_five_minute_lineups.train \
  --smoke --workers 3 \
  --output-dir experiments/stints_five_minute_lineups/outputs/smoke_seed42
```

Each model saves its checkpoint, training log, history, predictions and metrics.
`RESULTS.md`, comparison and learning-curve plots are generated after evaluation.
The paired comparison against the parent first verifies that every test window
and target matches exactly. Confidence intervals resample whole games because
adjacent sliding windows share scoring events.

## Prediction with supplied lineups

`predict.py` accepts a supplied rotation plan: a list of exact five-player
home and away lineups with positive durations summing to 300 seconds. A single
300-second entry asks how one fixed matchup would perform over five minutes;
multiple entries represent substitutions. Each entry contains:

```text
home_players: five NBA player IDs
away_players: five NBA player IDs
duration_seconds: time played by that matchup
```

The prediction uses previous-season profiles and the saved training normalizer.
The same starting score and clock apply to every entry. No intermediate scores
or actual future results are requested. The result is conditional on the plan
you supply, so a proposed plan must not be mistaken for known future rotations.

```bash
.venv/bin/python -m experiments.stints_five_minute_lineups.predict --help
```

## Checks

```bash
.venv/bin/python -m unittest discover \
  -s experiments/stints_five_minute_lineups/tests -p 'test_*.py' -v
```

Tests verify replacement players, subsecond segments, exact overlap durations,
unchanged labels and partitions, original-model equivalence for unchanged
lineups, duration split/merge equivalence, player and segment permutation,
padding exclusion, serialization, gradients, and test isolation.

The full independent audit can be rerun with:

```bash
.venv/bin/python -m experiments.stints_five_minute_lineups.verify
```

Its report is saved at
[verification.json](outputs/verification/verification.json). It checks every
positive-duration raw overlap, actual players and clipped weight, all unchanged
parent labels and partitions, and independently recomputed train-only
normalization. Verification does not read model performance or select models.

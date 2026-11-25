# Continuous versus half-credit stint outcome targets

Four matched runs compare two target definitions on chronological and shuffled
six-season stint data. All stints last **at least 60 seconds**. The existing
filtered datasets, training-only normalization and split membership are reused.
Minibatch size is **2,024**, initialization seed is **42**, and training order
remains fixed. Earlier scoring experiments and saved runs are preserved.

## Targets and model

- `outcome`: `1` when home outscores away, `0.5` for a tie, and `0` for an away win.
- `soft`: `sigmoid((H-A)/sqrt(1+H+A+t))`, with `t` in minutes and fixed coefficients
  `a=b=c=1`. This is a constructed continuous target, not an observed probability.

Both models use the same binary cross-entropy training loss and embedding L2
penalty `1e-4`. The player encoder concatenates 507 fixed features with eight
learned identity dimensions, then applies shared Dense layers `515 → 64 → 32`
with ReLU. Five players per team are mean-pooled. One head reads
`[home_summary, away_summary, minutes, log(minutes)]`, applies `66 → 32 → 1`,
and outputs a sigmoid score. Player order within each lineup does not matter.
Unknown players have zero identity contribution while retaining fixed features.
Only lineup information and realized duration enter prediction; actual points
are used exclusively to construct training/evaluation labels.

The output is evaluated as **expected home outcome credit** with half credit
for a tie. It is not literally the chance of an outright home win. The soft-label
model is not guaranteed to estimate this credit because its training target
differs; the common evaluation target lets us measure that mismatch fairly.

## Selection and evaluation

Both target definitions select checkpoints and early-stop on **dev outcome BCE**
against the common `1/0.5/0` labels, excluding regularization from the selection
metric. Training BCE values against different target definitions are not ranked
against one another. Adam uses learning rate `0.001`, at most 100 epochs,
patience `12`, and minimum improvement `0.0001`.

All four checkpoints freeze before the matrix runner evaluates test. Reports
show common BCE, squared error, bias, calibration of expected half-credit score,
and direction accuracy on actual non-tied stints (a predicted exact tie counts
as incorrect on a non-tie). A constant baseline is the mean training outcome
credit, shared across label kinds within each split policy. Duration bins are
included. Saved predictions retain points, scores, credits, durations and IDs.

The source player features are same-season final statistics, making both
partitions retrospective. Random partitions can share games. A single seed does
not establish ranking stability. Stint duration must be known or assumed at
prediction time.

## Run

Use the existing `.venv` and dependencies shared with the earlier Keras stint
experiments:

```bash
MPLCONFIGDIR=/tmp/stints_outcome_labels_mpl .venv/bin/python -m unittest discover \
  -s experiments/stints_outcome_labels/tests -v

MPLCONFIGDIR=/tmp/stints_outcome_labels_mpl .venv/bin/python \
  -m experiments.stints_outcome_labels.run
```

Default output is `outputs/label_comparison_min60_seed42`. Use a fresh root for
changed settings. Identical completed matrices can resume without retraining.
`--no-test` defers test evaluation; `--no-analysis` defers embedding analysis.

Each run saves the best inference model, initial embedding table, vocabulary,
normalization, input hashes, configuration, epoch history and split predictions.
`RESULTS.md` contains the four-run comparison and charts.

## Learned player vectors

The post-training analysis produces `EMBEDDINGS.md` and detailed tables/charts:

- Norms and displacement from initialization, aligned with training appearance
  counts and duration exposure. Raw norm is not a player-quality ranking.
- Singular values/effective dimension, a PCA projection, and nearest neighbors
  restricted to adequately observed players. Neighborhoods are exploratory;
  dimensions and raw coordinates have no fixed basketball interpretation.
- **Dev-only identity sensitivity**: original inputs, all identities mapped to
  unknown, and a fixed bijection of known identity IDs while player statistics
  and duration remain unchanged. OOV zero stays zero.

These are inference perturbations. They measure reliance on the trained identity
path, not the benefit of embeddings versus retraining a model without them.
Analysis does not refit models or select checkpoints using test. Names/position
descriptions are used only as plot/table context.

```bash
MPLCONFIGDIR=/tmp/stints_outcome_labels_mpl .venv/bin/python \
  -m experiments.stints_outcome_labels.report \
  --run-root experiments/stints_outcome_labels/outputs/label_comparison_min60_seed42

MPLCONFIGDIR=/tmp/stints_outcome_labels_mpl .venv/bin/python \
  -m experiments.stints_outcome_labels.analyze_embeddings \
  --run-root experiments/stints_outcome_labels/outputs/label_comparison_min60_seed42
```

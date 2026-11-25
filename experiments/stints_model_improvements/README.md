# Controlled stint-model improvement study

This separate experiment implements all three follow-up steps: embedding
regularization, pre-stint context, and a simple additive player baseline. It uses
the same six seasons, **stints ≥60 seconds**, and **2,024 examples per minibatch**.
The target is always home outcome credit: **win=1, tie=0.5, loss=0**, optimized
with binary cross-entropy. The output is expected half-credit outcome, not
literal outright-win probability.

There are **54 fits**: nine configurations × seeds `42,43,44` × chronological
and once-shuffled split policies. Models share existing training-only player
normalization and vocabularies. Source data, previous models and reports are
preserved. Each policy worker caches validated train/dev arrays to avoid loading
the large tensors for every fit; datasets emit only the inputs a model uses.

## The three steps

| Step | Experiment | Description |
|---|---|---|
| Regularization | `baseline` | Previous outcome classifier, embedding L2 `1e-4` |
| Regularization | `low_l2` | Same architecture, embedding L2 `1e-6` |
| Regularization | `no_l2` | Same architecture, embedding L2 `0` |
| Regularization | `no_identity` | Same input widths and initialization, IDs set to zero throughout training/dev/test; L2 `0` |
| Context | `context_only` | Starting state and duration; no player inputs |
| Context | `context_no_identity` | Fixed player statistics plus context, identity disabled |
| Context | `context_embeddings` | Player MLP plus context; embedding L2 selected from the three enabled-ID regularization settings using mean dev BCE |
| Additive | `additive` | Shared scalar player effects: sum(home) − sum(away), multiplied by sqrt(minutes), plus home bias |
| Additive | `additive_context` | Same additive player effects plus linear starting-state context |

The MLP keeps `507+8 → 64 → 32`, shared across all ten players, then mean pooling
per team. Its outcome head reads home/away summaries, duration and log-duration,
plus starting context when enabled, before Dense `32 → 1` sigmoid. The default
baseline delegates to the previous builder, preserving its exact seeded weights.
All four regularization conditions use identical initial network weights within
each seed and policy. The no-ID control is a **retrained model**, unlike earlier
inference masking diagnostics.

Additive effects use an L2 penalty of `1e-4`, a shared table and zero OOV effect.
They start at zero with fixed row order and no dropout, so repetitions across
seeds are deterministic controls, not independent random-initialization trials.
These coefficients are conditional predictive effects, not causal player ratings.

## Available context

Six fixed-scale features are derived only from the **starting** state:

1. Starting home score margin divided by 20.
2. Elapsed game minutes divided by 48, with overtime handled explicitly.
3. Combined starter count divided by 10.
4. Fourth-quarter-or-overtime indicator.
5. Scaled margin × elapsed time.
6. Scaled margin × bench fraction.

The adapter validates clocks, scores, IDs, row order, and optional redundant
starting-state fields. No points scored during the current stint or ending
metadata enter context. Possession ownership/counts are absent from the prepared
data and are not invented. Actual stint duration remains an explicit conditioning
input, as in previous experiments.

## Selection and analysis

Each fit selects its checkpoint on **dev outcome BCE**; Adam learning rate is
`0.001`, with at most 100 epochs, patience `12`, and minimum improvement `0.0001`.
Training order stays fixed. Context's embedding setting is chosen only from
mean dev BCE across the three seeds for enabled-ID variants. The `context_parent`
record saves this decision before context fitting.

Both policy workers finish all stages before any final test prediction is made.
Reports aggregate mean and standard deviation over seeds and choose experiment
winners using **mean dev BCE only**. Paired test comparisons align the same
stints and resample whole games for bootstrap intervals. They average per-model
metrics across seeds, not ensemble probabilities; intervals describe game
sampling conditional on the three fitted models and do not capture all training
or model-selection uncertainty. Baseline-to-winner comparisons are accompanied
by matching-parent context comparisons to distinguish adding context from
changing embedding regularization.

Each identity model also saves its initial table, norm/displacement summary, and
dev-only sensitivity to zeroed IDs and five fixed identity permutations. Those
diagnostics do not determine checkpoint selection. The retrained no-ID control
provides the separate test of incremental identity value.

All runs are retrospective because the 507 features use same-season final
statistics. Shuffled partitions can share games. Historical and shuffled results
therefore answer different generalization questions. Existing test data have
already been examined in earlier exploratory work; these results do not replace
a fresh forecasting evaluation with strictly pregame features.

## Run

Use the existing environment shared with the previous Keras experiments:

```bash
MPLCONFIGDIR=/tmp/stints_improvements_mpl .venv/bin/python -m unittest discover \
  -s experiments/stints_model_improvements/tests -v

MPLCONFIGDIR=/tmp/stints_improvements_mpl .venv/bin/python -u \
  -m experiments.stints_model_improvements.run
```

The default output root is `outputs/three_steps_min60`. Separate policy workers
run concurrently and write `chronological_training.log` and
`shuffled_training.log`. `--sequential` uses one worker at a time. `--no-test`
leaves the full study dev-only. Identical completed runs resume; incompatible
configuration or partial run directories are rejected to preserve artifacts.

Per-run outputs include `config.json`, `metrics.json`, `history.csv`, `best.keras`,
vocabulary and normalization, split predictions, and identity diagnostics where
applicable. The report writes `RESULTS.md`, `comparison.csv`, `CI.json`, and
`overview.png`:

```bash
MPLCONFIGDIR=/tmp/stints_improvements_mpl .venv/bin/python \
  -m experiments.stints_model_improvements.report \
  --run-root experiments/stints_model_improvements/outputs/three_steps_min60
```

The additional weight analysis writes `SUMMARYVECTORS.md`, `SUMMARYVECTORS.json`,
`player_effects.csv`, and `identity_regularization.png`. It reads training
exposures and dev diagnostics, aligns scalar coefficients by NBA player ID,
and summarizes how regularization changes vector magnitude and predictive use.
Player effect lists are descriptive model coefficients, not ability rankings.

```bash
MPLCONFIGDIR=/tmp/stints_improvements_mpl .venv/bin/python \
  -m experiments.stints_model_improvements.analyze \
  --run-root experiments/stints_model_improvements/outputs/three_steps_min60
```

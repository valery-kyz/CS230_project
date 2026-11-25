# Stint attention with regular-season player profiles

This separate experiment uses each player's **same-season Regular Season
profile** for every appearance. The default training dataset keeps stints with
**duration ≥120 seconds** and excludes shorter stints from **train, dev, and
test**. Exactly 120 seconds is included. Regular-season and playoff stints are
eligible under the same cutoff.

The original game phase, labels, stint IDs, split memberships, and relative row
order remain attached to each retained stint. A retained playoff stint remains a
playoff example; its player feature lookup uses Regular Season statistics.

The feature selection is frozen in `feature_set.json`: the **exact 55 named
features** flagged by the earlier reliability audit are excluded, leaving
**452 inputs per player** from the original 507. Selection is not recomputed after
the profile remapping or duration cutoff. The file records the source audit hash,
exclusion reasons, ordered retained names, and a content-derived `feature_set_id`.

If a player lacks a same-season regular-season profile, an otherwise eligible
stint remains in the dataset. The model receives `has_season_profile = 0`; the
remaining missing player values use imputation fitted on training profiles only. The saved audits
also record regular-season profile availability for each player slot. The
missing-fraction feature retains the original 592-source-column denominator.

Player imputation, clipping, and scaling are refitted on unique regular-season
player profiles needed by the **retained training stints**. Validation and test
reuse that frozen training state. Statistics remain same-season final aggregates
for retrospective analysis.

## Prepare

Preparation has two stages. Run from the repository root:

```bash
.venv/bin/python -m experiments.stints_regular_season_features.prepare
.venv/bin/python -m experiments.stints_regular_season_features.prepare_long_stints
```

The first command reads
`project/data/processed/stints_6seasons_shuffled_once_seed43/` and builds the
all-stint parent at `project/data/processed/stints_6seasons_regular_profiles_452/`.
Skip this command when that completed parent already exists.

The second command writes
`project/data/processed/stints_6seasons_regular_profiles_452_min120/`. It applies
the inclusive duration cutoff separately within all three existing partitions,
preserves parent split memberships and relative row order, and records each
retained row's `parent_array_index`. It does not reshuffle or repartition rows.
Preprocessing is refitted from the retained training cohort. Ties and garbage
time remain eligible when their duration meets the cutoff.

Both stages preserve the original one-time whole-dataset random stint split.
This protocol can place stints from the same game in different partitions and
differs from a chronological game split. Original datasets are preserved.

## Verify

```bash
.venv/bin/python -m experiments.stints_regular_season_features.verify
```

This command verifies the **all-stint parent**. It independently recomputes
training-only clipping, imputation, and normalization, then streams all six player arrays against mapped regular-season
profiles. It also checks missing-profile flags, unchanged source audit columns,
byte-identical nonplayer arrays, and build fingerprints. Reports are written to
`outputs/verification/verification.json` and `normalization_features.csv`.
Held-out inputs are read for integrity only; no models or performance metrics
are evaluated.

The duration-filtering stage checks its output archives and parent row lineage
and writes a separate completed `build_report.json`, including cutoff and
per-partition retention counts. The training wrapper requires this duration
policy to agree across the summary and completed build report.

## Train

The training wrapper reuses the Keras model, weighted loss, optimizer, checkpoint
selection, and train/dev-only training loop from `stints_attention_regression`.
It checks the frozen feature ID, exact column order, 55 exclusions, regular-season
profile policy, and missing-profile policy before loading model tensors. A
completed `build_report.json` is required. Training and validation audits must
record Regular Season profile lookups and ten boolean availability flags;
missing profiles remain allowed. These checks read provenance columns only.
A legacy 507-feature dataset or a different feature selection is rejected.

```bash
.venv/bin/python -m experiments.stints_regular_season_features.train \
  --output-dir experiments/stints_regular_season_features/outputs/run_min120
```

Defaults are:

- Shared player encoder `452 → 64 → 32`, teammate self-attention, opponent
  cross-attention, shared linear player scores, and a trainable home advantage.
- Starting score/clock correction enabled; **48,196 trainable parameters**.
- Saved training row order preserved on every epoch; no additional reshuffling.
- Input dataset `stints_6seasons_regular_profiles_452_min120`, with the same
  inclusive 120-second cutoff in train, dev, and test.
- Seed 42, Adam learning rate `0.001`, batch size 256, up to 100 epochs, and early
  stopping after 12 epochs without sufficient dev-MSE improvement.
- Short-stint and garbage-time weights both `1.0`, giving equal example weight.
  The label is home points minus away points during the stint; ties have label 0.

With the default 120-second short-stint weighting scale, the short-stint weight
factor is 1 for every retained example. The garbage-time weight remains
configurable.

Use `--no-context` for the **48,193-parameter** players-only variant:

```bash
.venv/bin/python -m experiments.stints_regular_season_features.train \
  --output-dir experiments/stints_regular_season_features/outputs/players_only_min120 \
  --no-context
```

To reproduce the earlier all-stint cohort explicitly:

```bash
.venv/bin/python -m experiments.stints_regular_season_features.train \
  --data-dir project/data/processed/stints_6seasons_regular_profiles_452 \
  --output-dir experiments/stints_regular_season_features/outputs/all_stints_reproduction
```

Metrics from the default filtered cohort describe stints lasting at least two
minutes; its constant baseline is recomputed from that cohort's training labels.

`--data-dir`, `--epochs`, `--batch-size`, `--patience`, `--seed`, `--threads`,
`--learning-rate`, `--home-advantage-init`, `--short-stint-weight`, and
`--garbage-time-weight` override training settings. `--config` accepts JSON
overrides in the shared trainer's format; the feature width must match the
manifest and `shuffle_each_epoch` must remain false. Use a fresh output directory
for each fit. Dependencies are listed in
`experiments/stints_attention_regression/requirements.txt`.

Training minimizes normalized weighted MSE and selects `best.keras` using
**unweighted dev MSE**. Reports include train/dev MSE, RMSE, and MAE alongside the
training-mean constant baseline. Outputs also include `config.json`,
`history.csv`, `metrics.json`, `model_summary.txt`, the feature-policy manifest,
and training preprocessing state. Training does not evaluate test performance.

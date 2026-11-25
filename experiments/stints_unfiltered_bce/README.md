# Unfiltered stint BCE experiment

This experiment lives outside `project/` and reads its existing raw tables and
507-feature plan. It runs nine dropout/L2 combinations on the same three random
stint splits, for **27 fresh model fits**. Source project files stay unchanged.

## Data and targets

- Every one of the **120,086** source stints is retained. There is no minimum
  stint duration, tie exclusion, garbage-time exclusion, or chronological/game
  cohort filter.
- The source includes **24,818 ties**, **48,479 stints shorter than 60 seconds**,
  and **3,276 stints flagged as garbage time**. These groups can overlap.
- Targets are **1** when home outscores away during the stint, **0.5** for a tie,
  and **0** when home is outscored. Equal-stint BCE includes every target;
  duration does not weight the loss.
- Missing player profiles/features are imputation cases. Malformed source
  identifiers, scores, or durations raise an error rather than silently dropping
  source stints.

Inputs are the local files under `project/data/raw/stints/` and
`project/data/raw/profiles/`, with the exact ordered feature list in
`project/data/feature_plan.json`. Profiles are **same-season final statistics**,
matching the existing project's retrospective setup. They are not pregame or
past-only features.

## Splitting and preprocessing

Seeds **42, 43, and 44** independently shuffle all stint rows before allocation:

| Partition | Fraction | Stints per seed |
|---|---:|---:|
| Train | 70% | 84,060 |
| Dev | 15% | 18,012 |
| Test | Remaining 15% | 18,014 |

Train and dev sizes are rounded down; test receives the remainder. Every source
row appears exactly once within each seed's partitions. Games and players may
span partitions. All nine configurations reuse the same three sets of saved
assignments.

Each seed fits preprocessing on **unique season/phase/player profiles referenced
by that seed's training stints only**. No duplicated lineup appearances enter
the fitted profile statistics. The state is then fixed for dev and test.

1. Preserve the existing project feature cleanup. Impossible measurements and
   unreliable rate observations become missing values. In particular, the
   existing **30 profile-minute exposure threshold masks feature values; it
   never removes a stint**.
2. Clip observed continuous values at the **3rd and 97th training percentiles**.
3. Impute missing continuous values with their clipped training mean, then
   standardize with the training mean and population standard deviation.
4. Keep `POSITION_G`, `POSITION_F`, `POSITION_C`, and `has_season_profile` binary
   (0/1), with training majority-value imputation where needed.
5. Treat `season_stats_missing_fraction` as continuous too: apply the same
   training-only 3rd/97th percentile clipping, mean imputation, and z-score
   normalization. Its raw-value denominator remains the planned 592 source
   measurements. There are no fixed-range exceptions; only binary indicators
   bypass continuous preprocessing.
6. Retain all 507 feature columns. Constant or wholly missing training columns
   use scale one.

This preprocessing prevents held-out-only profiles from changing fitted values.
It does not change the retrospective feature timing or the requested random
stint splitting protocol.

## Model and training

```text
Each player: 507 → Linear(64) → ReLU → Linear(32) → ReLU
Each team:   mean of its five player embeddings → 32 values
Comparison:  [home, away, home−away, home×away] → 128 values
Shared head: 128 → Linear(64) → ReLU → Dropout
                → Linear(32) → ReLU → Dropout → Linear(1)
Logit:       head(home,away) − head(away,home) + learned home bias
```

The model has **44,962 parameters**. It takes no starting score, clock, stint
duration, or other context inputs. The same encoder processes all players; the
same head scores both team orders. Sigmoid converts the final logit to an
expected outcome score, ideally `P(home win) + 0.5 × P(tie)`. A score of 0.5 does
not by itself identify a tied stint.

| Configuration | Head dropout | L2 on weight matrices |
|---|---:|---:|
| `config_01` | 0.0 | 0.0001 |
| `config_02` | 0.0 | 0.001 |
| `config_03` | 0.0 | 0.01 |
| `config_04` | 0.1 | 0.0001 |
| `config_05` | 0.1 | 0.001 |
| `config_06` | 0.1 | 0.01 |
| `config_07` | 0.3 | 0.0001 |
| `config_08` | 0.3 | 0.001 |
| `config_09` | 0.3 | 0.01 |

All runs use Adam, a constant learning rate of **0.001**, batch size **256**, CPU
with four PyTorch threads, and at most **100 training epochs**. Adam's coupled
weight decay implements the stated L2 coefficient; biases receive no L2.
Training batches are reshuffled every epoch. The split seed also seeds fresh
model initialization and batch order, matching those sources of randomness
across configurations with the same seed.

Every run retains its lowest-dev-BCE checkpoint, including an eligible
epoch-zero initialization baseline. Early stopping uses patience **12** and
minimum dev-BCE improvement **0.0001**.

## Running

Run these commands from the repository root using the existing virtual
environment:

```bash
.venv/bin/python -m unittest discover -s experiments/stints_unfiltered_bce/tests -v
.venv/bin/python -m experiments.stints_unfiltered_bce.prepare
.venv/bin/python -m experiments.stints_unfiltered_bce.run
```

Alternatively, prepare missing data and run the complete sweep with one command:

```bash
.venv/bin/python -m experiments.stints_unfiltered_bce.run --prepare
```

Resume an interrupted sweep without repeating completed matching runs:

```bash
.venv/bin/python -m experiments.stints_unfiltered_bce.run --resume
```

Completed runs are reused only when their settings and input hashes match.
An incomplete run restarts from its seeded initialization; optimizer state is
not resumed mid-epoch. Preparation requires a fresh output directory to preserve
existing datasets. Use `--data-dir`, `--output-dir`, and `--config` to choose
separate sweep locations/settings. `prepare` accepts `--output-dir` and
`--project-dir` separately.

For an intentional partial sweep, `--max-runs N` stops after N completed run
records in that invocation (including matching records reused with `--resume`).
It returns before ranking/selection and does not evaluate model performance on
test. Resume without that limit to complete all 27 runs.

Audit finished training artifacts while the sweep is running, then require a
complete audit and render the comparison when it finishes:

```bash
.venv/bin/python -m experiments.stints_unfiltered_bce.audit
.venv/bin/python -m experiments.stints_unfiltered_bce.audit --require-complete
.venv/bin/python -m experiments.stints_unfiltered_bce.plots
```

The training audit verifies completed configurations, matching data hashes,
model widths/dropout, L2 parameter groups, checkpoint selection, and early
stopping. During a live sweep it leaves model test evaluation untouched. After
completion it also verifies the frozen dev-only choice and selected test
predictions/metrics. The comparison plot reads only development ranking data
and shows mean dev BCE with sample-standard-deviation error bars.

## Evaluation discipline

Rank the nine configurations by **mean dev BCE across their three matching
splits**. Report sample standard deviations (`ddof=1`). Save the chosen
configuration, ranking, and checkpoint hashes in `selection.json` before
evaluating test predictions. Evaluate only the selected configuration's three
test checkpoints; test metrics never choose epochs or hyperparameters.

BCE covers wins, ties, and losses. Accuracy is reported separately on decisive
(non-tied) stints, with tie counts, tie BCE, and mean tie predictions available
in per-run metrics. A constant baseline uses the training mean target. Data
validation may inspect test assignments/labels to verify retention and split
coverage; it does not compute model test performance or inform selection.

## Pre-pooling encoder uniqueness

The separate [pre-pooling encoder audit](outputs/encoder_uniqueness/RESULTS.md)
counts exact stint inputs after the selected fixed-statistics player layers,
retaining all five individual vectors per side. Run it with
`.venv/bin/python -m experiments.stints_unfiltered_bce.encoder_uniqueness`
using a fresh output directory. It never reads outcome arrays or executes team
pooling. Of the original 110,278 exact inputs, seeds 42/44 retain all 110,278;
seed 43 retains 110,230 after both ReLU layers. The report also includes explicit
rounding sensitivity, which is distinct from learned semantic similarity.

## Simple linear baseline

The baseline uses the same saved features, preprocessing, targets, and three
splits. Its logit is `w · (mean(home) − mean(away)) + home_bias`: **507 feature
coefficients plus one bias (508 parameters)**, with no hidden layers, dropout,
or context inputs.

Full-batch **float64 L-BFGS** minimizes training
`mean(BCE) + 0.5 × 0.001 × sum(w²)`; the home bias is unpenalized. Settings are
fixed in advance: at most **500 iterations**, a **strong-Wolfe line search**,
gradient tolerance **1e-7**, and change tolerance **1e-12**. Dev metrics are
reported without choosing a checkpoint or tuning the baseline. All three fitted
checkpoints are frozen before test evaluation, then compared with the MLP and
constant baseline on matching test rows. Since the MLP test results were already
reported, this is a diagnostic comparison on the established splits.

```bash
.venv/bin/python -m experiments.stints_unfiltered_bce.linear
.venv/bin/python -m experiments.stints_unfiltered_bce.linear --resume
```

Outputs are saved separately under `outputs/linear_baseline/`, including
`RESULTS.md`, the aggregate summary, frozen checkpoint hashes, and per-seed
checkpoints, feature coefficients, optimization history, metrics, and test
predictions. History rows are loss/gradient function evaluations, including
line-search trials, rather than training epochs.

## Memorization diagnostic

The capacity check samples **64 distinct matchups** only from the saved seed-42
training partition, then fits the same 44,962-parameter MLP with initialization
seeds **42, 43, and 44**. All three fits use the same selected examples and saved
507-feature preprocessing. **Dropout and L2 are disabled**; full-batch Adam uses
learning rate **0.001** for at most **5,000 updates**.

Selection uses normalized player-feature multisets to remove repeated matchups,
within-team player permutations, and reversed matchups. Identical home/away
input multisets are skipped because the architecture constrains their logit to
the shared home bias. Sampling does not inspect outcome, duration, or garbage
time; this diagnostic subset does not change the full experiment or its splits.
Neither dev nor test arrays are read.

A pass requires all three conditions on the selected training examples:

- **100% accuracy** on decisive outcomes.
- Maximum absolute error between sigmoid prediction and target **≤0.02**,
  including targets of 0.5 for ties.
- Mean BCE excess above the theoretical infimum **≤0.001**. The infimum is
  `tie_fraction × log(2)`: tied targets contribute a nonzero minimum loss.

```bash
.venv/bin/python -m experiments.stints_unfiltered_bce.memorization
```

Settings are in `memorization_config.json`. Outputs under `outputs/memorization/`
include `RESULTS.md`, selected row IDs and profile indices, source hashes,
initial/final metrics, per-seed checkpoints, update histories, and predictions.
Choose a fresh `--output-dir` when repeating the check. Each fit saves its first
passing checkpoint, or its lowest observed BCE checkpoint if it does not pass.
A pass establishes capacity to memorize these examples; it does not establish
held-out accuracy or validate every full-dataset label or feature.

## Identical-input conflict audit

This descriptive audit groups stints by the **actual normalized player-feature
multisets** supplied to the model. Player ordering within each team is ignored;
home and away remain distinct. Equal feature vectors merge even when their
profile IDs differ. All stints remain included and no model is fitted.

```bash
.venv/bin/python -m experiments.stints_unfiltered_bce.input_conflicts
```

Outputs under `outputs/input_conflicts/` include `RESULTS.md`, aggregate and
per-seed summaries, full group loss/tie/win counts, source-row/group/split
assignments, input hashes, and illustrative training conflicts. The audit counts
repeated inputs, groups with opposite decisive labels, mixed targets including
ties, and row-weighted dev/test input overlap with training. Choose a fresh
`--output-dir` to repeat the audit.

For each described partition, an unrestricted empirical lookup table can choose
the majority decisive label separately for every input and use the group's mean
soft target to minimize BCE. The reported best accuracy and BCE are therefore
**label-aware empirical fit bounds**, not held-out performance ceilings. They
also relax the finite MLP's capacity and shared home-bias/team-swap constraints.
Conflicting outcomes can reflect stochastic play; they do not by themselves
establish label errors. Existing models, preprocessing, and splits are unchanged.

## Attention and PMA comparison

The no-context attention experiment compares **mean pooling** and **Pooling by
Multihead Attention (PMA)** on the same saved seeds **42, 43, and 44**: six full
fits. It reuses all 120,086 stints, the exact 507 features, training-only 3/97
preprocessing, soft win/tie/loss targets, and equal-stint BCE. No source data,
feature state, split assignment, or previous result is replaced.

Both variants use the shared `507 → 64 → 32` player encoder, one teammate
self-attention block, and one opponent cross-attention block. Each attention
block has four heads, 32-dimensional states, residual connections, LayerNorm,
and a `32 → 64 → 32` feed-forward network. Both cross-attention directions read
the same pre-update player states. There are no positional encodings or score,
clock, or duration inputs.

| Variant | Team representation | Shared scorer | Parameters |
|---|---|---|---:|
| Attention + mean | Five-player mean: 32 values | `128 → 64 → 32 → 1` | 62,050 |
| Attention + PMA | Four learned 32-dimensional summaries, concatenated to 128 values | `512 → 64 → 32 → 1` | 95,298 |

PMA's four learned query vectors and attention weights are shared between
teams. Its four output slots remain separate when concatenated. Both scorers
receive `[H, A, H−A, H×A]`; the final logit is
`scorer(H,A) − scorer(A,H) + home_bias`. Player permutations preserve inference
predictions, and team reversal with the venue sign reversed negates the logit.

Training settings are fixed: Adam **0.001**, dropout **0**, L2 **0.001**, batch
**256**, maximum **100 epochs**, patience **12**, and minimum dev-BCE improvement
**0.0001**. L2 applies to matrices, including PMA's learned queries; biases and
LayerNorm vectors are unpenalized. Each run keeps its lowest-dev-BCE checkpoint.
Small, unregularized 64-example memorization checks and model invariance tests
precede full training.

```bash
.venv/bin/python -m experiments.stints_unfiltered_bce.attention
.venv/bin/python -m experiments.stints_unfiltered_bce.attention --resume
.venv/bin/python -m experiments.stints_unfiltered_bce.attention_plots
```

Outputs are separate under `outputs/attention_pooling/`. All six best-dev
checkpoints are frozen before either predefined architecture is evaluated on
test. Reports compare per-seed and mean/sample-SD BCE and decisive accuracy,
paired PMA-minus-mean differences, and the existing linear and MLP references
on identical saved data. Test results are a matched diagnostic comparison on
the already established partitions, rather than a new independent holdout.

PMA increases pooling flexibility **and** representation size/parameter count.
Any gain supports that combined design; it does not isolate learned weighting
alone. PMA remains compressed, and its queries can learn redundant summaries.

## PMA balanced-batch diagnostic

The next comparison retains the same four-query PMA, data, preprocessing,
targets, split/initialization seeds **42, 43, and 44**, Adam learning rate
**0.001**, L2 **0.001**, and dropout **0**, while increasing the batch cap to
**1024**. Each pass divides all **84,060** training stints into **83 balanced
batches of 1,012/1,013 examples**. No stints are dropped. The previous regime
used **329 updates per pass**, including a small final batch of **92** examples.
This tests the combined effect of larger batches and balancing their sizes.

The update budget stays approximately matched: **400 new passes / 33,200
updates**, versus **100 previous passes / 32,900 updates**. Both full-partition
losses are logged every pass, but checkpoints and early stopping are eligible
every **four new passes / 332 updates**, compared with every old pass / 329
updates. Patience is **12 eligible checks**, and minimum improvement remains
**0.0001**. Three independent spawned processes isolate the RNGs and use four
Torch threads each. All three dev-selected checkpoints are frozen before test
evaluation.

```bash
.venv/bin/python -m experiments.stints_unfiltered_bce.pma_batch
.venv/bin/python -m experiments.stints_unfiltered_bce.pma_batch --resume
.venv/bin/python -m experiments.stints_unfiltered_bce.pma_batch_plots
```

Settings are in `pma_batch_config.json`. Outputs are under
`outputs/pma_batch_1024/`: per-seed logs, configurations, histories, checkpoints,
predictions and metrics, plus the matched report, paired differences, and loss
roughness summaries. Histories additionally record cumulative optimizer steps,
checkpoint eligibility, the matrix L2 penalty and regularized training objective,
logit mean/standard deviation, and mean predictions.

The plotting command generates `loss_by_updates.png`, `loss_by_passes.png`, and
`test_comparison.png`. The update-axis plot shows native new losses faintly and
interpolates them to the old 329-update cadence over the common window. The
reported roughness statistics use that same update interval and exclude the
first two old epochs; they are descriptive optimization diagnostics, not
generalization statistics. Test BCE and decisive accuracy are compared on the
same previously reported test rows. Smoother curves alone do not establish an
accuracy improvement.

## Additive player-feature baseline

This stint-level comparison asks whether interaction-capable models improve on
independent player contributions. The new model applies one shared scalar scorer
to every player:

```text
Player score: 507 → Linear(64) → ReLU → Linear(32) → ReLU → Linear(1, no bias)
Logit:       mean(home player scores) − mean(away player scores) + home bias
```

There are **34,625 parameters**. A player's score depends only on that player's
507 features, with no teammate/opponent interactions, context inputs, or player-ID
coefficients. Additivity is on the logit scale; sigmoid converts the lineup logit
to the same expected outcome score used by the other models. The scalar scorer's
last layer has no bias because such a bias would cancel between equal-size teams.
The separate home bias remains learnable. Averaging the five scores preserves
the scaling of the existing pooled models.

The existing **508-parameter linear baseline is already additive over player
features**. This additional nonlinear additive model tests whether nonlinear
individual contributions suffice before attributing improvements to interactions.
It reuses all stints, saved 507-feature preprocessing, targets, and splits
**42/43/44**. Settings match the original batch-256 models: Adam learning rate
**0.001**, matrix L2 **0.001**, dropout **0**, at most **100 epochs**, patience
**12**, and minimum improvement **0.0001**, selecting the lowest-dev-BCE
checkpoint. All three selected checkpoints are frozen before test evaluation.

```bash
.venv/bin/python -m experiments.stints_unfiltered_bce.additive
.venv/bin/python -m experiments.stints_unfiltered_bce.additive --resume
.venv/bin/python -m experiments.stints_unfiltered_bce.additive_plots
```

Outputs under `outputs/additive_player_baseline/` contain per-seed checkpoints,
histories, metrics and predictions, plus a consolidated comparison with the
linear baseline, pooled MLP, attention variants, and PMA batch-1024 runs on
identical saved test rows. Reports include BCE, decisive accuracy, and
**soft-target MSE** `mean((sigmoid(logit) − target)²)`. MSE includes ties and is a
continuous prediction-quality metric; it is reported alongside BCE rather than
used to select checkpoints. Means and sample standard deviations describe the
three matched split/initialization runs. The comparison uses already established
test partitions and does not provide a fresh independent holdout assessment.
`comparison.png` plots all three metrics with sample-standard-deviation bars.

## Artifacts

Prepared data uses compact indexed storage rather than repeating player vectors
for every lineup:

- `data/stints_audit.parquet`: every original source row with row identity,
  canonical game metadata, margin, and target.
- `data/profile_keys.parquet`: season/phase/player keys and their profile index.
- `data/raw_profiles.npy`: cleaned, ordered, unnormalized player features.
- `data/summary.json`: counts, source SHA-256 hashes, and split summaries.
- `data/seed_*/profiles.npy`: that seed's normalized float32 `(profiles, 507)`
  feature matrix.
- `data/seed_*/train.npz`, `dev.npz`, `test.npz`: int64 `(stints, 5)`
  `home_indices` and `away_indices`, float32 `(stints,)` `target`, and int64
  `(stints,)` `row_indices` into the source audit.
- `data/seed_*/preprocessing.json`, `feature_manifest.json`, `summary.json`, and
  `split_assignments.parquet`: fitted state, exact feature order, training
  profile indices, counts/provenance, and assignment audit.
- `verification.json`: independent prepared-data audit, when generated.
- `outputs/config_*/seed_*/`: configuration/provenance, `best.pt`,
  `history.csv`, `loss.png`, and train/dev `metrics.json`. Selected test runs
  additionally contain `test_metrics.json` and `test_predictions.npz`.
- `outputs/runs.csv`, `ranking.csv`, `selection.json`, `test_summary.json`,
  `progress.json`, and `RESULTS.md`: consolidated comparison, frozen dev-only
  choice, selected test results, and report.
- `outputs/training_audit.json` and `comparison.png`: training-artifact audit
  and development-only dropout/L2 comparison, generated by the commands above.

The experiment's generated data/output folders are local artifacts excluded
from version control. The preparation, model, training, sweep, configuration,
tests, and this README are maintained independently of `project/`.

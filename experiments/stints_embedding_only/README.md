# Learned player vectors without fixed player statistics

This experiment removes all **507 fixed player statistics** from both the model
and the data loading path. Each NBA player has one learned eight-dimensional
vector shared across all stints, teams, lineup slots and six seasons. The
training-only vocabulary maps unseen players to zero; there is no statistics
fallback for these players.

## Model and matched variants

```text
Home IDs (5) ─┐
              ├─ shared Embedding(8) → Dense(64, ReLU) → Dense(32, ReLU)
Away IDs (5) ─┘                      → mean pooling for each team

[home summary, away summary, minutes, log(minutes), optional starting context]
                         → Dense(32, ReLU) → Dense(1, sigmoid)
```

Inputs contain only `home_ids`, `away_ids`, `minutes`, and optionally `context`.
No `home_stats` or `away_stats` input exists. Preparation reads the saved audits,
not the player-feature NPZ arrays or saved feature normalization. The same
inclusive **60-second cutoff**, original split assignments, and training-only
vocabulary remain in place.

Four variants compare with/without starting context and weak/zero embedding L2:

| Experiment | Starting context | Embedding L2 |
|---|---|---:|
| `embeddings` | No | `1e-6` |
| `embeddings_no_l2` | No | `0` |
| `embeddings_context` | Yes | `1e-6` |
| `embeddings_context_no_l2` | Yes | `0` |

Each runs with seeds `42,43,44` on historical and once-shuffled partitions:
**24 fits**. All share minibatch size **2,024**, Adam learning rate `0.001`, fixed
training order, up to 100 epochs, patience `12`, and `min_delta=0.0001`.
Initialization is matched within each context/no-context L2 pair and seed.

Targets remain **1 for home outscoring away, 0.5 for a tie, 0 for an away win**.
Models optimize binary cross-entropy and choose checkpoints using dev outcome
BCE, excluding L2 from the selection metric. Mean dev BCE across three seeds
selects model configurations. All 24 checkpoints freeze before final tests.
The output is expected half-credit outcome, not literal outright-win probability.

Starting context, when included, is the same six validated features used by the
previous study: starting score margin, elapsed time, starter count, late-period
flag, and margin/time/bench interactions. No score from the current stint enters
prediction. Actual duration must be known or assumed at prediction time.

## Evaluation and learned vectors

The report compares BCE, non-tied direction accuracy, squared error and bias
across seeds. Paired game-bootstrap comparisons use exactly the same saved test
identities/labels as the previous stats-based and scalar-additive models.
Comparisons are descriptive; test does not select the winning configuration.
Scores are reported separately for lineups containing unseen training identities.

Per-run ID diagnostics mask IDs and apply five fixed vocabulary permutations on
dev while holding duration/context fixed. Vector analysis includes norms,
displacement, PCA and nearest-neighbor consistency across seeds for adequately
observed players. Norms and neighbors do not identify causal player ability.

The new model uses **no same-season-final player-statistics inputs**, so the
previous player-feature timing caveat does not apply to it. Reference models
do use those statistics. Both remain conditional on actual duration, and the
shuffled partition can share games between train/dev/test. Global player
vectors do not track changes in ability across seasons. Prior test sets have
already been used for exploratory comparisons.

## Run

Use the existing Keras/TensorFlow environment:

```bash
MPLCONFIGDIR=/tmp/stints_embedding_only_mpl .venv/bin/python -m unittest discover \
  -s experiments/stints_embedding_only/tests -v

MPLCONFIGDIR=/tmp/stints_embedding_only_mpl .venv/bin/python -u \
  -m experiments.stints_embedding_only.run
```

Output root: `outputs/embedding_only_min60`. Two policy workers write separate
training logs. Use `--sequential` for one worker or `--no-test` to leave tests
pending. Completed identical matrices can resume; incompatible configurations
or partial run folders are preserved and rejected.

```bash
MPLCONFIGDIR=/tmp/stints_embedding_only_mpl .venv/bin/python \
  -m experiments.stints_embedding_only.analyze \
  --run-root experiments/stints_embedding_only/outputs/embedding_only_min60
```

Saved artifacts include inference models, initial identity tables, vocabularies,
training histories, source-audit hashes, scores/labels/durations/identities,
identity perturbation summaries, and reports with reference comparisons.

## Completed experiment

All 24 fits and frozen test evaluations completed. The development-selected
configuration includes starting context for both partitions. Values below are
means across the three seeds; accuracy excludes tied stints.

| Split | Selected ID-only model | Test BCE | Test accuracy | Previous stats + context accuracy |
|---|---|---:|---:|---:|
| Historical | `embeddings_context` | 0.692165 | 52.31% | 56.10% |
| Shuffled stints | `embeddings_context_no_l2` | 0.689676 | 53.54% | 55.11% |

Removing fixed statistics did not improve held-out performance. The previous
statistics model uses season-final aggregates, so its stronger retrospective
performance is not a clean forecasting benchmark. The new model avoids those
inputs. Historical test stints contain an unseen player in 2,166/11,006 cases;
performance remains weak even when every player was seen during training.

Player identity now affects predictions: masking IDs increases dev BCE by
0.00140 historically and 0.00399 in the shuffled partition. However, cosine
top-five neighbor overlap across seeds is only about 1.5–1.6%, and same-position
neighbor agreement matches chance. These vectors do not give stable player
role or ability rankings. Weak versus zero L2 makes little difference here.

See [full results](outputs/embedding_only_min60/RESULTS.md) and
[learned-vector analysis](outputs/embedding_only_min60/EMBEDDINGS.md).

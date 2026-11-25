# Whole-game partitions for the 32-profile stint model

This experiment compares **random whole-game** and **chronological whole-game**
partitions. The prediction unit remains a stint: all stints belonging to a game
stay in one partition. It is not a whole-game outcome model.

Both policies preserve the current profile study's **120,086 unfiltered stints
from 3,930 games in 2023–24 through 2025–26**. This is the three-season cohort
behind the 110,278 distinct-input audit, rather than the separate six-season
experiment. Duration, ties and garbage-time membership are unchanged. Targets
remain home outcome credit: win=1, tie=0.5, loss=0. Equal-stint BCE includes ties;
accuracy is reported only for decisive stints.

## Features and partitions

Every player receives the same ordered **507 features**, using their **previous
season's Regular Season profile** from the local six-season raw profile store.
This replaces the earlier same-season-final look-ahead in both policies.
Players without a previous-season profile remain in the cohort with a presence
indicator and training-fitted imputation. The source profiles themselves are
season-final aggregates, but their source season precedes the target season.

- Random: shuffle unique game IDs with seeds 42, 43 and 44; allocate approximately
  70%/15%/15% of games to train/dev/test.
- Chronological: allocate earlier games to train, intermediate games to dev and
  later games to test, targeting the same fractions without splitting dates.
  Chronological membership is fixed across all three initialization seeds.
- Every stint appears exactly once. No game crosses partitions. Chronological
  partitions have strictly separated dates.
- Clipping at the 3rd/97th percentiles, imputation and normalization use only
  unique prior-season player profiles referenced by training stints. The team
  vocabulary is also training-only.

The policies have different held-out games. Their metric differences are
descriptive comparisons of different generalization settings, rather than a
paired estimate on one common test cohort. Known players can appear in multiple
partitions; holding out players is a different question.
The random arm remains retrospective: later training games and their prior-season
aggregates can include information from earlier held-out games. Only the
chronological arm enforces forward fitting.

## Models and selection

Each policy and seed freshly trains the complete chain:

1. Continuous fixed-statistics MLP: shared 507→64→32 player encoder, mean pooling,
   and the existing symmetric matchup scorer. Dropout=0, matrix L2=0.001.
2. VQ32: initialize 32 learned 32D prototypes on training encoder states, then
   fine-tune the encoder, codebook and scorer using the existing BCE/VQ recipe.
3. Three pooling controls share that selected VQ parent: uniform mean, shared
   type-composition weights, and NBA-team-specific plus composition weights.
   The encoder and codebook stay frozen during pooling training.

No earlier random-stint checkpoint is reused. Adam learning rate remains 0.001,
batch size 256, maximum 100 epochs, patience 12 and minimum improvement 0.0001.
Lowest dev BCE selects each checkpoint, including epoch zero. The pooling
recipe is selected by mean dev BCE across the three seeds within each policy.
The continuous and VQ parent stages are diagnostic controls.

All **30 checkpoints** are frozen before any model is evaluated on test.
Test does not choose a checkpoint, pooling recipe or hyperparameter. Saved
hashes record the data, configuration, checkpoints and team vocabularies.

## Run

From the repository root, using the existing environment:

```bash
.venv/bin/python -m experiments.stints_game_split_vq32.prepare
.venv/bin/python -m experiments.stints_game_split_vq32.verify
.venv/bin/python -m experiments.stints_game_split_vq32.run --workers 3
.venv/bin/python -m experiments.stints_game_split_vq32.report
```

Preparation preserves existing data directories. The runner checks compatible
completed fits when resumed. `--no-test` stops before test evaluation.

The completed comparison is written to
[RESULTS.md](outputs/game_split_comparison/RESULTS.md), with machine-readable
metrics and loss plots alongside it. The split integrity audit is written to
`data/verification.json`.

Chronological evaluation measures later-game generalization conditional on the
supplied on-court players. It does not make their future rotation or stint
duration known before a game. Previous-season statistics avoid the identified
same-season look-ahead but can be stale, especially after roster or role changes.

## Batch-size comparison

The 1,024-minibatch follow-up retrains the complete chain for both game-split
policies and all three seeds. It reuses exactly the same prepared data, fixed
architecture and learning rate. Maximum epochs, patience, minimum improvement
and regularization remain unchanged. The earlier 256-minibatch fits are preserved.

```bash
.venv/bin/python -u -m experiments.stints_game_split_vq32.batch --batch-size 1024
.venv/bin/python -m experiments.stints_game_split_vq32.compare_batches
```

The new runs are saved under `outputs/game_split_batch1024/`. The paired report
is written to [batch-size results](outputs/batch256_vs1024/RESULTS.md), with loss
curves against both epochs and optimizer steps. Larger batches make approximately
one quarter as many updates per epoch. This experiment holds the epoch-based
stopping rule fixed; it does not guarantee equal optimizer-step budgets. A slower
rise of dev loss per epoch is therefore insufficient evidence of better learning.

[Frozen representation diagnostics](outputs/relationship_audit/RESULTS.md)
compare encoder/codebook geometry, within-game permutation references, and
rank-one codebook approximations for both batch sizes. These are descriptive
checks on training-profile features and already selected dev data, without
new fitting or changes to checkpoints; they do not establish causal lineup
synergy or an independent validation of latent player roles.

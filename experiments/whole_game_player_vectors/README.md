# Whole-game MLP with minute-weighted player vectors

This implements the requested whole-game experiment under `experiments/`,
preserving the earlier whole-game and stint models/data.

For each player, concatenate **507 normalized fixed player-season statistics**
with one **32-dimensional learned NBA-player embedding**. The same ID and learned
vector are reused across games, teams and six seasons. A shared MLP maps
`539 → 64 → 32`, then each team is pooled as:

```text
team = sum_i(encoded_player_i * observed_minutes_i / sum_j(observed_minutes_j))
```

All positive-minute roster players contribute, with up to 15 slots per team.
Padding contributes zero. Unseen NBA IDs have zero identity features and retain
their fixed-statistics path. The home/away summaries, their difference and their
elementwise product feed a shared `128 → 64 → 32 → 1` comparison MLP. Its
forward-minus-reverse logit plus learned home bias produces one sigmoid home-win
probability. Dropout is 0.25 in the comparison head.

A shared `65 → 32 → 1` rate scorer sees each team's representation, its opponent
and a home/away indicator. Positive scoring rates multiplied by actual game
minutes produce the auxiliary home/away point means, including overtime.
The probability-only inference model has no direct game-duration input.

## Loss and controls

The requested model reuses the dev-selected stint objective at weight 1:

```text
L = BCE(actual_home_win, predicted_probability)
    + (PoissonNLL(home_points; home_mean) + PoissonNLL(away_points; away_mean)) / 2
```

All final game scores are decisive, so the binary output is literal final
home-win probability. The Poisson terms include their normalizing constants.
There is no separate margin loss. `combined` is the requested model, `bce`
disables only the scoring auxiliary, and `no_identity_combined` sets all IDs to
zero during training/evaluation while retaining the combined loss. All models
retain the same architecture and seed-specific initial weights. Embedding L2 is
zero, matching the previous selected shuffled stint model. Inactive point heads
in the BCE control are not trained point predictors.

## Data and protocol

The six-season dataset covers 2020–21 through 2025–26. It reuses the validated,
frozen whole-game partition in `../whole_game_shuffled/data_6seasons/seed_42`:
**5,393 train / 1,144 dev / 1,159 test games**. Every whole game stays in one
partition. No short-stint cutoff is applied; whole-game minutes include all
positive-duration participation and garbage time. No co-play matrices enter
this MLP.

Split seed is fixed at **42**. Initialization seeds **42,43,44** repeat each of
the three models: **nine fits**. Unlike the older three-split whole-game study,
these repetitions vary fitting initialization while keeping the same test games.
The existing preprocessing was fitted only on unique training player profiles;
it keeps all 507 columns. Input hashes, feature order, player/roster slots,
minute shares, final point totals and shuffled game identities are checked.

Training follows the prior whole-game batch-size convention: **64** games per
batch, Adam 0.001, fixed order, maximum 150 epochs, patience 20, min_delta 0.0001.
Dev outcome BCE selects checkpoints. All nine checkpoints are frozen and hashed
before test outcomes are loaded. Tests verify test-label isolation, input
alignment, exact minute pooling, permutation/padding invariance, gradients and
serialization.

## Measured results

Means across three training seeds on the fixed test partition:

| Model | Dev BCE | Test BCE | Test accuracy |
|---|---:|---:|---:|
| Requested: 507 + 32D, combined loss | 0.597023 | 0.590011 | 69.72% ± 0.23 pp |
| Same model, BCE only | **0.593553** | **0.582059** | **69.83% ± 0.30 pp** |
| IDs disabled, combined loss | 0.595683 | 0.587704 | 69.57% ± 0.22 pp |

The best stint loss did not improve this whole-game model. Against BCE-only,
combined increases test BCE by 0.007953 (paired game-bootstrap 95% interval
0.001175 to 0.014285). Accuracy changes by −0.115 pp, interval −1.150 to +1.007
pp. Identity adds only +0.144 pp over its disabled control, interval −0.575 to
+0.863 pp; its BCE change is also uncertain. Dev identity masking slightly
improves the combined model's BCE, consistent with no useful incremental ID
signal in this setup. These perturbations do not identify causal ability.

The earlier pooled MLP's seed-42 fit achieved 70.41% on these exact test games,
with a different architecture/protocol. It is an additional retrospective
reference, rather than the matched loss or identity control.

These experiments use **season-final statistics and actual full-game minutes**,
so they are retrospective, not pregame forecasting. Whole-game accuracy is not
directly comparable with stint accuracy. This test cohort was used in earlier
exploratory work; bootstrap intervals condition on fitted models and are not
adjusted for multiple comparisons.

## Run and artifacts

```bash
MPLCONFIGDIR=/tmp/whole_game_player_vectors_mpl .venv/bin/python -m unittest discover \
  -s experiments/whole_game_player_vectors/tests -v

MPLCONFIGDIR=/tmp/whole_game_player_vectors_mpl .venv/bin/python -u \
  -m experiments.whole_game_player_vectors.run
```

Three workers train one family each, using two TensorFlow threads per worker.
`--sequential` uses one process; `--no-test` leaves test outcomes pending.
Identical completed runs can resume. Changed configurations, source hashes,
vocabularies or frozen checkpoints are rejected, and partial runs are preserved.

Output: `outputs/shuffled_507_plus32/`. Each fit saves `best.keras` (probability
only), synchronized `best_multitask.keras`, vocabulary, initial vectors,
preprocessing, input/config hashes, histories, outcome/point predictions and dev
identity diagnostics. `frozen_models.json` records locked checkpoint hashes.

See [full results](outputs/shuffled_507_plus32/RESULTS.md),
[paired effects](outputs/shuffled_507_plus32/CI.json), and
[overview](outputs/shuffled_507_plus32/overview.png).

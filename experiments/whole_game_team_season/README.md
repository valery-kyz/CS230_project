# Compact whole-game model with independent team-season vectors

This experiment gives each **(NBA team ID, NBA season)** pair its own trainable
4D vector. For example, the Lakers in 2023–24 and the Lakers in 2024–25 have
different embedding rows. Regular-season and playoff games within the same
NBA season share a row. The player table remains global, with one 8D vector per
player across all six seasons and both home/away sides.

The change is:

```text
Before: team_vector = team_embeddings[team_id]
After:  team_vector = team_embeddings[(team_id, season)]
```

The composite lookup is saved as `season|NBA_team_id` in `team_vocabulary.json`.
The dictionary is fitted on training games only. An unseen pair maps to zero,
including a known franchise in a season absent from training.

## Model and comparison

All 507 fixed player statistics, normalized player-minute inputs, exact minute
pooling, 8D player vectors, and the small shared MLP remain in place. The 4D
team-season embedding is appended after player pooling, producing the same
12D team context and 48D ordered matchup features as before. This changes the
team lookup table; it does not introduce a separate residual scoring branch.

- Global control: **30** known franchise vectors, **18,198 parameters**.
- Requested model: **180** independent team-season vectors, **18,798 parameters**.
- Fixed shuffled split seed 42: **5,393 train / 1,144 dev / 1,159 test games**.
- Fresh fits for both variants, training seeds **42, 43, 44**: six fits total.
- Same 507 statistics, player IDs, minutes, preprocessing, targets, training order,
  and initialization of player embeddings, player encoder, comparison head, and
  learned home bias. Team table shapes intentionally differ.
- BCE plus the previously dev-selected kernel L2=**0.001**, embedding L2=1e-6,
  dropout 0.3. Adam 0.001, batch 64, at most 150 epochs, early-stopping patience 20.
- Checkpoints and model comparisons use dev BCE excluding regularization.
  All six checkpoints and their vocabularies freeze before final test evaluation.

Per-run dev diagnostics mask and permute team identities. Seasonal permutations
shuffle all 180 nonzero entries, mixing both teams and seasons; they measure
reliance on the supplied identities, not a within-season-only or causal effect.

Results are retrospective: inputs contain observed full-game minutes and
season-final statistics. This study does not establish pregame forecast quality;
its test cohort has already been used in earlier exploratory experiments. Separate
season vectors do not by themselves provide a learned vector for a future unseen
season.

## Observed results

Means across the three initialization seeds:

| Team vectors | Dev BCE | Test BCE | Test accuracy | Dev−train BCE gap |
| --- | ---: | ---: | ---: | ---: |
| One per franchise | **0.593307** | **0.584892** | 69.37% | 0.043588 |
| One per franchise-season | 0.595571 | 0.588908 | 69.77% | 0.049935 |

The global-team recipe remains selected by dev BCE. Independent seasonal vectors
increase accuracy by 0.403 percentage points, but their paired 95% game-bootstrap
interval [−0.260, +1.150] includes no change. Test BCE worsens by 0.004016, with
interval [+0.000777, +0.007416]. These intervals condition on the fitted models
and exclude training/model-selection uncertainty.

Seasonal identities influence predictions more: masking them changes dev
probabilities by 0.756 percentage points on average, versus 0.320 for global teams.
However, masking improves seasonal-model dev BCE by 0.001600. Along with the
larger train/dev gap, this suggests greater reliance on identity without useful
generalization in this experiment. The change is implemented and reproducible,
but it does not improve the primary BCE metric under the fixed training recipe.

[Full results](outputs/shuffled_team_season/RESULTS.md) ·
[Grouped metrics and paired effects](outputs/shuffled_team_season/CI.json) ·
[Overview](outputs/shuffled_team_season/overview.png)

## Reproduce

From the repository root, using the existing prepared six-season whole-game data:

```bash
MPLCONFIGDIR=/tmp/whole_game_small_team_mpl .venv/bin/python -m experiments.whole_game_team_season.run
MPLCONFIGDIR=/tmp/whole_game_small_team_mpl .venv/bin/python -m unittest discover -s experiments/whole_game_team_season/tests -v
```

Completed runs are verified and reused. Use a fresh `--output-dir` to retrain.
`--no-test` produces train/dev comparisons, and `--sequential` uses one fitting
worker. The default uses two workers, one per team-identity recipe. The runner
rejects incomplete fit matrices, changed frozen files, inconsistent player IDs,
scope-specific vocabulary drift, or mismatched shared initialization.

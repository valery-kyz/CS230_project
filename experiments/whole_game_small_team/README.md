# Compact whole-game MLP with learned player and team vectors

This experiment shrinks the previous whole-game network while retaining all 507 fixed
player statistics, observed individual player minutes, and small learned identities.
The model predicts a single final home-win probability with binary cross-entropy
(BCE) plus L2 regularization. It uses the existing six-season shuffled whole-game
dataset at `../whole_game_shuffled/data_6seasons/seed_42`.

The follow-up [team-season experiment](../whole_game_team_season/README.md) gives
each franchise a separate vector for each NBA season, with a matched global-team
control. The results below describe the original global-team experiment.

## Architecture

- **8D player embeddings** indexed by global NBA player ID; the same player uses the
  same vector across games, seasons, and home/away sides.
- Each player's 507 standardized statistics, 8D identity, and normalized minute share
  feed a shared **516→16→8** ReLU MLP.
- Exact minute-weighted pooling produces an 8D representation per team. Players with
  zero minutes and padded slots have no effect.
- A **4D team embedding**, indexed by global NBA team ID, is appended to that team's
  pooled player representation. The team vector is trained jointly by BCE.
- `[home, away, home−away, home×away]` feeds a shared **48→16→8→1** MLP with dropout
  0.3. Its forward-minus-reverse score plus a learned home bias passes through sigmoid.
- **18,198 parameters**, versus 311,810 in the previous 128D player MLP: 94.2% fewer.
  Player/team vocabularies have 1,091/30 known IDs; unknown IDs map to masked zero.

## Comparison and selection

The fixed partition contains **5,393 train / 1,144 dev / 1,159 test games**. It is
identical to the earlier whole-game experiments. Initialization seeds 42/43/44 use
that same partition. Team-disabled controls retain the same architecture and initial
weights, but receive zero team IDs throughout training and evaluation. Player IDs and
minutes stay available in both variants.

An initial six-fit comparison at kernel L2=0.0001 still showed early dev-loss minima.
The separate regularization study compared kernel L2=0.0001, 0.001, and 0.01, with
three seeds and both team variants: **18 fits**. Identity-table L2 remained 1e-6.
The follow-up grid was motivated by the initial **train/dev** curves. All follow-up
fits finished and checkpoint/vocabulary hashes froze before their test evaluation.
Both studies are retained; the overlapping light-regularization fits are repeats,
not additional independent evidence.

Adam uses learning rate 0.001, batch 64, fixed training order, at most 150 epochs,
and early stopping with patience 20/min_delta 0.0001. Checkpoints and kernel L2 are
selected by **dev BCE excluding regularization**. The team-disabled control for
the selected requested model uses the identical kernel penalty. Test performance
does not choose the configuration.

## Results

The dev-selected kernel penalty is **0.001**. Values are means across three fitted
seeds, not an ensemble; accuracy uses a 0.5 probability threshold.

| Recipe | Train BCE | Dev BCE | Test BCE | Test accuracy |
| --- | ---: | ---: | ---: | ---: |
| Small 8D players + 4D teams, L2=0.001 | 0.549720 | 0.593307 | 0.584892 | 69.37% |
| Identical model with teams disabled, L2=0.001 | 0.546430 | 0.596454 | 0.586804 | 69.46% |
| Earlier compact 32D player-only recipe | 0.556226 | 0.593553 | 0.582059 | 69.83% |

The team-vector BCE change is −0.001912, with paired 95% game-bootstrap interval
[−0.005217, +0.001461]; the accuracy change is −0.086 percentage points, interval
[−0.748, +0.605]. There is **no clear improvement from team identities** in this
experiment. Masking/shuffling those vectors on dev changes BCE by less than 0.0002
on average, also suggesting little useful reliance. The vectors do receive task
gradients and move from initialization; movement alone does not establish utility.

The selected model's dev−train BCE gap is 0.04359, versus 0.04763 in the prior 128D
MLP. The architecture is much smaller and predictive performance is comparable, but
overfitting remains. Stronger L2=0.01 narrows the gap further to 0.03828; its dev BCE
is worse, so it is not the selected recipe even though its observed test accuracy is
70.06%. The older compact 32D model remains slightly better on test. These recipe
comparisons change multiple choices and do not isolate model size alone.

All inputs and results are **retrospective**: profiles contain season-final stats,
and minutes are actual full-game participation. These are not pregame forecasts.
The same test cohort was used in earlier exploratory studies. The bootstrap
conditions on fitted seeds and excludes model-selection/training uncertainty.
A global team vector also averages across six seasons of changing rosters/coaches.

[Full sweep report](outputs/shuffled_small_team_regularization/RESULTS.md) ·
[Metrics and paired intervals](outputs/shuffled_small_team_regularization/CI.json) ·
[Overview](outputs/shuffled_small_team_regularization/overview.png) ·
[Initial six-fit report](outputs/shuffled_small_team/RESULTS.md)

## Reproduce

From the repository root, with the existing prepared data and TensorFlow environment:

```bash
.venv/bin/python -m experiments.whole_game_small_team.run --regularization-sweep
.venv/bin/python -m experiments.whole_game_small_team.run
.venv/bin/python -m unittest discover -s experiments/whole_game_small_team/tests -v
```

The first command resumes the 18-fit sweep, the second the initial six-fit study.
Use a fresh `--output-dir` to retrain; existing completed runs are verified and
reused. `--no-test` produces train/dev comparisons; `--sequential` limits fitting to
one worker. Default execution uses one worker per recipe. Each run saves its model,
training history, frozen vocabularies, predictions, calibration, and dev-only
player/team identity perturbation diagnostics.

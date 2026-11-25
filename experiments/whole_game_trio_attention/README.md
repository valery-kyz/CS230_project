# Teammate-trio attention on whole games

This experiment compares the existing six-season ridge-plus-pairwise-attention model with two teammate-trio corrections. It reuses the three saved shuffled splits and the saved chronological split. The pairwise models and their player projections stay frozen.

Every five-player stint adds its duration to the ten teammate trios it contains. The loader adds the durations over the whole game. It verifies the roster slots, uses all full-clock stints, and checks that the resulting trio seconds agree with the saved pairwise co-play.

For each player in an observed trio, a small MLP encodes the other two players as an unordered pair. One attention head weighs those pairs for the querying player. Minute-weighted pooling builds each team summary. A small shared scorer takes the home score minus the away score and adds the result to the frozen game's win logit.

| Arm | Trio attention prior |
|---|---|
| Frozen ridge + pairwise attention | Saved logits alone |
| Trio correction with equal prior | Equal starting weight for each supported trio |
| Trio correction with shared seconds | A starting weight proportional to the trio's observed time |

Both corrections start at zero and train on game winners with binary cross-entropy. The equal-prior experiment still uses learned query–key scores. It uses the same observed trio support as the seconds experiment. The frozen training logits use the original game-held-out ridge offsets and the frozen attention output from a model fitted on those training games. Development log loss selects each trained checkpoint.

The features use season-end player statistics and actual game rotations. This comparison describes completed games.

In the matched run, both trio corrections slightly reduced test log loss. The paired accuracy and log-loss intervals included zero on both splits. [Results and loss plots](outputs/matched/RESULTS.md)

## Run

Use a new output directory.

```sh
.venv/bin/python -m experiments.whole_game_trio_attention.run \
  --output-dir /tmp/whole-game-trio-attention
```

Pass `--attention-dropout 0.1` to drop 10% of the normalized trio attention weights during training. The retained weights use inverse-keep-probability scaling. Development and test predictions use the full attention weights. The default of zero reproduces the original experiment.

The 10% run used the same three shuffled splits and one chronological split. Its paired test accuracy and log-loss intervals versus 0% dropout span zero for both trio variants. [Direct dropout comparison](outputs/dropout_010/DROPOUT_COMPARISON.md)

The output contains per-seed checkpoints and predictions, a combined results table, uncertainty intervals from resampling whole games, and loss plots for each split protocol.

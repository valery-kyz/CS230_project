# Opponent-only co-play attention

This Keras ablation compares two opponent-only fits with the saved ridge,
two-stage co-play attention, and ridge plus two-stage attention baselines.
The opponent-only variants use cross-team attention directly after the player
projection. One predicts the winner on its own, and the other learns a correction
to the fixed ridge score.

The cross-team overlap matrix contains observed seconds on court together. Its
rows are home players and its columns are away players. Home queries attend to
away players. The reverse direction uses the transposed matrix. Team pooling
still uses each player's share of official minutes.

Run from the repository root with the experiment environment installed.

```bash
PYTHONPATH=project_demo .venv/bin/python -m experiments.whole_game_opponent_only.run \
  --reference project_demo/artifacts/fresh_keras_20261124T200940Z/results/opening-fill/9_seasons \
  --output-dir experiments/whole_game_opponent_only/artifacts \
  --seeds 42 43 44
```

The experiment reuses the reference splits and preseason profiles with season-end
fallback. The default fits use Adam at `0.001`, batches of 64, up to 150 epochs,
and patience of 20 epochs. Validation log loss selects each checkpoint. The
comparison reports winner accuracy and log loss on the same held-out games.
Observed minutes and overlap make this a retrospective analysis of completed games.

Read `summary.json` in the output directory for pooled results and
`seed_42/comparison.json`, `seed_43/comparison.json`, and `seed_44/comparison.json`
for individual runs.

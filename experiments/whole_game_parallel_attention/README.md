# Parallel teammate and opponent attention

Project each player profile once. Teammate and opponent attention each read
those same projected player states and use their respective observed overlap
matrices. Average the two outputs for each player with 50/50 weights, then pool
players by their shares of official minutes and score the team matchup. The two
attention blocks and scorer have the same parameter count as the sequential
Keras reference.

Train one standalone winner model and one model that adds a learned attention
correction to the fixed ridge score. Compare each with its saved sequential Keras
counterpart on the same nine-season splits and opening profiles with season-end
fallback. This retrospective experiment uses actual minutes and overlap from
completed games. Adam uses a learning rate of 0.001, batches of 64, and a cap of
150 epochs. Validation log loss selects checkpoints with 20 epochs of patience.
Winner accuracy and log loss use the same 590 held-out games per seed.

Run from the repository root.

```bash
PYTHONPATH=project_demo .venv/bin/python -m experiments.whole_game_parallel_attention.run \
  --reference project_demo/artifacts/fresh_keras_20261124T200940Z/results/opening-fill/9_seasons \
  --output-dir experiments/whole_game_parallel_attention/artifacts \
  --seeds 42 43 44
```

The output directory contains means across the seeds in `summary.json` and individual
results in `seed_42/comparison.json`, `seed_43/comparison.json`, and
`seed_44/comparison.json`. Each new model directory has its checkpoint, loss
curve, and predictions.

## Results

Mean held-out performance across the three shuffled seeds.

| Model | Winner accuracy | Win log loss |
| --- | ---: | ---: |
| Ridge | 68.87% | 0.5974 |
| Sequential attention | 72.82% | 0.5221 |
| Parallel attention | 68.81% | 0.5835 |
| Ridge + sequential attention | 72.99% | 0.5136 |
| Ridge + parallel attention | 69.27% | 0.5790 |

Sequential attention had higher winner accuracy and lower log loss in all three
seeds, both on its own and as a ridge correction. Both architectures have
43,714 trainable neural parameters. This comparison tests direct opponent
routing together with the fixed 50/50 merge.

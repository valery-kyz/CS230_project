# Time-weighted teammate pair MLP

For each player, score every eligible teammate pair in that player's
direction. A 64 → 43 → 32 MLP reads the two projected player vectors and
returns a 32-dimensional message. Average those messages using the pair's
share of observed overlap for that query.

$$
m_i = \frac{\sum_{j\in E_i}t_{ij}\,\mathrm{MLP}([z_i,z_j])}
                 {\sum_{j\in E_i}t_{ij}}
$$

The eligible set follows the original teammate block, including the
player's self entry. The MLP uses 4,203 parameters in place of the original
attention projections' 4,224. The teammate residual and normalization,
feed-forward layer, opponent attention, individual-minute pooling, and
frozen ridge scoring follow the original architecture.

Train the game correction with winner BCE. The runs use the archived
nine-season shuffled whole-game splits, opening profiles with season-end
fallback, and seeds 42–44. Validation winner log loss selects the checkpoint.
Evaluate the original saved model, the fresh original-architecture control,
and the pair MLP on paired test games. This is a retrospective comparison with
observed co-play. The replacement changes both the pair messages and the
weights used to combine them.

Run from the repository root.

```bash
EXP=experiments/whole_game_teammate_pair_mlp/artifacts
PYTHONPATH=project_demo .venv/bin/python -m experiments.whole_game_teammate_pair_mlp.run train --output-dir "$EXP"
PYTHONPATH=project_demo .venv/bin/python -m experiments.whole_game_teammate_pair_mlp.run compare --output-dir "$EXP"
```

The output includes the three checkpoints, loss curves, paired predictions,
and `summary.json` with game-cluster uncertainty intervals.

## Results

Each seed has 590 matched test games.

| Teammate model | Validation log loss | Test accuracy | Test log loss |
| --- | ---: | ---: | ---: |
| Original learned attention, archived checkpoint | 0.4914 | 72.99% | 0.5136 |
| Original learned attention, fresh control | 0.4955 | 71.92% | 0.5269 |
| Time-weighted pair MLP | 0.5126 | 71.98% | 0.5248 |

Against the fresh control, the time-weighted pair MLP gained 0.06 percentage
points and reduced test log loss by 0.0021. The paired 95% intervals were
−1.48 to +1.67 points for accuracy and −0.0177 to +0.0128 for log loss. Both
test differences were small relative to the intervals. The archived
attention model still has the highest test accuracy and lowest log loss
of the three.

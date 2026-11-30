# Teammate-pair attention trained with game-winner BCE

The frozen ridge model supplies the baseline win logit. The experimental
attention branch learns a correction using the existing player profiles,
individual minutes, and observed rotations. It trains only on the binary
game-winner label.

In teammate attention, add three terms for each eligible pair.

$$
s_{ij}^{(h)} = \sqrt{8}\,\hat q_i^{(h)\top}\hat k_j^{(h)}
 + \log\!\left(\frac{t_{ij}}{\sum_{k\in E_i}t_{ik}}\right)
 + 2\tanh\!\left(g(z_i\odot z_j, |z_i-z_j|)\right)
$$

The first term uses unit query and key vectors. The second is the observed
shared-time adjustment over eligible teammates. The third comes from a
16-unit MLP on the two projected, layer-normalized player profiles. The bias is symmetric, shared
across heads, initialized to zero, and bounded between −2 and +2. It applies to
distinct teammate pairs. The learned value is in attention-logit units.

The experiment uses the archived nine-season shuffled splits, opening
profiles with season-end fallback, and seeds 42–44. The matched control uses
the same normalized teammate attention and shared-time adjustment. Include
the original ridge + co-play hybrid as a reference. Validation winner log
loss selects checkpoints. Test games are paired by ID, with repeated games
clustered across seeds for the uncertainty interval.

Run from the repository root.

```bash
EXP=experiments/whole_game_pair_attention/artifacts
PYTHONPATH=project_demo .venv/bin/python -m experiments.whole_game_pair_attention.run train --output-dir "$EXP"
PYTHONPATH=project_demo .venv/bin/python -m experiments.whole_game_pair_attention.run summarize --output-dir "$EXP"
```

The output includes each saved model, loss curve, and test predictions.
`summary.json` compares all three checkpoints and measures the effect of
turning off the trained pair term on validation games.

## Results

The table averages three matched splits with 590 test games per seed.

| Model | Validation log loss | Test accuracy | Test log loss |
| --- | ---: | ---: | ---: |
| Original ridge + co-play | 0.4914 | 72.99% | 0.5136 |
| Normalized teammate attention | 0.5139 | 71.98% | 0.5303 |
| Normalized teammate attention with learned pair bias | 0.5077 | 73.05% | 0.5240 |

Against the matched normalized control, the pair bias improved test accuracy
by 1.07 percentage points and log loss by 0.0063. The paired 95% intervals
were −0.44 to +2.58 points for accuracy and −0.0228 to +0.0096 for the
log-loss change. The original hybrid had the lowest log loss.

Disabling the pair term inside each trained checkpoint changed the top
recipient in 16.2% of eligible teammate attention rows and moved validation
win estimates by 1.21 percentage points on average. Validation log loss
moved from 0.5077 to 0.5074. With the pair term active, no eligible teammate
row with multiple keys assigned over 99% of its weight to one key.

# Observed stint-point bias during game-model training

This experiment fits the original Keras ridge + teammate → opponent model
with game-winner BCE. During training, the teammate block receives an
adjustment derived from the same game's recorded stint points.

For each distinct teammate pair, sum the team's scoring margin over the stints
of at least 20 seconds in which both players appear. A +3 stint contributes +3
to each on-court home pair and −3 to each on-court away pair. This is the
scoring margin observed while the pair shared the court. Divide it by the
training standard deviation of observed pair margins and clip the result
to the interval [−5, 5].

The original attention adds the log of the pair's share of eligible overlap
to its learned score. Multiplying a teammate overlap $t_{ij}$ by
$\exp(b_{ij})$ adds $b_{ij}$ to that attention score, up to a row constant
that cancels in softmax. The training runner uses that equivalence to fit
the original architecture. Validation, test, and the exported checkpoint
use the ordinary game inputs. The same-game points can provide a shortcut
during fitting, so the evaluation measures whether any benefit transfers
when those points are unavailable.

The fresh control uses ordinary game inputs throughout. Both fits use the
archived nine-season opening-with-fallback data, shuffled whole-game splits,
seeds 42–44, and validation winner log loss for checkpoint selection.

Run from the repository root.

```bash
EXP=experiments/whole_game_stint_point_bias/artifacts
PYTHONPATH=project_demo .venv/bin/python -m experiments.whole_game_stint_point_bias.run train --output-dir "$EXP"
PYTHONPATH=project_demo .venv/bin/python -m experiments.whole_game_stint_point_bias.run analyze --output-dir "$EXP"
```

The output contains the training-point counts and scale, separate loss
curves and checkpoints, test predictions, and a paired comparison in
`summary.json`.

## Results

Each seed uses 590 matched test games.

| Training setup | Clean validation log loss | Test accuracy | Test log loss |
| --- | ---: | ---: | ---: |
| Fresh original ridge + co-play control | 0.4955 | 71.92% | 0.5269 |
| Original model with a training-only stint-point bias | 0.5935 | 68.87% | 0.5974 |

The paired accuracy difference was −3.05 percentage points, with a 95%
game-cluster interval of −5.01 to −1.07. Test log loss increased by 0.0705.
The archived original hybrid scored 72.99% accuracy and 0.5136 log loss on
these test splits.

The point-biased fits averaged 92.36% training accuracy at the last epoch.
Clean validation selected epoch zero in all three runs, so the exported
checkpoint scored the games using the frozen ridge baseline. Even the
best trained epochs averaged 0.6636 validation log loss. The points helped
the model fit games while the information was present, and the gain did
not transfer to ordinary inputs.

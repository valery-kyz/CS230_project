# Stint supervision for game winner prediction

The game model is the archived Keras ridge + co-play hybrid. The experimental
head reads the same 32-dimensional player projection as the win model. It
predicts a signed rate for each unordered teammate pair. For each stint, it
adds the ten home pair scores and subtracts the ten away pair scores. The
observed stint provides one margin target for that combined prediction.

Use stints of at least 20 seconds from training games. A ridge baseline
predicts the margin from the ten players' additive profiles using five
cross-fitting folds grouped by whole game. The auxiliary target is observed
margin minus that baseline's prediction. Divide the residual error by
`sqrt(max(stint_minutes, 1))` and its training standard deviation before
applying a Huber loss with a threshold of 1.5.

The loss is game-winner BCE plus the weighted stint Huber loss. Compare a fresh
BCE-only fit with auxiliary weights of 0.02 and 0.10. Use the same nine-season
archived splits, opening profiles with season-end fallback, frozen ridge
offsets, and seeds 42–44. Select each checkpoint and the better positive
auxiliary weight by validation winner log loss. Evaluate the chosen weight
and the fresh control on the matched test games. The paired interval
resamples test games, grouping repeated game IDs across seeds.

Validation, test, and exported Keras models receive only the standard game
inputs. The observed rotations make this a retrospective comparison. Test
win performance measures the value of the extra training signal. Individual
pair coefficients would require separate validation against stint outcomes.

Run from the repository root.

```bash
EXP=experiments/whole_game_stint_aux/artifacts
PYTHONPATH=project_demo .venv/bin/python -m experiments.whole_game_stint_aux.run train --output-dir "$EXP"
PYTHONPATH=project_demo .venv/bin/python -m experiments.whole_game_stint_aux.run evaluate --output-dir "$EXP"
```

The output includes training target counts, candidate loss curves, exported
checkpoints, validation predictions, test predictions for the two selected
arms, and `summary.json`.

## Results

| Training configuration | Validation log loss | Test accuracy | Test log loss |
| --- | ---: | ---: | ---: |
| Fresh BCE-only control | 0.4955 | 71.92% | 0.5269 |
| Stint auxiliary, weight 0.02 | 0.4982 | 71.41% | 0.5251 |
| Stint auxiliary, weight 0.10 | 0.5060 | | |

Validation selected 0.02 among the positive weights, and the BCE-only
control had the lowest validation loss overall. Test results average 590
games per seed. The auxiliary minus BCE-only difference was −0.51 percentage
points in accuracy (95% interval −1.98 to +0.98) and −0.0019 in log loss
(−0.0147 to +0.0106). The archived hybrid scored 72.99% and 0.5136 on these
same test splits.

At weight 0.02, average training-stint Huber loss was 0.4783 compared with
0.4789 for predicting zero residual. The tested auxiliary head learned
little beyond the additive margin baseline under this objective.

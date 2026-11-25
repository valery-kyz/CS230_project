# Transfer whole-game attention to five-on-five stints

This experiment freezes the historical six-season ridge-plus-attention checkpoint and tests whether its player representations help predict stint margins. The whole-game and stint splits use the same chronological game boundaries. The whole-game checkpoint saw only its training games during fitting and used development games for selection. Each stint profile uses the frozen whole-game transformation of its 507 features.

All ten players share the full stint, so within each attention row the five available players receive the same overlap prior. Learned query and key scores can still change those weights. The frozen backbone returns one 32-dimensional summary per team.

| Comparison | Representation used by the stint scorer |
|---|---|
| Context-aware ridge | Player averages and starting game state from the existing experiment |
| Random frozen attention | Identical attention architecture, randomly initialized and frozen |
| Whole-game projection only | The trained 507 → 32 player projection with team means |
| Frozen blocks with uniform attention | Trained projections, value transformations, and feed-forward layers with equal attention weights |
| Frozen learned attention | Trained projections and both complete attention blocks |

Each neural arm uses the same small, signed 128 → 32 → 16 → 1 readout. It consumes both team summaries, their difference, and their coordinate products. Its rate corrects contextual ridge, then multiplying by stint minutes gives the predicted point margin. Training uses game-held-out ridge offsets and duration-aware Huber loss on every positive-duration training stint, including ties. The readouts select their best trained epoch on the development games.

The zero-shot comparison applies the original whole-game hybrid winner score to five-on-five inputs. It reports sign accuracy among decided stints. The experiment uses retrospective season-end profiles and realized stint duration.

## Test results

The readouts train on 195,081 stints and evaluate on 18,693 stints from 591 later games. Stint winner accuracy uses the 14,821 non-tied test stints.

| Model | Seed 42 winner accuracy | Seed 43 winner accuracy |
|---|---:|---:|
| Whole-game hybrid applied directly | 54.77% | 54.77% |
| Context-aware ridge | 56.10% | 56.10% |
| Random frozen attention | 56.16% | 56.05% |
| Whole-game projection only | 56.08% | 56.11% |
| Frozen blocks with uniform attention | 55.98% | 55.91% |
| Frozen learned attention | 56.03% | 55.95% |

Frozen learned attention and context-aware ridge both have test margin errors of about 2.37 points. Paired intervals for learned attention versus ridge and versus uniform attention included zero for both winner accuracy and margin MAE in both seeds.

[Seed 42 results](outputs/chronological/seed_42/RESULTS.md) · [Seed 43 results](outputs/chronological/seed_43/RESULTS.md)

## Run

Use a new output directory. The command expects the historical whole-game checkpoint and the context-ridge offsets from the stint system improvements experiment.

```sh
.venv/bin/python -m experiments.whole_game_stint_transfer.run \
  --output-dir /tmp/whole-game-stint-transfer
```

The default fits two readout seeds, 42 and 43, on the same frozen whole-game checkpoint. Per-seed files include development and test predictions, checkpoints, loss curves, results by duration, and paired intervals resampling test games.

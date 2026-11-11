# Models

Both MLPs use 507 season-end player features for retrospective analysis:

- `whole_game/`: pools players by actual minutes played to predict the game winner.
- `stints/`: mean-pools five players per team, adds starting margin/time, and predicts who outscores the opponent in a non-tied stint.

Each model contains `network.py`, default settings in `config.json`, and `diagram.png`.

Run from `project/`, using a fresh output directory:

```bash
python -m models.train --model whole_game --data-dir data/processed/whole_game --output-dir models/whole_game/outputs/run1
python -m models.train --model stints --data-dir data/processed/stints --output-dir models/stints/outputs/run1
```

Training selects the lowest validation BCE and saves `best.pt`, `config.json`, `metrics.json`, `history.csv`, and `loss.png`. Metrics are Accuracy and Binary Cross-Entropy (BCE), with a constant baseline.

Evaluate a saved checkpoint:

```bash
python -m models.evaluate --checkpoint models/whole_game/outputs/reference/best.pt --data-dir data/processed/whole_game --split dev
```

Use `--split test` for a final evaluation. See [reference results](../docs/results.md).

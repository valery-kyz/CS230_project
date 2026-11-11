Two small models using the same 507 season-end player features:

- **Whole game:** actual minutes weight each player's contribution; predict the game winner.
- **Stints:** mean-pool five players per side, add starting margin/time, and predict which side outscores the other during a non-tied stint.

Install from the repository root, then run the remaining commands from `project/`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd project
```

## Train

```bash
python -m models.train --model whole_game --data-dir data/processed/whole_game --output-dir models/whole_game/outputs/run1
python -m models.train --model stints --data-dir data/processed/stints --output-dir models/stints/outputs/run1
```

Defaults are in each model's `config.json`. Training reads only train/dev and saves `best.pt`, `config.json`, `metrics.json`, `history.csv`, and `loss.png`. Use a new output directory for each run.

```bash
python -m models.evaluate --checkpoint models/whole_game/outputs/reference/best.pt --data-dir data/processed/whole_game --split dev
```

Use `--split test` only for a final evaluation. Model `forward()` returns logits; `torch.sigmoid(logits)` gives probabilities. `models.train.load_model(path)` restores a checkpoint.

## Download and prepare

The collectors resume from local caches; rerun to retry failures. No download is needed to use the included local data.

Optional collection modes and migration tools are archived in the Git-ignored `debug/` folder.

```bash
python -m download.profiles
python -m download.stints --include-playoffs
python -m download.boxscores
python -m data_pipeline.prepare --model whole_game --output-dir data/processed/whole_game_rebuilt
python -m data_pipeline.prepare --model stints --output-dir data/processed/stints_rebuilt
```

See [data layout](project/data/README.md), [method](project/docs/method.md), and [reference results](project/docs/results.md).

## Player input features

![Player capability groups, including synergy features](project/docs/diagrams/player_input_features.png)

## Model diagrams

![Whole-game MLP](project/models/whole_game/diagram.png)

[Whole-game vector diagram](project/models/whole_game/diagram.svg)

![Stint MLP](project/models/stints/diagram.png)

[Stint vector diagram](project/models/stints/diagram.svg)

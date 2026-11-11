# Data pipeline

Build model datasets from `data/raw/`:

- `prepare.py`: joins season-end player profiles to games/lineups and creates chronological, game-grouped splits.
- `features.py`: cleans features and fits imputation, clipping, and scaling on training profiles only.

Run from `project/`:

```bash
python -m data_pipeline.prepare --model whole_game --output-dir data/processed/whole_game_rebuilt
python -m data_pipeline.prepare --model stints --output-dir data/processed/stints_rebuilt
```
Stint data excludes ties, intervals shorter than 60 seconds, and heuristic garbage time.

Outputs contain train/dev/test NPZs.

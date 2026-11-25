# Data pipeline

Build model datasets from `data/raw/`:

- `prepare.py`: joins season-end player profiles to games/lineups and creates chronological, game-grouped splits.
- `features.py`: cleans features and fits imputation, clipping, and scaling on training profiles only.

Run from `project/`:

```bash
python -m data_pipeline.prepare --model whole_game --output-dir data/processed/whole_game_rebuilt
python -m data_pipeline.prepare --model stints --output-dir data/processed/stints_rebuilt
```
Stint preparation keeps every source stint by default, including intervals shorter
than 60 seconds, ties (target `0.5`), and heuristic garbage time. Malformed source
data cause an error instead of silently dropping rows. Use `--stint-policy filtered`
only to reproduce the previous exclusions; `--min-seconds` applies only to that policy.

For the six-season workflow, run from the repository root:

```bash
.venv/bin/python -m project.data_pipeline.six_seasons prepare-stints
```

This writes to `project/data/processed/stints_6seasons_unfiltered/` by default,
preserving the existing filtered dataset. Preparation records source, retained,
and excluded stint counts in `summary.json`; the all-stints policy requires zero
excluded stints.

Outputs contain train/dev/test NPZs.

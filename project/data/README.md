# Data

```text
raw/
  profiles/     # profiles.parquet and feature_manifest.json
  stints/       # nba_games.parquet and nba_5v5_stints.parquet
  boxscores/    # player_game_stats.parquet and player_game_games.parquet
processed/
  whole_game/   # train/dev/test NPZs, aligned row audits, preprocessing
  stints/       # train/dev/test NPZs, aligned row audits, preprocessing
```

Copy/upload source tables into `raw/`, or use the three download commands in the main README. Each rebuilt dataset requires a fresh output directory.

`feature_plan.json` fixes the 507-feature order and the 592-field source universe used to calculate missingness. `splits.json` fixes chronological cutoffs and the saved whole-game cohort exclusions. Update the split dates when collecting different seasons. The excluded whole-game IDs preserve the earlier comparison cohort; the MLP does not consume stint interactions.

NPZ shapes: whole-game players `(N, P, 507)` with minute weights `(N, P)`; stint players `(N, 5, 507)` with starting context `(N, 2)`. Whole-game padding has zero minutes. Every `_audit.parquet` row corresponds to the same NPZ row.

Legacy experiment-only audit columns are archived in `debug/legacy_audits/`.

Large raw/prepared files are kept locally and ignored by Git. Raw provenance is recorded in `raw/provenance.json`. No generated predictions or duplicate caches are stored in model outputs.

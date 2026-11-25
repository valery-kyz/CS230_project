# Strictly longer than 60 seconds

Rerun the current three-season, 120-feature additive/matchup comparison after removing stints whose duration is **≤60 seconds**. This is stricter than an inclusive 60-second cutoff.

Keep the original random whole-game and chronological whole-game partitions, three seeds (42–44), BCE targets (0/.5/1), batch size 1024, neural L2 .001 and training settings. Refit normalization on unique profiles referenced by retained TRAIN rows. Reuse the predeclared parent chronological-TRAIN-only 120 feature columns to isolate filtering. No player or team identity embeddings are added.

Target seasons: 2023–24, 2024–25, 2025–26. Inputs are previous-season regular-season player statistics. This rerun does not expand the cohort to six seasons.

```sh
.venv/bin/python -m experiments.stints_curated_gt60.prepare
.venv/bin/python -m unittest experiments.stints_curated_gt60.test_prepare
.venv/bin/python -m experiments.stints_curated_gt60.run
.venv/bin/python -m experiments.stints_curated_gt60.report
```

Preparation refuses an existing dataset; use `prepare --verify` to audit it. Completed fits can be resumed only with identical source/data/configuration hashes. All 42 fits and DEV-only model choices are frozen globally before TEST inference. The report compares old and new models on identical retained TEST row IDs, and exports exact-candidate controls and duration buckets.

[Results](outputs/comparison/RESULTS.md) · [Data verification](data/verification.json)

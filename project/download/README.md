# Download

Collect NBA data for the 2023–24, 2024–25, and 2025–26 seasons.

- `profiles.py`: season-end player features; `catalog.py` defines the API queries.
- `stints.py`: five-player lineups, stint scoring, and starting score/time.
- `boxscores.py`: individual minutes, points, and starting-player roles.

Run from `project/`, with stints collected before box scores:

```bash
python -m download.profiles
python -m download.stints --include-playoffs
python -m download.boxscores
```

Files are saved under `data/raw/`.

## Expand to six seasons with integrity checks

Run the following from the **repository root**, using the existing environment.
This adds 2020–21, 2021–22, and 2022–23 to the existing three seasons. It does
not train a model. Run one command at a time and continue only after `PASS`.

```bash
.venv/bin/python -m project.data_pipeline.six_seasons init
.venv/bin/python -m project.data_pipeline.six_seasons profiles
.venv/bin/python -m project.data_pipeline.six_seasons stints
.venv/bin/python -m project.data_pipeline.six_seasons boxscores
.venv/bin/python -m project.data_pipeline.six_seasons verify-raw
.venv/bin/python -m project.data_pipeline.six_seasons prepare-stints
.venv/bin/python -m project.data_pipeline.six_seasons prepare-whole-game
.venv/bin/python -m project.data_pipeline.six_seasons verify-prepared
```

Alternatively, `...six_seasons all` executes these stages in order and stops
on the first failure. Download stages reuse successful caches and games. Rerun
the failed individual stage after resolving an error. Completed prepared data
are verified before reuse. If an interrupted preparation leaves an incomplete
folder, use a fresh destination, for example
`...six_seasons prepare-stints --output-dir project/data/processed/stints_6seasons_retry`.
The final check uses the prepared directories recorded by the successful stages.

The runner checksum-verifies the initial raw-data copy and checks the original
source tables and reports for changes at every stage. Expanded raw data live in
`project/data/raw_6seasons/`, prepared data in
`project/data/processed/{stints,whole_game}_6seasons/`, and logs, hashes, and
reports in `project/data/integrity/six_seasons/`. Initialization refuses an
existing raw destination that was not created by this runner.

Raw checks require all twelve season/phase combinations, complete profile
collection, every discovered game, consistent IDs and joins, non-overlapping
stints, correct scores and player minutes, exact player profiles, and the fixed
feature plan. The discovery inventory proves coverage against the NBA API's
returned game list; it is not an independent historical schedule audit. Known
rotation coverage gaps and unused historical box scores are listed separately
in the report rather than described as complete rotation coverage.

If the only remaining stint failures are `No valid exact 5-vs-5 intervals
reconstructed`, and box scores have been collected with the standalone
downloader, finalize the existing downloads without making network requests:

```bash
.venv/bin/python -m project.data_pipeline.six_seasons finalize-downloads
```

This performs the full raw-data checks and independently reconstructs the
missing games from their cached rotation responses. A game can be excluded only
if it still has no valid exact-five-player interval and its recorded failure is
the specific reconstruction error. Missing caches, network errors, other
failures, and games that can now be reconstructed block finalization. Exclusions
and source-response checksums are saved in `stints/source_game_exclusions.json`;
the failure CSV, all Parquet tables and all caches are preserved. The current
builders share the games master, so these excluded games are absent from both
model datasets, even when an unused whole-game box score is available. Adding
such games to a separate whole-game cohort requires an independent metadata
rebuild and is not part of this workflow. The verifier requires discovery to
equal completed games plus the proven exclusions, and rechecks the cache hashes
and reconstruction when an exclusion audit is present.

Successful finalization writes the missing collector receipts and
`raw_verified.json`. Continue with the two prepare stages and `verify-prepared`.

If an optional defensive query returns conflicting team rows with no unique
all-team aggregate, only that player's defensive family rows are omitted. Their
defensive metrics remain missing, and all other valid players are retained.
No team percentages are averaged. These cases are recorded by exact season,
phase, family and player in `profiles/source_row_exclusions.json`, the collection
report and feature manifest; affected profiles have `meta_profile_complete=false`.
Required queries and other ambiguous query groups still fail the integrity gate.

Prepared checks reconstruct every eligible example and player vector from raw
data, refit preprocessing on training profiles only, and validate targets,
weights, array alignment, and date/game separation across all partitions.
Inspecting test tensors for integrity does not evaluate a model on the test set.
The frozen split dates put all three added seasons into training, retaining the
later validation/test periods. A successful final check writes `ready.json`.

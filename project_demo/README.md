# NBA Lineup Demo

A standalone Keras demo for completed NBA games. The `reproduction/` bundle
contains the five saved fits of the final Ridge + co-play model and 100 prepared
game inputs.

## Quick start

Run from `project_demo/`. The demo was tested with Python 3.13.13 on Apple Silicon.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the final model

Choose a game ID from
[`reproduction/examples/answers.csv`](reproduction/examples/answers.csv), then run:

```bash
python -m nba_lineup_demo.report_replay --game-id 0022600001
```

The command loads five saved Ridge + co-play fits and averages their win
probabilities. For a new game, use `--input path/to/game.npz` instead. The file
must contain normalized `home` and `away` player arrays `(15, 507)`, two
minute-share arrays `(15,)`, and `home_coplay`, `away_coplay`, and
`cross_coplay` arrays `(15, 15)` in seconds. A future game needs projected
minutes and co-play time. The 100 supplied inputs use recorded rotations from
completed games; outcomes appear only in the separate CSV index.

To export the saved model and examples again from the original local archive:

```bash
python -m nba_lineup_demo.report_export --source-repo .. --output artifacts/model_demo
```

The synthetic fixture runs preparation, training, evaluation, inspection, and
single-game inference without NBA data. It fits ridge and runs two training
epochs for each attention model.

```bash
mkdir -p artifacts
fixture_dir=$(mktemp -d artifacts/fixture.XXXXXX)
python -m tests.fixtures --output-dir "$fixture_dir"
python -m nba_lineup_demo prepare --raw-dir "$fixture_dir/raw_9seasons" --output-dir "$fixture_dir/data"
python -m nba_lineup_demo train --epochs 2 --data-dir "$fixture_dir/data" --output-dir "$fixture_dir/run"
python -m nba_lineup_demo evaluate --run-dir "$fixture_dir/run"
python -m nba_lineup_demo inspect --run-dir "$fixture_dir/run" --game-id 0000000001
python -m nba_lineup_demo predict --bundle "$fixture_dir/run/coplay_attention" --input "$fixture_dir/game.json"
```

Use a separate, unused output directory for each preparation or training run.
An empty directory is fine. Run `python -m unittest discover -s tests` for the
test suite.

## Earlier shuffled experiment

Use nine seasons of completed games from 2017–18 through 2025–26. Look up each
player's 507-feature opening profile from the preceding regular season. When that
profile is missing, use the current season's final profile for the game's phase.
All models use actual minutes. Both attention models also use observed teammate
and opponent overlap from stints. These inputs describe games that have been played.

### Get the experiment data

This earlier comparison uses three collected snapshots. With the original workspace
available, point directly to these directories from `project_demo/`.

```bash
raw_dir=../project/data/raw_9seasons
recent_profiles=../project/data/raw_6seasons/profiles
```

The raw snapshot has the game, stint, and box-score tables and the prior
regular-season profiles from 2016–17 to 2024–25. The stint directory also has
`source_game_exclusions.json`, which records the exclusions used for the reported
game cohort. The recent supplement supplies playoff profiles from 2020–21 through
2025–26 and regular-season profiles for 2025–26. The older supplement under
`$raw_dir/ta_protocol/playoff_profiles` supplies playoff profiles from 2017–18
through 2019–20. Each profile directory has `profiles.parquet` and
`feature_manifest.json`.

For a standalone copy, copy the following files from the original workspace or
an archive of the same snapshots. Set `source_repo` to the directory containing
`project/data/`. The snapshot can be copied to another machine with the demo.

```bash
source_repo=/absolute/path/to/project_data_scraper
source_raw="$source_repo/project/data/raw_9seasons"
source_recent="$source_repo/project/data/raw_6seasons/profiles"
raw_dir=data/snapshots/raw_9seasons
recent_profiles=data/snapshots/recent_profiles

for section in profiles stints boxscores ta_protocol/playoff_profiles; do
  mkdir -p "$raw_dir/$section"
  cp "$source_raw/$section/"*.parquet "$raw_dir/$section/"
done
cp "$source_raw/profiles/feature_manifest.json" "$raw_dir/profiles/"
cp "$source_raw/stints/source_game_exclusions.json" "$raw_dir/stints/"
cp "$source_raw/ta_protocol/playoff_profiles/feature_manifest.json" \
  "$raw_dir/ta_protocol/playoff_profiles/"
mkdir -p "$recent_profiles"
cp "$source_recent/profiles.parquet" "$source_recent/feature_manifest.json" "$recent_profiles/"
```

The [download guide](nba_lineup_demo/download/README.md) covers collecting a
fresh primary snapshot. The opening-profile fallback also needs the two
supplemental snapshots above. Use the archived inputs to reproduce this earlier
comparison.

### Run the comparison

Run after setting `raw_dir` and `recent_profiles` with either setup above.
Choose a new comparison output path each time.

```bash
python -m nba_lineup_demo compare \
  --raw-dir "$raw_dir" \
  --profile-dir "$recent_profiles" \
  --profile-dir "$raw_dir/ta_protocol/playoff_profiles" \
  --output-dir artifacts/comparison
```

The demo sets TensorFlow to four CPU threads per operation for training and
scoring. Each new training run records the setting as
`tensorflow_intra_op_threads` in `run.json`.

This run uses seeds 42–44, batch size 64, and Adam at `0.001`. For each seed,
whole games from the latest three seasons are shuffled into 2,745 training,
582 validation, and 590 test games. Older games enter training only, bringing it
to 10,267 games. The pipeline fits normalization on the shared recent training
games and selects attention checkpoints by validation log loss. The
`comparison.json` file contains the mean and per-seed test results.

| Model | Winner accuracy | Win log loss |
| --- | ---: | ---: |
| Ridge | 68.87% | 0.5974 |
| Co-play attention | 72.82% | 0.5221 |
| Ridge + co-play attention | **72.99%** | **0.5136** |

These are archived means across the three matched shuffled splits. The archived
ridge + co-play checkpoints reproduce with four threads for seeds 42 and 43
and three for seed 44. With four threads on all three splits, a fresh fit of
the same hybrid reached **73.11% test accuracy** and **0.5099 test log loss**.
For a shorter training check, use a fresh output directory and add
`--seeds 42 --epochs 2`. To repeat the
broader study, add `--training-seasons 3 6 9 --profile-timing opening-fill season-end`.

## Show one game

After the main comparison finishes, use its seed 42 run to score all three
models on the shared test set and inspect the hybrid on one held-out game.

```bash
run=artifacts/comparison/opening-fill/9_seasons/seed_42/run
python -m nba_lineup_demo evaluate --run-dir "$run"
python -m nba_lineup_demo inspect --run-dir "$run" --model ridge_coplay_attention \
  --game-id 0022301098 --player-id 1641708
```

`selected_player.profile` identifies the season and phase of the fallback
profile used for this player. The hybrid's `base_logit` and `correction_logit`
show the ridge score and the attention adjustment. Use `--model ridge` or
`--model coplay_attention` to inspect the same game with those models. An app can
load any saved bundle with `nba_lineup_demo.inference.load_bundle`.

Use the separate `prepare` command for strict prior-season profiles. It accepts
`--split-strategy chronological` for date-ordered runs. The `train` command
accepts `--learning-rate` and `--batch-size`.

## Folder guides

- [Package](nba_lineup_demo/README.md) — CLI and workflow modules
- [Download](nba_lineup_demo/download/README.md) — raw tables, caches, and retry commands
- [Data preparation](nba_lineup_demo/data/README.md) — profiles, lineup overlap, and splits
- [Models](nba_lineup_demo/models/README.md) — ridge, attention, and hybrid code
- [Tests](tests/README.md) — fixture generation and behavior checks
- [Architecture diagrams](docs/README.md) — PDFs and LaTeX sources

See the [initial specification](initial_spec.md) for the original handoff and
fixture verification notes.

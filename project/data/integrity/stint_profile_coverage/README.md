# Season-end player profiles for stint analysis

Six completed seasons, from 2020–21 through 2025–26, have all **4,743 required player, season and phase records** across 232,656 stints and 7,718 games. Join the [six-season profile table](../../raw_6seasons/profiles/profiles.parquet) on `season`, `season_type` and `player_id`. This uses playoff aggregates for playoff stints, including three players who only appeared in the playoffs that season. The [archive verification](six_season_raw_verification.json) also checks every positive-minute player in the collected box scores. One record for Mikal Bridges in 2022–23 has ambiguous optional defensive splits across teams. His basic stats are present.

## Coverage for the experiment in the report

The [three-season snapshot](profiles/profiles.parquet) reproduces 234 checked NBA Stats responses from the cache. The rebuilt values match the six-season archive for the selected seasons. Coverage is measured on the exact 120,086 stints in the game-split experiment.

| Profile lookup | Found | Required |
| --- | ---: | ---: |
| Previous regular season in the reported runs | 1,361 | 1,723 |
| Same season, regular-season totals for all stints | 1,723 | 1,723 |
| Same season and phase as the stint | 2,386 | 2,386 |

The 362 missing previous-season records affect 123,155 of 1,200,860 player slots. The [previous-season audit](missing_prior_profiles.parquet) lists each lookup and checks prior appearances. Two players appeared in the prior playoffs, and zero had a positive-minute game in the corresponding prior regular season in the archive. Same-season records include the game being evaluated and later games in the season. The snapshot supports retrospective analysis.

## Recoverable fields

- Basic games, minutes, points, shot attempts, rebounds and assists are present for every same-season record in the six-season archive.
- Of 205,037 same-season regular-season values for the 119 measured fields in the curated 120-input model, 596 are blank in the NBA source. The query omits the player for 363 of those values and returns a blank field for 233.
- Traditional game box scores prove 100 of the blank shot-attempt counts are zero. Another two zeros are verified from cached season totals. Each recovery verifies full games-played coverage and zero attempts in the broader shot category. Use the nonempty `value` entries in the [field audit](curated_regular_missing_fields.parquet) to apply these values by `season`, `season_type`, `player_id` and `feature`. The remaining 494 fields are unresolved, including percentages without measured attempts and sparse tracking data.
- [Feature coverage](feature_coverage.parquet) gives raw and post-cleaning counts for the curated 120-input and original 507-input feature sets. It counts profiles and the lineup slots where they appear. Raw counts retain the NBA source values, and cleaning applies the existing minimum-minutes and denominator rules. The [summary](summary.json) gives totals for the cohort.

## Rebuild

Run from the repository root with the project environment and downloaded cache available.

```sh
python -m project.data_pipeline.verify_raw \
  --raw-dir project/data/raw_6seasons \
  --seasons 2020-21 2021-22 2022-23 2023-24 2024-25 2025-26 \
  --strict-collection \
  --output-report project/data/integrity/stint_profile_coverage/six_season_raw_verification.json

python -m project.download.profiles \
  --seasons 2023-24 2024-25 2025-26 --season-types 'Regular Season' Playoffs \
  --cache-dir project/data/raw_6seasons/cache/profiles \
  --output-dir project/data/integrity/stint_profile_coverage/profiles --offline

python -m project.data.integrity.stint_profile_coverage.audit
```

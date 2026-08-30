# NBA 5-vs-5 Stint Collector

Collects exact five-player-vs-five-player NBA lineup stints for the five completed seasons:

- 2021-22
- 2022-23
- 2023-24
- 2024-25
- 2025-26

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Test on 3 games first

```bash
python collect_nba_stints.py --limit-games 3 --log-level INFO
```

Inspect:

```python
import pandas as pd

stints = pd.read_parquet("nba_stints/nba_5v5_stints.parquet")
games = pd.read_parquet("nba_stints/nba_games.parquet")

print(stints.head())
print(stints.shape)
print(games[["game_id", "score_matches"]].value_counts())
```

## Full 5-season collection

```bash
python collect_nba_stints.py
```

To also include playoff games:

```bash
python collect_nba_stints.py --include-playoffs
```

The collector caches raw per-game API responses in `nba_stints/raw/`, so rerunning the script does not redownload already cached games.

## Main stint columns

Each row is one exact 5-vs-5 interval.

- `game_id`
- `season`
- `season_type`
- `game_date`
- `home_team_id`, `home_team_abbr`
- `away_team_id`, `away_team_abbr`
- `stint_id`
- `start_tenths`, `end_tenths`
- `duration_seconds`, `duration_minutes`
- `home_points`, `away_points`, `point_diff_home`
- `home_player_1_id` ... `home_player_5_id`
- `away_player_1_id` ... `away_player_5_id`
- matching player-name columns

Player IDs within each lineup are sorted. This intentionally treats a lineup as a set rather than assigning basketball positions to the five slots.

## Validation

`nba_games.parquet` contains:

- final score recovered from PlayByPlayV3
- total score assigned to valid reconstructed stints
- `score_matches`

A `False` value is worth inspecting. It can indicate missing/invalid rotation intervals or a score event that fell outside a valid 5-vs-5 interval.

## Why possession count is not included yet

This script does not guess possession boundaries. A robust possession dataset needs additional play-by-play logic for turnovers, rebounds, free throws, end-of-period events, technicals, etc.

For the CS230 project, keep this file as the raw **lineup-matchup layer**. We can add exact possessions as a separate preprocessing step later.

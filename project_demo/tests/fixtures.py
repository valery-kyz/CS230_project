"""Generate a small synthetic raw snapshot and a matching prediction request."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from nba_lineup_demo.data.profiles import load_feature_plan
from nba_lineup_demo.seasons import GAME_SEASONS, PROFILE_SEASON_BY_GAME, PROFILE_SEASONS


GAME_ID = "0000000001"
HOME = (101, 102, 103, 104, 105)
AWAY = (201, 202, 203, 204, 205)
SUBSTITUTE = 106
DID_NOT_PLAY = 107
HELD_OUT_PLAYER = 108
STATS_FEATURE = "base_pg_PTS"


def _game_schedule():
    games = []
    for season in GAME_SEASONS:
        year = int(season[:4])
        regular_date = f"{year}-11-01" if year < 2025 else "2025-11-07"
        games.extend(((season, "Regular Season", regular_date),
                      (season, "Playoffs", f"{year + 1}-05-01")))
    games.extend((GAME_SEASONS[-1], "Regular Season", day)
                 for day in ("2025-11-08", "2026-01-30", "2026-01-31"))
    return sorted(games, key=lambda game: game[2])


def _profiles():
    names = load_feature_plan()["source_feature_names"]
    descriptors = {name: {} for name in names}
    descriptors[STATS_FEATURE] = {"kind": "count", "exposure_games_column": "base_pg_GP"}
    descriptors["base_pg_FG_PCT"] = {
        "kind": "percentage", "unit": "fraction", "exposure_games_column": "base_pg_GP",
        "exposure_minutes_column": "base_pg_MIN", "exposure_minutes_formula": "games_times_minutes",
    }
    profiles = {}
    for season in PROFILE_SEASONS:
        signal = int(season[:4]) - 2019
        for player in (*HOME, *AWAY, HELD_OUT_PLAYER):
            row = dict.fromkeys(names, 1.0)
            row.update({name: float(name == "POSITION_G") for name in names if name.startswith("POSITION_")})
            row.update(base_pg_GP=20.0, base_pg_MIN=20.0, base_pg_FG_PCT=0.5)
            row[STATS_FEATURE] = 15.0 + (signal if player in (*HOME, HELD_OUT_PLAYER) else 0.0)
            profiles[(season, player)] = row
    return profiles, descriptors


def _lineups(game_number):
    if game_number == 1:
        return [(0, 28790, HOME, AWAY), (28790, 28800, (*HOME[:4], SUBSTITUTE), AWAY)]
    if game_number == 2:
        return [(0, 31800, (*HOME[:4], HELD_OUT_PLAYER), AWAY)]
    return [(0, 28800, HOME, AWAY)]


def _player_rows(game, intervals):
    rows = []
    for side_index, side in enumerate(("home", "away"), start=2):
        seconds = defaultdict(float)
        for interval in intervals:
            duration = (interval[1] - interval[0]) / 10
            for player in interval[side_index]:
                seconds[player] += duration
        points = game[f"pbp_final_{side}"]
        scorers = sorted(player for player in seconds if player != SUBSTITUTE)
        per_player, remainder = divmod(points, len(scorers))
        score = {player: per_player + int(order < remainder) for order, player in enumerate(scorers)}
        for player, exposure in sorted(seconds.items(), reverse=True):
            rows.append({**{key: game[key] for key in ("game_id", "season", "season_type", "game_date")},
                         "team_id": game[f"{side}_team_id"], "player_id": player,
                         "is_home": side == "home", "minutes": exposure / 60, "minutes_seconds": exposure,
                         "pts": score.get(player, 0)})
        if side == "home" and game["game_id"] == GAME_ID:
            rows.append({**rows[-1], "player_id": DID_NOT_PLAY, "minutes": 0.0, "minutes_seconds": 0.0, "pts": 0})
    return rows


def _request(game, rows, intervals, profiles):
    profile_season = PROFILE_SEASON_BY_GAME[game["season"]]
    request = {"season": game["season"]}
    indices = {}
    for side in ("home", "away"):
        request[side] = []
        indices[side] = {}
        for row in [row for row in rows if row["is_home"] == (side == "home")]:
            player = row["player_id"]
            slot = {"player_id": player, "minutes": row["minutes"]}
            stats = profiles.get((profile_season, player))
            if stats is not None:
                slot["profile"] = {"season": profile_season, "season_type": "Regular Season", "stats": stats}
            indices[side][player] = len(request[side])
            request[side].append(slot)
    home_count, away_count = len(request["home"]), len(request["away"])
    home_coplay = np.zeros((home_count, home_count))
    away_coplay = np.zeros((away_count, away_count))
    cross_coplay = np.zeros((home_count, away_count))
    for start, end, home, away in intervals:
        home_slots = [indices["home"][player] for player in home]
        away_slots = [indices["away"][player] for player in away]
        duration = (end - start) / 10
        home_coplay[np.ix_(home_slots, home_slots)] += duration
        away_coplay[np.ix_(away_slots, away_slots)] += duration
        cross_coplay[np.ix_(home_slots, away_slots)] += duration
    request.update(home_coplay=home_coplay.tolist(), away_coplay=away_coplay.tolist(),
                   cross_coplay=cross_coplay.tolist())
    return request


def write_fixture(output_dir: Path) -> Path:
    """Write the seven input files and return the raw snapshot directory."""
    output_dir = Path(output_dir)
    raw_dir = output_dir / "raw_9seasons"
    for folder in ("profiles", "stints", "boxscores"):
        (raw_dir / folder).mkdir(parents=True, exist_ok=True)

    profiles, descriptors = _profiles()
    rows = [{"season": season, "season_type": "Regular Season", "player_id": player, **stats}
            for (season, player), stats in profiles.items()]
    pd.DataFrame(rows).to_parquet(raw_dir / "profiles/profiles.parquet", index=False)
    manifest = {"features": descriptors, "source": "synthetic_fixture"}
    (raw_dir / "profiles/feature_manifest.json").write_text(json.dumps(manifest) + "\n")

    discovery, games, players, stints = [], [], [], []
    for number, (season, phase, day) in enumerate(_game_schedule(), start=1):
        info = {"game_id": f"{number:010d}", "season": season, "season_type": phase, "game_date": day,
                "home_team_id": 1, "home_team_abbr": "HME", "away_team_id": 2, "away_team_abbr": "AWY"}
        signal = int(season[:4]) - 2020
        margin = signal * 4 + (14 if number % 4 == 1 else -3)
        game = {**info, "pbp_final_home": 100 + margin, "pbp_final_away": 100}
        discovery.append(info)
        games.append(game)
        intervals = _lineups(number)
        game_players = _player_rows(game, intervals)
        players.extend(game_players)
        for index, (start, end, home, away) in enumerate(intervals):
            stints.append({**info, "stint_id": f"{info['game_id']}_{index:03d}", "start_tenths": start,
                           "end_tenths": end, "duration_seconds": (end - start) / 10,
                           **{f"home_player_{i}_id": player for i, player in enumerate(home, start=1)},
                           **{f"away_player_{i}_id": player for i, player in enumerate(away, start=1)}})
        if info["game_id"] == GAME_ID:
            request = _request(game, game_players, intervals, profiles)
            (output_dir / "game.json").write_text(json.dumps(request) + "\n")

    for file, table in (('stints/discovered_games.parquet', discovery), ('stints/nba_games.parquet', games),
                        ('stints/nba_5v5_stints.parquet', stints), ('boxscores/player_game_games.parquet', games),
                        ('boxscores/player_game_stats.parquet', players)):
        pd.DataFrame(table).to_parquet(raw_dir / file, index=False)
    return raw_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    write_fixture(parser.parse_args().output_dir)

"""Build the untouched October–November 2026 panel with a split's frozen preprocessor."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from nba_lineup_demo.data.game_ids import normalize_game_id
from nba_lineup_demo.data.prepare import TABLES, _build_cohort, pad_game_inputs
from nba_lineup_demo.data.profiles import clean_profile_rows, load_feature_plan, transform


RAW = Path("project/data/raw_2026_27")


def load_panel():
    tables = {}
    for name, (path, _) in TABLES.items():
        if name == "profiles":
            continue
        frame = pd.read_parquet(RAW / path)
        dates = pd.to_datetime(frame.game_date).dt.strftime("%Y-%m-%d")
        frame = frame.assign(game_date=dates, game_id=frame.game_id.map(normalize_game_id))
        tables[name] = frame[frame.season.eq("2026-27") & frame.season_type.eq("Regular Season")
                             & frame.game_date.between("2026-10-20", "2026-11-28")]
    games, excluded, gaps = _build_cohort(tables, {})
    if excluded or gaps or len(games) != 286 or len({g[0]["game_id"] for g in games}) != 286:
        raise ValueError("The 286-game forward panel is incomplete")
    profiles = pd.read_parquet(RAW / TABLES["profiles"][0])
    profiles = profiles.loc[profiles.season.eq("2025-26") & profiles.season_type.eq("Regular Season")]
    return games, profiles.set_index("player_id", verify_integrity=True)


def build_panel(data_dir, games, profiles):
    manifest = json.loads((data_dir / "manifest.json").read_text())
    state = json.loads((data_dir / "preprocessing.json").read_text())
    plan = load_feature_plan()
    descriptors = manifest["profile_feature_descriptors"]
    cleaned = clean_profile_rows(profiles.reset_index(), plan, descriptors)
    missing = clean_profile_rows([None], plan, descriptors)
    vectors = transform(np.vstack((cleaned, missing)), state)
    examples, ids, margins = [], [], []
    known_minutes = total_minutes = 0.
    for game, home, away, overlaps in games:
        home_idx = profiles.index.get_indexer(home.player_id)
        away_idx = profiles.index.get_indexer(away.player_id)
        examples.append(pad_game_inputs(vectors[home_idx], vectors[away_idx], home.minutes, away.minutes,
                                        manifest["roster_width"], overlaps))
        for idx, team in ((home_idx, home), (away_idx, away)):
            known_minutes += team.minutes.to_numpy()[idx >= 0].sum()
            total_minutes += team.minutes.sum()
        ids.append(game["game_id"])
        margins.append(game["home_points"] - game["away_points"])
    archive = pd.read_parquet(data_dir / "games.parquet", columns=["game_id", "game_date"])
    if set(ids).intersection(archive.game_id) or max(archive.game_date) >= games[0][0]["game_date"]:
        raise ValueError("Forward games must follow every development game")
    data = {key: np.stack([example[key] for example in examples]) for key in examples[0]}
    data.update(game_id=np.array(ids), margin=np.array(margins), home_win=(np.array(margins) > 0))
    return data, float(known_minutes / total_minutes)

"""Prepare whole seasons for training through 2024–25 and validation on 2025–26."""

from fcntl import LOCK_EX, flock
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

import numpy as np
import pandas as pd

from nba_lineup_demo.data import prepare as preparation
from nba_lineup_demo.data.game_ids import normalize_game_id
from nba_lineup_demo.data.profiles import PROFILE_KEYS, fit_training_profiles, load_feature_plan
from nba_lineup_demo.seasons import GAME_SEASONS, PROFILE_SEASON_BY_GAME


HERE = Path(__file__).resolve().parent
DATA = HERE / "artifacts/chronological_2026_27/data"
RAW = HERE.parents[1] / "project/data/raw_9seasons"
TRAIN_END = "2025-06-30"
# The native archive stores three shards. Both subsequent shards belong to the validation season.
SHARD_BOUNDARY = "2026-01-30"


def read_development(data_dir=DATA):
    from nba_lineup_demo.models.coplay import ATTENTION_INPUTS
    from ..whole_game_attention_comparison import read_partition

    parts = [read_partition(data_dir, name, ATTENTION_INPUTS) for name in ("validation", "test")]
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


def audit(data_dir):
    manifest = json.loads((data_dir / "manifest.json").read_text())
    settings = {"train_end": TRAIN_END, "validation_end": SHARD_BOUNDARY}
    if (manifest["split_strategy"] != "chronological" or manifest["split_settings"] != settings
            or manifest.get("profile_timing", "opening") != "opening" or manifest["acquisition_gaps"]):
        raise ValueError("Historical preparation has an unexpected date split, profile timing, or acquisition gaps")
    games = pd.read_parquet(data_dir / "games.parquet").set_index("game_id", verify_integrity=True)
    train = games[games.partition == "train"]
    development = games[games.partition.isin(("validation", "test"))]
    if (len(games) != manifest["eligible_games"] or len(games) != len(train) + len(development)
            or set(train.season) != set(GAME_SEASONS[:-1]) or set(development.season) != {GAME_SEASONS[-1]}
            or train.game_date.max() > TRAIN_END or development.game_date.min() <= TRAIN_END):
        raise ValueError("The train and validation cohorts must be disjoint whole consecutive seasons")
    for name in preparation.PARTITIONS:
        ordered = games[games.partition == name].sort_values("row")
        if not ordered.game_date.is_monotonic_increasing:
            raise ValueError(f"Historical {name} games are out of chronological order")
        with np.load(data_dir / f"{name}.npz", allow_pickle=False) as arrays:
            np.testing.assert_array_equal(ordered.index, arrays["game_id"])
            np.testing.assert_array_equal(ordered.home_points > ordered.away_points, arrays["home_win"])

    rosters = pd.read_parquet(data_dir / "rosters.parquet")
    prior = rosters.game_id.map(games.season.map(PROFILE_SEASON_BY_GAME))
    if not (rosters.profile_season.eq(prior).all() and rosters.profile_season_type.eq("Regular Season").all()):
        raise ValueError("Roster players must use profiles from the preceding regular season")
    columns = ["profile_season", "profile_season_type", "player_id"]
    keys = rosters.loc[rosters.game_id.isin(train.index), columns].drop_duplicates()
    profiles = pd.read_parquet(data_dir / "profiles.parquet")
    admitted = pd.MultiIndex.from_frame(profiles[PROFILE_KEYS]).isin(pd.MultiIndex.from_frame(keys))
    plan = load_feature_plan()
    scaler = fit_training_profiles(profiles.loc[admitted, plan["feature_names"]].to_numpy(), plan,
                                   manifest["profile_feature_descriptors"])
    state = (data_dir / "preprocessing.json").read_bytes()
    if scaler != json.loads(state):
        raise ValueError("Saved preprocessing differs from a fit on distinct available training profiles")
    summaries = {}
    for label, subset in (("train", train), ("validation", development)):
        summaries[label] = {"count": len(subset), "first_date": subset.game_date.min(),
                            "last_date": subset.game_date.max(), "by_season": subset.groupby("season").size().to_dict()}
    # Check the dates and IDs of the external holdout without loading outcomes.
    from ..whole_game_teammate_pre_norm.forward import RAW as forward_source
    future = pd.read_parquet(forward_source / preparation.TABLES["discovery"][0],
                             columns=["game_id", "game_date", "season", "season_type"])
    dates = pd.to_datetime(future.game_date).dt.strftime("%Y-%m-%d")
    future = future.assign(game_date=dates, game_id=future.game_id.map(normalize_game_id))
    future = future.loc[future.season.eq("2026-27") & future.season_type.eq("Regular Season")
                        & future.game_date.between("2026-10-20", "2026-11-28")]
    if (future.empty or future.game_id.duplicated().any() or set(future.game_id).intersection(games.index)
            or future.game_date.min() <= development.game_date.max()):
        raise ValueError("The external regular-season test must strictly follow all development games")
    return {"train_end": TRAIN_END, "storage_shard_boundary": SHARD_BOUNDARY, "development": summaries,
            "profile_timing": "previous regular season only", "unique_available_training_profiles": int(admitted.sum()),
            "preprocessing_sha256": sha256(state).hexdigest(),
            "validation_shards": ["validation", "test"],
            "test": {"season": "2026-27", "source": "external completed-game rotation archive",
                     "count": len(future), "first_date": future.game_date.min(), "last_date": future.game_date.max()}}


def main():
    DATA.parent.mkdir(parents=True, exist_ok=True)
    with (DATA.parent / ".prepare.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        if not DATA.exists():
            with patch.object(preparation, "TRAIN_END", TRAIN_END), patch.object(preparation, "VALIDATION_END", SHARD_BOUNDARY):
                preparation.prepare(RAW, DATA, "chronological", profile_timing="opening")
        result = audit(DATA)
        with NamedTemporaryFile(mode="w", dir=DATA.parent, delete=False) as file:
            json.dump(result, file, indent=2, allow_nan=False)
            file.write("\n")
        Path(file.name).replace(DATA.parent / "protocol.json")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

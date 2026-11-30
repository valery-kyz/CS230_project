"""Move the first half of 2025–26 into training using whole game dates."""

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
from nba_lineup_demo.seasons import PROFILE_SEASON_BY_GAME
from . import chronological_data as historical


DATA = historical.HERE / "artifacts/chronological_midseason_2026_27/data"
SEASON = "2025-26"


def read_development(data_dir=DATA):
    from nba_lineup_demo.models.coplay import ATTENTION_INPUTS
    from ..whole_game_attention_comparison import read_partition

    return read_partition(data_dir, "validation", ATTENTION_INPUTS)


def cutoffs(games):
    season = games[games.season.eq(SEASON)]
    cumulative = season.groupby("game_date", sort=True).size().cumsum()
    train_end = cumulative[cumulative * 2 >= len(season)].index[0]
    shard_end = cumulative[cumulative * 4 >= 3 * len(season)].index[0]
    return train_end, shard_end


def audit(reference, train_end, shard_end):
    manifest = json.loads((DATA / "manifest.json").read_text())
    if (manifest["split_strategy"] != "chronological" or manifest.get("profile_timing", "opening") != "opening"
            or manifest["split_settings"] != {"train_end": train_end, "validation_end": shard_end}
            or manifest["acquisition_gaps"]):
        raise ValueError("Unexpected historical source, profile timing or date boundaries")
    games = pd.read_parquet(DATA / "games.parquet").set_index("game_id", verify_integrity=True)
    columns = ["game_date", "season", "season_type"]
    pd.testing.assert_frame_equal(games[columns].sort_index(), reference[columns].sort_index())
    for name in preparation.PARTITIONS:
        shard = games[games.partition == name].sort_values("row")
        if not shard.game_date.is_monotonic_increasing:
            raise ValueError("Game tensors must be ordered by date")
        with np.load(DATA / f"{name}.npz", allow_pickle=False) as arrays:
            np.testing.assert_array_equal(shard.index, arrays["game_id"])
            np.testing.assert_array_equal(shard.home_points > shard.away_points, arrays["home_win"])
    train = games[games.partition == "train"]
    valid = games[games.partition == "validation"]
    test = games[games.partition == "test"]
    if (set(train.index) != set(reference[reference.game_date <= train_end].index)
            or set(valid.index) != set(reference[reference.game_date.between(train_end, shard_end, inclusive="right")].index)
            or set(test.index) != set(reference[reference.game_date > shard_end].index)
            or set(test.season) != {SEASON} or set(valid.season) != {SEASON}
            or valid.game_date.min() <= train.game_date.max() or test.game_date.min() <= valid.game_date.max()):
        raise ValueError("Train, validation and historical test must follow the two season cutoffs")

    rosters = pd.read_parquet(DATA / "rosters.parquet")
    prior = rosters.game_id.map(games.season.map(PROFILE_SEASON_BY_GAME))
    if not (rosters.profile_season.eq(prior).all() and rosters.profile_season_type.eq("Regular Season").all()):
        raise ValueError("Unexpected player profile season or phase")
    train_keys = rosters.loc[rosters.game_id.isin(train.index), ["profile_season", "profile_season_type", "player_id"]]
    profiles = pd.read_parquet(DATA / "profiles.parquet")
    used = pd.MultiIndex.from_frame(profiles[PROFILE_KEYS]).isin(pd.MultiIndex.from_frame(train_keys.drop_duplicates()))
    plan = load_feature_plan()
    state = fit_training_profiles(profiles.loc[used, plan["feature_names"]].to_numpy(), plan,
                                  manifest["profile_feature_descriptors"])
    state_bytes = (DATA / "preprocessing.json").read_bytes()
    if state != json.loads(state_bytes):
        raise ValueError("Preprocessing differs from a fit on training profiles")

    source = historical.HERE.parents[1] / "project/data/raw_2026_27"
    future = pd.read_parquet(source / preparation.TABLES["discovery"][0], columns=["game_id", *columns])
    future = future[future.season.eq("2026-27") & future.season_type.eq("Regular Season")].copy()
    future["game_date"] = pd.to_datetime(future.game_date).dt.strftime("%Y-%m-%d")
    future = future[future.game_date.between("2026-10-20", "2026-11-28")]
    future = future.set_index(future.game_id.map(normalize_game_id), verify_integrity=True)
    previous = pd.read_parquet(historical.DATA.parent / "predictions-test.parquet", columns=["game_id", "game_date"])
    pd.testing.assert_series_equal(future.game_date.sort_index(), previous.set_index("game_id").game_date.sort_index())
    if len(future) != 286 or len(future.index.intersection(games.index)) or future.game_date.min() <= test.game_date.max():
        raise ValueError("The 2026–27 panel must be distinct from and later than the historical cohort")

    def summarize(frame):
        return {"count": len(frame), "first_date": frame.game_date.min(), "last_date": frame.game_date.max(),
                "by_season": frame.groupby("season").size().to_dict()}

    return {"train_end": train_end, "validation_end": shard_end,
            "cutoff_rule": "earliest whole dates reaching 50% and 75% of eligible 2025-26 regular-season and playoff games",
            "season_games": int(reference.season.eq(SEASON).sum()), "season_games_in_train": int(train.season.eq(SEASON).sum()),
            "development": {"train": summarize(train), "validation": summarize(valid)},
            "historical_test": summarize(test), "test": summarize(future),
            "validation_shards": ["validation"], "profile_timing": "previous regular season only",
            "unique_available_training_profiles": int(used.sum()), "preprocessing_sha256": sha256(state_bytes).hexdigest()}


def main():
    DATA.parent.mkdir(parents=True, exist_ok=True)
    cols = ["game_id", "game_date", "season", "season_type"]
    reference = pd.read_parquet(historical.DATA / "games.parquet", columns=cols).set_index("game_id", verify_integrity=True)
    train_end, shard_end = cutoffs(reference)
    with (DATA.parent / ".prepare.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        if not DATA.exists():
            with patch.object(preparation, "TRAIN_END", train_end), patch.object(preparation, "VALIDATION_END", shard_end):
                preparation.prepare(historical.RAW, DATA, "chronological", profile_timing="opening")
        result = audit(reference, train_end, shard_end)
        with NamedTemporaryFile(mode="w", dir=DATA.parent, delete=False) as out:
            json.dump(result, out, indent=2, allow_nan=False)
            out.write("\n")
        Path(out.name).replace(DATA.parent / "protocol.json")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

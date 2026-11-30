"""Rebuild the midseason split with the demo's end-of-phase player-profile fallback."""

from fcntl import LOCK_EX, flock
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

import numpy as np
import pandas as pd

from nba_lineup_demo.data import prepare as preparation
from nba_lineup_demo.data.profiles import PROFILE_KEYS, fit_training_profiles, load_feature_plan
from nba_lineup_demo.seasons import PROFILE_SEASON_BY_GAME
from .chronological_data import HERE, RAW
from .midseason_data import DATA as STRICT


DATA = HERE / "artifacts/chronological_midseason_fallback_2026_27/data"
SUPPLEMENTS = (RAW.parent / "raw_6seasons/profiles", RAW / "ta_protocol/playoff_profiles")


def audit():
    original = json.loads((STRICT.parent / "protocol.json").read_text())
    manifest = json.loads((DATA / "manifest.json").read_text())
    if (manifest["split_settings"] != {k: original[k] for k in ("train_end", "validation_end")}
            or manifest["split_strategy"] != "chronological" or manifest["profile_timing"] != "opening-fill"
            or manifest["supplemental_profile_directories"] != [str(path) for path in SUPPLEMENTS]
            or manifest["acquisition_gaps"]):
        raise ValueError("Unexpected split, profile sources, or missing games")

    games = pd.read_parquet(DATA / "games.parquet")
    pd.testing.assert_frame_equal(games, pd.read_parquet(STRICT / "games.parquet"))
    rosters = pd.read_parquet(DATA / "rosters.parquet")
    strict_rosters = pd.read_parquet(STRICT / "rosters.parquet")
    columns = ["game_id", "side", "slot", "player_id", "weight", "minutes"]
    pd.testing.assert_frame_equal(rosters[columns], strict_rosters[columns])
    rows = rosters.merge(games[["game_id", "season", "season_type", "partition"]], on="game_id", validate="many_to_one")
    sources = pd.concat([pd.read_parquet(path / "profiles.parquet", columns=PROFILE_KEYS)
                         for path in (RAW / "profiles", *SUPPLEMENTS)]).drop_duplicates()
    keys = pd.MultiIndex.from_frame(sources[PROFILE_KEYS])
    prior_seasons = rows.season.map(PROFILE_SEASON_BY_GAME)
    prior_phases = pd.Series("Regular Season", index=rows.index)
    has_prior = pd.MultiIndex.from_arrays([prior_seasons, prior_phases, rows.player_id]).isin(keys)
    has_final = pd.MultiIndex.from_frame(rows[PROFILE_KEYS]).isin(keys)
    np.testing.assert_array_equal(rows.profile_season, np.where(has_prior, prior_seasons, rows.season))
    np.testing.assert_array_equal(rows.profile_season_type, np.where(has_prior, prior_phases, rows.season_type))
    rows["source"] = np.select([has_prior, has_final], ["prior", "season_end"], default="unavailable")

    profiles = pd.read_parquet(DATA / "profiles.parquet")
    train_keys = rows.loc[rows.partition.eq("train"), ["profile_season", "profile_season_type", "player_id"]]
    used = pd.MultiIndex.from_frame(profiles[PROFILE_KEYS]).isin(pd.MultiIndex.from_frame(train_keys.drop_duplicates()))
    plan = load_feature_plan()
    state = fit_training_profiles(profiles.loc[used, plan["feature_names"]].to_numpy(), plan,
                                  manifest["profile_feature_descriptors"])
    state_bytes = (DATA / "preprocessing.json").read_bytes()
    if state != json.loads(state_bytes):
        raise ValueError("Preprocessing differs from a fit on the available training profiles")

    coverage = {}
    for partition in preparation.PARTITIONS:
        with np.load(DATA / f"{partition}.npz") as new, np.load(STRICT / f"{partition}.npz") as previous:
            for key in previous.files:
                if key not in ("home", "away"):
                    np.testing.assert_array_equal(new[key], previous[key])
            shard = rows[rows.partition.eq(partition)]
            for side in ("home", "away"):
                team = shard[shard.side.eq(side)]
                tensor_rows = games.set_index("game_id").loc[team.game_id, "row"]
                actual = new[side][tensor_rows, team.slot, plan["feature_names"].index("has_season_profile")]
                np.testing.assert_array_equal(actual, team.source.ne("unavailable"))
        by_source = {}
        for source in ("prior", "season_end", "unavailable"):
            group = shard[shard.source.eq(source)]
            by_source[source] = {"appearances": len(group), "player_minutes": float(group.minutes.sum()),
                                 "share_of_player_minutes": float(group.minutes.sum() / shard.minutes.sum())}
        coverage[partition] = by_source
    return {**original, "profile_timing": "opening-fill", "unique_available_training_profiles": int(used.sum()),
            "preprocessing_sha256": sha256(state_bytes).hexdigest(), "historical_profile_sources": coverage}


def main():
    settings = json.loads((STRICT / "manifest.json").read_text())["split_settings"]
    DATA.parent.mkdir(parents=True, exist_ok=True)
    with (DATA.parent / ".prepare.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        if not DATA.exists():
            with (patch.object(preparation, "TRAIN_END", settings["train_end"]),
                  patch.object(preparation, "VALIDATION_END", settings["validation_end"])):
                preparation.prepare(RAW, DATA, "chronological", profile_timing="opening-fill", profile_dirs=SUPPLEMENTS)
        result = audit()
        with NamedTemporaryFile(mode="w", dir=DATA.parent, delete=False) as temp:
            json.dump(result, temp, indent=2, allow_nan=False)
            temp.write("\n")
        Path(temp.name).replace(DATA.parent / "protocol.json")
        print(json.dumps(result["historical_profile_sources"], indent=2))


if __name__ == "__main__":
    main()

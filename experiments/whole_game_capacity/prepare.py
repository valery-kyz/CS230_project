"""Prepare and verify random whole-game splits using strict prior-season profiles."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from project_demo.nba_lineup_demo.data.prepare import PARTITIONS, _split_games, prepare
from project_demo.nba_lineup_demo.data.profiles import PROFILE_KEYS, fit_training_profiles, load_feature_plan
from project_demo.nba_lineup_demo.seasons import GAME_SEASONS, PROFILE_SEASON_BY_GAME


HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / "project" / "data" / "raw_9seasons"
DATA = HERE / "artifacts" / "data"


def audit(directory, seed):
    manifest = json.loads((directory / "manifest.json").read_text())
    if (manifest["split_strategy"] != "shuffled" or manifest["split_settings"] != {"seed": seed}
            or manifest.get("profile_timing", "opening") != "opening"
            or manifest.get("training_seasons") is not None or manifest["acquisition_gaps"]):
        raise ValueError(f"Unexpected preparation protocol in {directory}")

    games = pd.read_parquet(directory / "games.parquet")
    if games.game_id.duplicated().any() or len(games) != manifest["eligible_games"]:
        raise ValueError("Expected one partition and row per eligible game")
    expected = _split_games(games.sort_values(["game_date", "game_id"]).game_id.tolist(), "shuffled", seed)
    for split in PARTITIONS:
        index = games.loc[games.partition == split].sort_values("row")
        with np.load(directory / f"{split}.npz", allow_pickle=False) as values:
            array_ids = values["game_id"].tolist()
        if (array_ids != index.game_id.tolist() or array_ids != expected[split]
                or set(index.season) != set(GAME_SEASONS)):
            raise ValueError(f"Unexpected game order or missing season in {directory}/{split}")

    rosters = pd.read_parquet(directory / "rosters.parquet")
    prior_by_game = games.set_index("game_id").season.map(PROFILE_SEASON_BY_GAME)
    if not (rosters.profile_season.eq(rosters.game_id.map(prior_by_game)).all()
            and rosters.profile_season_type.eq("Regular Season").all()):
        raise ValueError("Each roster slot must use the previous regular season")

    train_keys = rosters.loc[rosters.game_id.isin(expected["train"]),
                             ["profile_season", "profile_season_type", "player_id"]].drop_duplicates()
    profiles = pd.read_parquet(directory / "profiles.parquet")
    admitted = pd.MultiIndex.from_frame(profiles[PROFILE_KEYS]).isin(pd.MultiIndex.from_frame(train_keys))
    feature_plan = load_feature_plan()
    rebuilt = fit_training_profiles(profiles.loc[admitted, feature_plan["feature_names"]].to_numpy(),
                                    feature_plan, manifest["profile_feature_descriptors"])
    if rebuilt != json.loads((directory / "preprocessing.json").read_text()):
        raise ValueError("Stored preprocessing differs from the fit on distinct training profiles")
    print(f"Seed {seed} verified | " + " / ".join(f"{k} {len(v):,}" for k, v in expected.items())
          + f" | {sum(admitted):,} training profiles | {len(GAME_SEASONS)} seasons per partition", flush=True)
    return frozenset(games.game_id), frozenset(expected["train"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--raw-dir", type=Path, default=RAW)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    args = parser.parse_args()
    cohort = None
    memberships = set()
    for seed in args.seeds:
        directory = args.data_dir / f"seed_{seed}"
        if not (directory / "manifest.json").exists():
            prepare(args.raw_dir, directory, split_strategy="shuffled", profile_timing="opening",
                    training_seasons=None, seed=seed)
        eligible, train_games = audit(directory, seed)
        if cohort is not None and eligible != cohort:
            raise ValueError("The eligible game cohort differs across seeds")
        cohort = eligible
        if train_games in memberships:
            raise ValueError("Duplicate training membership across random assignments")
        memberships.add(train_games)


if __name__ == "__main__":
    main()

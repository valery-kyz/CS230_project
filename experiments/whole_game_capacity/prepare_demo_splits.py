"""Rebuild the project demo's opening-profile data with different game assignments."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from nba_lineup_demo.data.prepare import PARTITIONS, _split_games, prepare
from nba_lineup_demo.data.profiles import PROFILE_KEYS, fit_training_profiles, load_feature_plan
from nba_lineup_demo.seasons import GAME_SEASONS


HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "project/data"
OUTPUT = HERE / "artifacts/new_demo_splits"
SEEDS = (45, 46, 47)


def verify(directory, seed):
    manifest = json.loads((directory / "manifest.json").read_text())
    if (manifest["split_settings"] != {"seed": seed} or manifest["split_strategy"] != "shuffled"
            or manifest["profile_timing"] != "opening-fill" or manifest["training_seasons"] != 9
            or manifest["acquisition_gaps"]):
        raise ValueError(f"Unexpected demo protocol at {directory}")

    games = pd.read_parquet(directory / "games.parquet").sort_values(["game_date", "game_id"])
    if games.game_id.duplicated().any() or len(games) != 11439:
        raise ValueError("Expected 11,439 unique eligible games")
    recent = games[games.season.isin(GAME_SEASONS[-3:])]
    expected = _split_games(recent.game_id.tolist(), "shuffled", seed)
    recent_train = set(expected["train"])
    expected["train"] += games.loc[games.season.isin(GAME_SEASONS[-6:-3]), "game_id"].tolist()
    expected["train"] += games.loc[games.season.isin(GAME_SEASONS[-9:-6]), "game_id"].tolist()
    if len(recent_train) != 2745 or manifest["preprocessing_fit_games"] != len(recent_train):
        raise ValueError("Expected the recent training games to determine preprocessing")
    for split, count in zip(PARTITIONS, (10267, 582, 590), strict=True):
        rows = games.loc[games.partition == split].sort_values("row")
        with np.load(directory / f"{split}.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["game_id"], rows.game_id)
        if (rows.game_id.tolist() != expected[split] or len(rows) != count
                or manifest["partitions"][split]["profile_coverage"]["slot_fraction"] != 1.0):
            raise ValueError(f"Unexpected game assignment or missing profile in {split}")

    rosters = pd.read_parquet(directory / "rosters.parquet")
    train_keys = rosters.loc[rosters.game_id.isin(recent_train), [
        "profile_season", "profile_season_type", "player_id"
    ]].drop_duplicates()
    profiles = pd.read_parquet(directory / "profiles.parquet")
    admitted = pd.MultiIndex.from_frame(profiles[PROFILE_KEYS]).isin(pd.MultiIndex.from_frame(train_keys))
    plan = load_feature_plan()
    state = fit_training_profiles(profiles.loc[admitted, plan["feature_names"]].to_numpy(), plan,
                                  manifest["profile_feature_descriptors"])
    if state != json.loads((directory / "preprocessing.json").read_text()):
        raise ValueError("Saved preprocessing differs from the fit on the recent training profiles")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--data-root", type=Path, default=DATA, help="Directory containing raw_9seasons and raw_6seasons")
    args = parser.parse_args()
    raw = args.data_root / "raw_9seasons"
    supplements = [args.data_root / "raw_6seasons/profiles", raw / "ta_protocol/playoff_profiles"]
    for seed in dict.fromkeys(args.seeds):
        destination = args.output_dir / f"seed_{seed}/data"
        if destination.is_dir():
            verify(destination, seed)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".prepare-demo-", dir=destination.parent) as temporary:
                work = Path(temporary) / "data"
                prepare(raw, work, training_seasons=9, profile_timing="opening-fill", profile_dirs=supplements, seed=seed)
                verify(work, seed)
                work.rename(destination)
        print(f"Verified seed {seed} data at {destination}", flush=True)


if __name__ == "__main__":
    main()

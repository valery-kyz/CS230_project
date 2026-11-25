"""Prepare a matched six- versus nine-season shuffled training comparison."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from project_demo.nba_lineup_demo.data.profiles import (
    PROFILE_KEYS, clean_profile_rows, fit_training_profiles, load_feature_plan, transform,
)
from project_demo.nba_lineup_demo.seasons import GAME_SEASONS


PARTITIONS = ("train", "validation", "test")
PROFILE_COLUMNS = ["profile_season", "profile_season_type", "player_id"]
RECENT_SEASONS = GAME_SEASONS[-6:]


def load_game_arrays(source):
    """Keep the original labels and observed rotations in indexed game order."""
    metadata = pd.read_parquet(source / "games.parquet")
    partitions, frames = [], []
    for name in PARTITIONS:
        games = metadata.loc[metadata.partition.eq(name)].sort_values("row")
        with np.load(source / f"{name}.npz", allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files if key not in ("home", "away")}
        np.testing.assert_array_equal(games.game_id.to_numpy(dtype=str), arrays["game_id"])
        partitions.append(arrays)
        frames.append(games)
    games = pd.concat(frames, ignore_index=True)
    if games.game_id.duplicated().any():
        raise ValueError("The source split contains duplicate games")
    return games, {key: np.concatenate([part[key] for part in partitions]) for key in partitions[0]}


def write_arm(path, source_manifest, games, arrays, rosters, profiles, profile_rows, state, assignments, seasons):
    path.mkdir()
    partitions, game_frames = {}, []
    for split, indices in assignments.items():
        data = {name: values[indices] for name, values in arrays.items()}
        np.savez(path / f"{split}.npz", **data)
        selected = games.iloc[indices].copy()
        selected["partition"] = split
        selected["row"] = np.arange(len(selected))
        game_frames.append(selected)
        slots = rosters.loc[rosters.game_row.isin(indices)]
        observed = profile_rows[slots.index] >= 0
        partitions[split] = {
            "count": len(indices), "first_date": selected.game_date.min(), "last_date": selected.game_date.max(),
            "array_shapes": {name: list(values.shape) for name, values in data.items()},
            "profile_coverage": {"matched_slots": int(observed.sum()), "active_slots": len(slots),
                                 "slot_fraction": float(observed.mean()),
                                 "minute_share_fraction": float(slots.loc[observed, "weight"].sum() / slots.weight.sum())},
        }
    pd.concat(game_frames, ignore_index=True).to_parquet(path / "games.parquet", index=False)
    included_slots = rosters.loc[rosters.game_row.isin(np.concatenate(list(assignments.values())))]
    included_slots.drop(columns="game_row").to_parquet(path / "rosters.parquet", index=False)
    included_profiles = profile_rows[included_slots.index]
    profiles.iloc[np.unique(included_profiles[included_profiles >= 0])].to_parquet(path / "profiles.parquet", index=False)
    (path / "preprocessing.json").write_text(json.dumps(state, indent=2, allow_nan=False) + "\n")
    counts = [row for row in source_manifest["season_phase_counts"] if row["season"] in seasons]
    manifest = {key: source_manifest[key] for key in (
        "source", "raw_directory", "split_strategy", "split_settings", "roster_width", "feature_names",
        "profile_feature_descriptors", "profile_season_by_game", "acquisition_gaps",
    )}
    manifest.update(
        partitions=partitions, season_phase_counts=counts,
        discovered_games=sum(row["discovered"] for row in counts), eligible_games=sum(map(len, assignments.values())),
        exclusions=[row for row in source_manifest["exclusions"] if row["season"] in seasons],
        matched_shuffle={"training_seasons": list(seasons), "common_recent_seasons": list(RECENT_SEASONS),
                         "profile_policy": "Current regular-season final profiles on all games.",
                         "preprocessing": "Fitted once using only the common six-season training games.",
                         "older_game_policy": "Add all older games to nine-season training only."},
    )
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


def prepare(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists() or output.is_relative_to(source):
        raise ValueError("Choose a new output directory outside the source split")
    manifest = json.loads((source / "manifest.json").read_text())
    if manifest["split_strategy"] != "shuffled" or manifest["source"] != "nba_current_regular_season_final":
        raise ValueError("Use the audited nine-season shuffled split with current regular-season profiles")
    games, arrays = load_game_arrays(source)
    recent = games.season.isin(RECENT_SEASONS)
    shared = {name: np.flatnonzero(recent & games.partition.eq(name)) for name in PARTITIONS}
    extended = {**shared, "train": np.concatenate([shared["train"], np.flatnonzero(~recent)])}

    rosters = pd.read_parquet(source / "rosters.parquet")
    rosters["game_row"] = rosters.game_id.map(pd.Series(games.index, index=games.game_id))
    profiles = pd.read_parquet(source / "profiles.parquet")
    profile_keys = pd.MultiIndex.from_frame(profiles[PROFILE_KEYS])
    profile_rows = profile_keys.get_indexer(pd.MultiIndex.from_frame(rosters[PROFILE_COLUMNS]))
    plan, descriptors = load_feature_plan(), manifest["profile_feature_descriptors"]
    names = plan["feature_names"]
    if names != manifest["feature_names"]:
        raise ValueError("The source feature order differs from the Keras model schema")
    raw = profiles[names].to_numpy(dtype=np.float32)
    common_training_profiles = np.unique(profile_rows[rosters.game_row.isin(shared["train"]) & (profile_rows >= 0)])
    state = fit_training_profiles(raw[common_training_profiles], plan, descriptors)
    fallback = clean_profile_rows([None], plan, descriptors)
    normalized = transform(np.vstack([raw, fallback]), state)
    for side in ("home", "away"):
        slots = rosters.loc[rosters.side.eq(side)]
        rows, columns = slots.game_row.to_numpy(), slots.slot.to_numpy()
        weights = arrays[f"{side}_weights"]
        if np.count_nonzero(weights) != len(slots) or not np.all(weights[rows, columns] > 0):
            raise ValueError(f"The {side} roster index and active minutes differ")
        features = np.zeros((*weights.shape, len(names)), dtype=np.float32)
        features[rows, columns] = normalized[profile_rows[slots.index]]
        arrays[side] = features

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".matched-shuffled-", dir=output.parent) as temporary:
        staging = Path(temporary) / "data"
        staging.mkdir()
        for name, assignments, seasons in (("six", shared, RECENT_SEASONS), ("nine", extended, GAME_SEASONS)):
            write_arm(staging / name, manifest, games, arrays, rosters, profiles, profile_rows, state, assignments, seasons)
        staging.rename(output)
    return {arm: {split: len(rows) for split, rows in partitions.items()}
            for arm, partitions in (("six", shared), ("nine", extended))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Prepared nine-season shuffled end-season data")
    parser.add_argument("output", type=Path, help="New directory for the matched comparison data")
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output), indent=2))

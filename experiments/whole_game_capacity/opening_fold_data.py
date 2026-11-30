"""Prepare expanding-window folds for the first 280 regular-season games, keeping whole dates."""

import argparse
from fcntl import LOCK_EX, flock
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from nba_lineup_demo.data.profiles import PROFILE_KEYS, clean_profile_rows, fit_training_profiles, load_feature_plan, transform
from nba_lineup_demo.seasons import PROFILE_SEASON_BY_GAME
from .midseason_data import DATA as SOURCE


ROOT = Path(__file__).resolve().parent / "artifacts/opening_folds"
FOLDS = ("2023-24", "2024-25", "2025-26")
ROSTER_KEYS = ["profile_season", "profile_season_type", "player_id"]
GAME_INPUTS = ("home_weights", "away_weights", "home_coplay", "away_coplay", "cross_coplay",
               "game_id", "margin", "home_win")


def panels(games, season):
    prior = games.loc[games.season.eq(PROFILE_SEASON_BY_GAME[season])]
    cumulative = prior.groupby("game_date", sort=True).size().cumsum()
    train_end = cumulative[cumulative * 2 >= len(prior)].index[0]
    stop_end = cumulative[cumulative * 4 >= 3 * len(prior)].index[0]
    opening = games.loc[games.season.eq(season) & games.season_type.eq("Regular Season")]
    counts = opening.groupby("game_date", sort=True).size().cumsum()
    opening_end = counts[counts >= 280].index[0]
    return {"train": games.loc[games.game_date <= train_end],
            "validation": prior.loc[prior.game_date.between(train_end, stop_end, inclusive="right")],
            "test": opening.loc[opening.game_date <= opening_end]}


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")


def prepare_fold(season, *, output_root=ROOT, fallback_data=None):
    games = pd.read_parquet(SOURCE / "games.parquet").sort_values(["game_date", "game_id"])
    games = games.set_index("game_id", verify_integrity=True)
    parts = panels(games, season)
    selected = pd.concat(parts.values(), verify_integrity=True)
    source_manifest = json.loads((SOURCE / "manifest.json").read_text())
    if (source_manifest.get("profile_timing", "opening") != "opening" or source_manifest["acquisition_gaps"]
            or not selected.partition.eq("train").all()):
        raise ValueError("Expected full game coverage and the selected dates in the strict-profile source train shard")
    protocol = {name: {"count": len(part), "first_date": part.game_date.min(), "last_date": part.game_date.max()}
                for name, part in parts.items()}
    protocol.update(season=season, cutoff_season=PROFILE_SEASON_BY_GAME[season], opening_game_target=280,
                    source_manifest_sha256=sha256((SOURCE / "manifest.json").read_bytes()).hexdigest())
    if fallback_data is not None:
        manifest_bytes = (fallback_data / "manifest.json").read_bytes()
        fallback_manifest = json.loads(manifest_bytes)
        if (fallback_manifest["profile_timing"] != "opening-fill" or
                fallback_manifest["profile_feature_descriptors"] != source_manifest["profile_feature_descriptors"]):
            raise ValueError("Expected the audited season-end fallback source with matching feature definitions")
        protocol.update(development_profile_manifest_sha256=sha256(manifest_bytes).hexdigest(),
                        profile_timing_by_partition={"train": "opening-fill", "validation": "opening-fill",
                                                    "test": "opening"})
    fold = output_root / season
    fold.mkdir(parents=True, exist_ok=True)
    with (fold / ".prepare.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        target = fold / "data"
        if target.exists():
            if (json.loads((target / "manifest.json").read_text())["fold"] != protocol
                    or json.loads((fold / "protocol.json").read_text()) != protocol):
                raise ValueError(f"Existing fold settings differ in {fold}")
            return
        with TemporaryDirectory(dir=fold, prefix=".prepare-") as tmp:
            work = Path(tmp) / "data"
            work.mkdir()
            write_data(work, parts, selected, source_manifest, protocol, fallback_data=fallback_data)
            write_json(Path(tmp) / "protocol.json", protocol)
            (Path(tmp) / "protocol.json").replace(fold / "protocol.json")
            work.rename(target)
    print(season, protocol, flush=True)


def selected_game_inputs(selected):
    """Read the original minutes, overlaps and labels in the requested game order."""
    positions, shards = [], []
    for name, games in selected.groupby("partition", sort=False):
        rows = games.row.to_numpy()
        with np.load(SOURCE / f"{name}.npz", allow_pickle=False) as archive:
            inputs = {key: archive[key][rows] for key in GAME_INPUTS}
        np.testing.assert_array_equal(inputs["game_id"], games.index)
        positions.append(selected.index.get_indexer(games.index))
        shards.append(inputs)
    order = np.argsort(np.concatenate(positions))
    return {key: np.concatenate([shard[key] for shard in shards])[order] for key in GAME_INPUTS}


def write_data(work, parts, selected, source_manifest, protocol, *, fallback_data=None):
    roster = pd.read_parquet(SOURCE / "rosters.parquet")
    roster = roster.loc[roster.game_id.isin(selected.index)].copy()
    expected_season = roster.game_id.map(selected.season.map(PROFILE_SEASON_BY_GAME))
    if not (roster.profile_season.eq(expected_season).all() and roster.profile_season_type.eq("Regular Season").all()):
        raise ValueError("All player profiles must reference the preceding regular season")
    keys = ["game_id", "side", "slot"]
    roster.set_index(keys, verify_integrity=True)
    if fallback_data is not None:
        fallback = pd.read_parquet(fallback_data / "rosters.parquet")
        fallback = fallback.loc[fallback.game_id.isin(selected.index)].reset_index(drop=True)
        roster = roster.reset_index(drop=True)
        alignment = [*keys, "player_id", "minutes", "weight"]
        pd.testing.assert_frame_equal(roster[alignment], fallback[alignment])
        development = ~roster.game_id.isin(parts["test"].index)
        columns = ["profile_season", "profile_season_type"]
        roster.loc[development, columns] = fallback.loc[development, columns]
    roster.to_parquet(work / "rosters.parquet", index=False)
    profiles_dir = SOURCE if fallback_data is None else fallback_data
    profiles = pd.read_parquet(profiles_dir / "profiles.parquet").set_index(PROFILE_KEYS, verify_integrity=True)
    roster_keys = pd.MultiIndex.from_frame(roster[ROSTER_KEYS], names=PROFILE_KEYS)
    profiles = profiles.loc[profiles.index.isin(roster_keys)]
    profiles.reset_index().to_parquet(work / "profiles.parquet", index=False)

    plan = load_feature_plan()
    names, descriptors = plan["feature_names"], source_manifest["profile_feature_descriptors"]
    raw = profiles[names].to_numpy()
    # The archived profiles are cleaned raw values. Imputation, scaling and
    # clipping are independently learned for each fold from its training games.
    train_keys = roster_keys[roster.game_id.isin(parts["train"].index)]
    used = profiles.index.isin(train_keys)
    state = fit_training_profiles(raw[used], plan, descriptors)
    write_json(work / "preprocessing.json", state)
    missing = clean_profile_rows([None], plan, descriptors)
    normalized = transform(np.vstack((raw, missing)), state)
    roster["profile_row"] = profiles.index.get_indexer(roster_keys)
    details, game_frames = {}, []
    width = source_manifest["roster_width"]
    shared = selected_game_inputs(selected)
    for name, part in parts.items():
        source_rows = selected.index.get_indexer(part.index)
        arrays = {key: values[source_rows] for key, values in shared.items()}
        np.testing.assert_array_equal(arrays["game_id"], part.index)
        np.testing.assert_array_equal(arrays["margin"], part.home_points - part.away_points)
        np.testing.assert_array_equal(arrays["home_win"], arrays["margin"] > 0)
        for side in ("home", "away"):
            entries = roster.loc[roster.game_id.isin(part.index) & roster.side.eq(side)]
            rows, slots = part.index.get_indexer(entries.game_id), entries.slot.to_numpy()
            weight = arrays[f"{side}_weights"]
            if np.count_nonzero(weight) != len(entries):
                raise ValueError(f"Unmatched active players in {name}/{side}")
            np.testing.assert_array_equal(weight[rows, slots], entries.weight.to_numpy(dtype=np.float32))
            x = np.zeros((len(part), width, len(names)), dtype=np.float32)
            x[rows, slots] = normalized[entries.profile_row.to_numpy()]
            arrays[side] = x
        np.savez(work / f"{name}.npz", **arrays)
        details[name] = {**protocol[name], "array_shapes": {k: list(v.shape) for k, v in arrays.items()}}
        game_frames.append(part.assign(partition=name, row=np.arange(len(part))))
    pd.concat(game_frames).reset_index().to_parquet(work / "games.parquet", index=False)
    manifest = {k: source_manifest[k] for k in ("source", "raw_directory", "roster_width", "feature_names",
                                                "profile_feature_descriptors", "profile_season_by_game", "acquisition_gaps")}
    manifest.update(split_strategy="chronological", profile_timing="opening", fold=protocol, partitions=details,
                    eligible_games=len(selected), unique_available_training_profiles=int(used.sum()),
                    preprocessing_sha256=sha256((work / "preprocessing.json").read_bytes()).hexdigest())
    if fallback_data is not None:
        manifest["profile_timing"] = "opening-fill-development"
        manifest["profile_timing_by_partition"] = protocol["profile_timing_by_partition"]
        strict = ROOT / protocol["season"] / "data"
        pd.testing.assert_frame_equal(pd.read_parquet(work / "games.parquet"), pd.read_parquet(strict / "games.parquet"))
        flag = names.index("has_season_profile")
        for name in parts:
            with np.load(work / f"{name}.npz") as new, np.load(strict / f"{name}.npz") as previous:
                for key in GAME_INPUTS:
                    np.testing.assert_array_equal(new[key], previous[key])
                for side in ("home", "away"):
                    active = new[f"{side}_weights"] > 0
                    prior = previous[side][..., flag][active]
                    actual = new[side][..., flag][active]
                    if name == "test":
                        np.testing.assert_array_equal(actual, prior)
                    else:
                        np.testing.assert_array_equal(actual, np.ones_like(prior))
                    details[name].setdefault("profile_appearances", {})[side] = {
                        "prior": int(prior.sum()), "season_end": int((actual - prior).sum()),
                        "missing": int(len(actual) - actual.sum())}
    write_json(work / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", choices=FOLDS)
    args = parser.parse_args()
    for target_season in ((args.season,) if args.season else FOLDS):
        prepare_fold(target_season)

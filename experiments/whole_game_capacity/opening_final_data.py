"""Prepare the matched chronological folds with retrospective same-season final player profiles."""

import argparse
from fcntl import LOCK_EX, flock
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from nba_lineup_demo.data.profiles import (
    PROFILE_KEYS, clean_profile_rows, fit_training_profiles, load_feature_plan, merge_profile_sources, transform,
)
from .chronological_data import RAW
from .opening_asof_data import PARTITIONS, ROOT as ASOF_ROOT, fingerprint
from .opening_fold_data import FOLDS as HISTORICAL, write_json


ROOT = ASOF_ROOT.with_name("opening_final")
SOURCES = (RAW / "profiles", RAW.parent / "raw_6seasons/profiles", RAW / "ta_protocol/playoff_profiles")
TIMING = "closing"


def load_bank(plan, descriptors):
    primary = pd.read_parquet(SOURCES[0] / "profiles.parquet")
    snapshots = merge_profile_sources(primary, SOURCES[1:], descriptors, plan["source_feature_names"])
    if snapshots.duplicated(PROFILE_KEYS).any():
        raise ValueError("Duplicate season, phase and player in snapshot bank")
    snapshots = snapshots.sort_values(PROFILE_KEYS).reset_index(drop=True)
    raw = clean_profile_rows(snapshots, plan, descriptors)
    return pd.concat([snapshots[PROFILE_KEYS], pd.DataFrame(raw, columns=plan["feature_names"])], axis=1)


def prepare(season, bank, plan, source_hashes):
    source = ASOF_ROOT / season / "data"
    source_manifest = json.loads((source / "manifest.json").read_text())
    descriptors = source_manifest["profile_feature_descriptors"]
    names = plan["feature_names"]
    if names != source_manifest["feature_names"]:
        raise ValueError("Training feature contract differs from matched panel")
    folder = ROOT / season
    folder.mkdir(parents=True, exist_ok=True)
    data = folder / "data"
    recipe = {
        "version": 1,
        "profile_key": "game season, game phase, player_id",
        "feature_timing": "same-season final statistical snapshot, including games after the modeled game",
        "absent_snapshot": "standard missing profile and training-set imputation",
        "source_profile_sha256": source_hashes,
        "reference_manifest_sha256": fingerprint(source / "manifest.json"),
        "reference_games_sha256": fingerprint(source / "games.parquet"),
        "reference_rosters_sha256": fingerprint(source / "rosters.parquet"),
    }
    with (folder / ".prepare.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        if data.exists():
            manifest = json.loads((data / "manifest.json").read_text())
            if manifest.get("closing") != recipe:
                raise ValueError(f"Final-profile inputs changed at {data}")
            return
        games = pd.read_parquet(source / "games.parquet")
        roster_columns = ["game_id", "side", "slot", "player_id", "minutes", "weight", "season",
                          "season_type", "game_date", "partition", "row"]
        roster = pd.read_parquet(source / "rosters.parquet", columns=roster_columns)
        roster.set_index(["game_id", "side", "slot"], verify_integrity=True)
        game_index = games.set_index("game_id", verify_integrity=True).loc[roster.game_id]
        for field in ("partition", "row", "game_date", "season", "season_type"):
            np.testing.assert_array_equal(roster[field], game_index[field])
        requested = pd.MultiIndex.from_frame(roster[PROFILE_KEYS])
        all_keys = pd.MultiIndex.from_frame(bank[PROFILE_KEYS])
        fold_bank = bank.loc[all_keys.isin(requested)].reset_index(drop=True)
        fold_keys = pd.MultiIndex.from_frame(fold_bank[PROFILE_KEYS])
        roster["profile_row"] = fold_keys.get_indexer(requested)
        roster["profile_season"] = roster.season
        roster["profile_season_type"] = roster.season_type
        roster["source"] = np.where(roster.profile_row.ge(0), "final", "missing")
        raw = fold_bank[names].to_numpy(dtype=np.float32)
        fit_keys = np.unique(roster.loc[roster.partition.eq("train") & roster.profile_row.ge(0), "profile_row"])
        state = fit_training_profiles(raw[fit_keys], plan, descriptors)
        absent_profile = clean_profile_rows([None], plan, descriptors)
        normalized = np.vstack((transform(raw, state), transform(absent_profile, state)))
        manifest = {key: source_manifest[key] for key in ("feature_names", "profile_feature_descriptors", "roster_width")}
        manifest.update(profile_timing=TIMING, split_strategy="chronological", closing=recipe,
                        preprocessing_fit_distinct_profiles=len(fit_keys), partitions={})
        with TemporaryDirectory(dir=folder, prefix=".prepare-") as tmp:
            work = Path(tmp) / "data"
            work.mkdir()
            for partition in PARTITIONS:
                group = roster.loc[roster.partition.eq(partition)]
                batch = games.loc[games.partition.eq(partition)].sort_values("row")
                with np.load(source / f"{partition}.npz", allow_pickle=False) as src:
                    arrays = {key: src[key] for key in src.files if key not in ("home", "away")}
                np.testing.assert_array_equal(batch.row, np.arange(len(batch)))
                np.testing.assert_array_equal(batch.game_id, arrays["game_id"])
                np.testing.assert_array_equal(batch.home_points - batch.away_points, arrays["margin"])
                np.testing.assert_array_equal(arrays["margin"] > 0, arrays["home_win"])
                for side in ("home", "away"):
                    players = group[group.side.eq(side)]
                    rows, slots = players.row.to_numpy(), players.slot.to_numpy()
                    weights = arrays[side + "_weights"]
                    included = np.zeros_like(weights, dtype=bool)
                    included[rows, slots] = True
                    np.testing.assert_array_equal(included, weights > 0)
                    np.testing.assert_array_equal(weights[rows, slots], players.weight.to_numpy(dtype=np.float32))
                    vectors = np.zeros((*weights.shape, len(names)), dtype=np.float32)
                    vectors[rows, slots] = normalized[players.profile_row.to_numpy()]
                    np.testing.assert_array_equal(vectors[rows, slots, names.index("has_season_profile")],
                                                  players.profile_row.ge(0).to_numpy())
                    arrays[side] = vectors
                np.savez(work / f"{partition}.npz", **arrays)
                del arrays, vectors
                manifest["partitions"][partition] = {
                    "count": len(batch), "first_date": str(batch.game_date.iloc[0]),
                    "last_date": str(batch.game_date.iloc[-1]),
                    "ordered_ids_sha256": sha256("\n".join(batch.game_id).encode()).hexdigest(),
                    "sources": {key: {"appearances": len(players), "minutes": float(players.minutes.sum())}
                                for key, players in group.groupby("source")},
                }
            (work / "games.parquet").write_bytes((source / "games.parquet").read_bytes())
            roster.to_parquet(work / "rosters.parquet", index=False)
            fold_bank.to_parquet(work / "profiles.parquet", index=False)
            write_json(work / "preprocessing.json", state)
            manifest["preprocessing_sha256"] = fingerprint(work / "preprocessing.json")
            write_json(work / "manifest.json", manifest)
            work.rename(data)
        print(f"Ready {season}: {manifest['partitions']['test']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", nargs="+", choices=HISTORICAL, default=HISTORICAL[::-1])
    args = parser.parse_args()
    plan = load_feature_plan()
    descriptors = json.loads((ASOF_ROOT / args.season[0] / "data/manifest.json").read_text())["profile_feature_descriptors"]
    bank = load_bank(plan, descriptors)
    hashes = {str(path.relative_to(RAW.parents[1])): fingerprint(path / "profiles.parquet") for path in SOURCES}
    for season in args.season:
        if json.loads((ASOF_ROOT / season / "data/manifest.json").read_text())["profile_feature_descriptors"] != descriptors:
            raise ValueError(f"Profile descriptors differ in {season}")
        prepare(season, bank, plan, hashes)

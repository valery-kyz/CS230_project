"""Append three older seasons to the exact training inputs used in the TA report."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments.whole_game_opening_profiles.matched_shuffled import load_game_arrays
from experiments.whole_game_shuffled import prepare as preprocessing
from experiments.whole_game_shuffled.prepare_six_seasons import FEATURE_PLAN, cleaned_profiles
from model.common import file_hash, write_json
from project.download.catalog import correct_feature_descriptor
from . import run as reference


OLDER = ("2017-18", "2018-19", "2019-20")
ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = reference.OUTPUT / "ta_report_6v9"
DEMO = ROOT / "project_demo/artifacts/season_end_9seasons/data/shuffled"
RAW = ROOT / "project/data/raw_9seasons"
PHASES = ("Regular Season", "Playoffs")
PARTITIONS = ("train", "dev", "test")
UNCHANGED = preprocessing.UNCHANGED_KEYS
PROTECTED = ("preprocessing.json", "training_profile_keys.json", *(
    f"{split}{suffix}" for split in ("dev", "test")
    for suffix in (".npz", "_audit.parquet", "_source_indices.npy")
))


def verify_reference():
    manifest = reference.shared.read(reference.OUTPUT / "experiment_manifest.json")
    counts, hashes = reference.verify_data(reference.DATA)
    if (counts != manifest["counts"] or hashes != manifest["input_sha256"]
            or manifest["settings"] != reference.shared.SETTINGS):
        raise ValueError("Archived TA inputs or settings differ from their saved manifest")
    for name, digest in manifest["source_sha256"].items():
        if file_hash(Path(name)) != digest:
            raise ValueError(f"Archived TA training source changed: {name}")
    for directory in (reference.OUTPUT, reference.OUTPUT / "baselines", reference.OUTPUT / "ridge_residual"):
        reference.shared.check_frozen(directory)


def load_added_games():
    games, arrays = load_game_arrays(DEMO)
    recent = games.loc[~games.season.isin(OLDER)]
    archived = reference.DATA / "all_six/seed_42"
    archived_ids = set()
    arrays["score"] = arrays["margin"].astype(np.float32)
    for split in PARTITIONS:
        audit = pd.read_parquet(archived / f"{split}_audit.parquet").sort_values("array_index")
        archived_ids.update(audit.game_id)
        indices = pd.Index(games.game_id).get_indexer(audit.game_id)
        if (indices < 0).any():
            raise ValueError(f"Prepared source is missing a TA {split} game")
        with np.load(archived / f"{split}.npz", allow_pickle=False) as expected:
            for key in UNCHANGED:
                np.testing.assert_array_equal(arrays[key][indices], expected[key], err_msg=key)
    if archived_ids != set(recent.game_id):
        raise ValueError("Prepared source and the archived six-season cohort differ")

    added = games.loc[games.season.isin(OLDER)].sort_values(["game_date", "game_id"])
    overlap = {key: arrays[key][added.index] for key in UNCHANGED}
    added = added.reset_index(drop=True)
    slots = pd.read_parquet(DEMO / "rosters.parquet", columns=["game_id", "side", "slot", "player_id"])
    slots = slots.merge(added[["game_id", "season", "season_type"]].assign(game_row=added.index),
                        on="game_id", validate="many_to_one")
    return added, overlap, slots, len(archived_ids)


def clean_added_profiles(slots):
    regular_dir = RAW / "profiles"
    playoff_dir = RAW / "ta_protocol/playoff_profiles"
    receipt = reference.shared.read(playoff_dir / "collection_report.json")
    if receipt["status"] != "complete":
        raise ValueError("Complete the older playoff profile collection before preparing the experiment")
    plan = reference.shared.read(FEATURE_PLAN)
    frames, manifests = [], []
    for directory, phase in zip((regular_dir, playoff_dir), PHASES):
        frame = pd.read_parquet(directory / "profiles.parquet", filters=[
            ("season", "in", list(OLDER)), ("season_type", "==", phase),
        ])
        if set(frame.season) != set(OLDER):
            raise ValueError(f"Missing {phase} profiles for an added season")
        frames.append(frame)
        manifests.append(reference.shared.read(directory / "feature_manifest.json"))
    for name in plan["source_feature_names"]:
        regular, playoff = (correct_feature_descriptor(manifest["features"][name]) for manifest in manifests)
        if regular != playoff:
            raise ValueError(f"Regular-season and playoff feature descriptors differ for {name}")
    with TemporaryDirectory(prefix="ta-profile-snapshots-") as temporary:
        path = Path(temporary) / "profiles"
        path.mkdir()
        pd.concat(frames, ignore_index=True).to_parquet(path / "profiles.parquet", index=False)
        (path / "feature_manifest.json").write_text(json.dumps(manifests[0]))
        return cleaned_profiles(slots, Path(temporary), plan)


def prepare(output):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError(f"Choose a new data directory: {output}")
    verify_reference()
    games, unchanged, slots, offset = load_added_games()
    keys, raw, binary, quality = clean_added_profiles(slots)
    index = pd.MultiIndex.from_frame(keys[preprocessing.KEYS])
    rows = index.get_indexer(pd.MultiIndex.from_frame(slots[preprocessing.KEYS]))
    if np.any(rows < 0):
        raise ValueError("The cleaned profile index must cover every active slot")
    profile_indices = {}
    for side in ("home", "away"):
        selected = slots.loc[slots.side.eq(side)]
        weights = unchanged[f"{side}_weights"]
        grid = np.full(weights.shape, len(keys), dtype=np.int64)
        grid[selected.game_row, selected.slot] = rows[selected.index]
        np.testing.assert_array_equal(grid != len(keys), weights > 0)
        profile_indices[side] = grid

    counts = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".ta-nine-data-", dir=output.parent) as temporary:
        staging = Path(temporary) / "data"
        staging.mkdir()
        for seed in reference.SEEDS:
            source = reference.DATA / "all_six" / f"seed_{seed}"
            target = staging / f"seed_{seed}"
            target.mkdir()
            for name in PROTECTED:
                copyfile(source / name, target / name)
            state = reference.shared.read(source / "preprocessing.json")
            if state["binary_features"] != binary or len(state["feature_names"]) != 507:
                raise ValueError("Added profiles do not match the archived feature transform")
            scaled = np.vstack([preprocessing.transform(raw, state), np.zeros((1, 507), dtype=np.float32)])
            extra = {**unchanged, **{side: scaled[positions] for side, positions in profile_indices.items()}}
            with np.load(source / "train.npz", allow_pickle=False) as archive:
                joint = {key: np.concatenate([archive[key], extra[key]]) for key in archive.files}
            np.savez(target / "train.npz", **joint)
            del joint

            audit = pd.read_parquet(source / "train_audit.parquet")
            added = games.assign(split="train", array_index=np.arange(len(audit), len(audit) + len(games)),
                                 source_cohort_index=offset + games.index, source_array_index=offset + games.index,
                                 game_date=pd.to_datetime(games.game_date), source_split="added_older_seasons")
            combined = pd.concat([audit, added.reindex(columns=audit.columns)], ignore_index=True)
            combined.to_parquet(target / "train_audit.parquet", index=False)
            np.save(target / "train_source_indices.npy", combined.source_cohort_index.to_numpy(np.int64), allow_pickle=False)
            manifest = reference.shared.read(source / "feature_manifest.json")
            manifest["seasons"] = [*OLDER, *manifest["seasons"]]
            write_json(target / "feature_manifest.json", manifest)
            counts[str(seed)] = {"train_six": len(audit), "train_nine": len(combined), "validation": 582, "test": 590}
            print(f"Seed {seed}: appended {len(games):,} games; original held-out tensors are unchanged", flush=True)
        summary = {"added_seasons": OLDER, "added_game_counts": games.groupby("season").size().to_dict(),
                   "added_playoff_games": int(games.season_type.eq("Playoffs").sum()),
                   "added_profile_quality": quality, "counts": counts,
                   "profile_policy": "Same-season final profiles for the game's regular-season or playoff phase.",
                   "archived_six_data": str(reference.DATA / "all_six")}
        write_json(staging / "summary.json", summary)
        staging.rename(output)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXPERIMENT / "data")
    print(json.dumps(prepare(parser.parse_args().output), indent=2))

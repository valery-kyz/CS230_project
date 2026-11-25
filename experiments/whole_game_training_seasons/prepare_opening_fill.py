"""Keep the TA splits and use opening profiles with phase-specific final fallback."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments.whole_game_shuffled import prepare as preprocessing
from experiments.whole_game_shuffled.prepare_six_seasons import FEATURE_PLAN, cleaned_profiles
from model.common import write_json
from project.download.catalog import correct_feature_descriptor
from project_demo.nba_lineup_demo.seasons import PROFILE_SEASON_BY_GAME
from .prepare_nine import DEMO, EXPERIMENT, OLDER, PARTITIONS, RAW, ROOT, reference, verify_reference


OUTPUT = reference.OUTPUT / "ta_report_6v9_opening_fill"
RECENT_RAW = ROOT / "project/data/raw_6seasons/profiles"
SOURCE_PROFILE_FILES = (
    (RAW / "profiles", {"Regular Season"}, None),
    (RECENT_RAW, {"Playoffs"}, None),
    (RECENT_RAW, {"Regular Season"}, {"2025-26"}),
    (RAW / "ta_protocol/playoff_profiles", {"Playoffs"}, set(OLDER)),
)


def game_slots():
    """Recover archived game positions and verify the six-season player order."""
    source = EXPERIMENT / "data/seed_42"
    games = pd.concat([pd.read_parquet(source / f"{split}_audit.parquet") for split in PARTITIONS])
    games = games.sort_values("source_cohort_index").reset_index(drop=True)
    np.testing.assert_array_equal(games.source_cohort_index, np.arange(len(games)))
    columns = ["game_id", "side", "slot", "player_id"]
    roster = pd.read_parquet(DEMO / "rosters.parquet", columns=[*columns, "minutes"])
    slots = roster.merge(games[["game_id", "season", "season_type", "source_cohort_index"]],
                         on="game_id", validate="many_to_one")
    archived = pd.read_parquet(reference.DATA.parent.parent / "whole_game_shuffled/data_6seasons/seed_42/player_minutes_audit.parquet",
                               columns=columns)
    updated = slots.loc[slots.game_id.isin(archived.game_id), columns]
    pd.testing.assert_frame_equal(archived.sort_values(columns).reset_index(drop=True),
                                  updated.sort_values(columns).reset_index(drop=True))
    return slots, len(games)


def load_profiles(slots):
    plan = reference.shared.read(FEATURE_PLAN)
    opening = slots.assign(season=slots.season.map(PROFILE_SEASON_BY_GAME),
                           season_type="Regular Season")
    frames = []
    metadata = None
    for directory, phases, seasons in SOURCE_PROFILE_FILES:
        filters = [("season_type", "in", sorted(phases))]
        if seasons is not None:
            filters.append(("season", "in", sorted(seasons)))
        frames.append(pd.read_parquet(directory / "profiles.parquet", filters=filters))
        manifest = reference.shared.read(directory / "feature_manifest.json")
        if metadata is None:
            metadata = manifest
        for name in plan["source_feature_names"]:
            old, new = (correct_feature_descriptor(item["features"][name]) for item in (metadata, manifest))
            if old != new:
                raise ValueError(f"Profile descriptor differs across snapshots: {name}")

    required = pd.concat([opening[preprocessing.KEYS], slots[preprocessing.KEYS]], ignore_index=True)
    raw_profiles = pd.concat(frames, ignore_index=True)
    available = set(zip(raw_profiles.season, raw_profiles.season_type))
    if not set(zip(required.season, required.season_type)) <= available:
        raise ValueError("An entire required regular-season or playoff snapshot is missing")
    with TemporaryDirectory(prefix="ta-opening-profile-snapshots-") as temporary:
        folder = Path(temporary) / "profiles"
        folder.mkdir()
        raw_profiles.to_parquet(folder / "profiles.parquet", index=False)
        write_json(folder / "feature_manifest.json", metadata)
        keys, raw, binary, _ = cleaned_profiles(required, Path(temporary), plan)

    index = pd.MultiIndex.from_frame(keys)
    previous_rows = index.get_indexer(pd.MultiIndex.from_frame(opening[preprocessing.KEYS]))
    final_rows = index.get_indexer(pd.MultiIndex.from_frame(slots[preprocessing.KEYS]))
    if np.any(previous_rows < 0) or np.any(final_rows < 0):
        raise ValueError("The cleaned profile key index is incomplete")
    flag = plan["feature_names"].index("has_season_profile")
    have_opening = raw[previous_rows, flag] == 1
    have_final = raw[final_rows, flag] == 1
    origins = np.select([have_opening, have_final], ["opening", "season_end_fill"], default="imputed")
    return keys, raw, binary, np.where(have_opening, previous_rows, final_rows), origins, plan["feature_names"]


def write_partition(source, output, split, normalized, indices, slots):
    positions = np.load(source / f"{split}_source_indices.npy", allow_pickle=False)
    with np.load(source / f"{split}.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in preprocessing.UNCHANGED_KEYS}
    for side, grid in indices.items():
        selected = grid[positions]
        np.testing.assert_array_equal(selected != len(normalized) - 1, arrays[f"{side}_weights"] > 0)
        arrays[side] = normalized[selected]
    np.savez(output / f"{split}.npz", **arrays)
    for suffix in ("_audit.parquet", "_source_indices.npy"):
        copyfile(source / f"{split}{suffix}", output / f"{split}{suffix}")
    players = slots.loc[slots.source_cohort_index.isin(positions)]
    return {"games": len(positions), "active_slots": len(players),
            "profile_slots": players.profile_origin.value_counts().to_dict(),
            "minute_share_by_profile": (players.groupby("profile_origin").minutes.sum() / players.minutes.sum()).to_dict()}


def prepare(output):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError(f"Choose a new data directory: {output}")
    verify_reference()
    slots, size = game_slots()
    keys, raw, binary, chosen, origins, names = load_profiles(slots)
    slots["profile_origin"] = origins
    source_manifest = reference.shared.read(reference.DATA / "all_six/seed_42/feature_manifest.json")
    width = source_manifest["player_shape"][0]
    indices = {}
    for side in ("home", "away"):
        active = slots.loc[slots.side.eq(side)]
        grid = np.full((size, width), len(keys), dtype=np.int64)
        grid[active.source_cohort_index, active.slot] = chosen[active.index]
        indices[side] = grid

    audit = {"profile_policy": "Prior regular-season profiles; missing profiles use current final stats for the game's phase.",
             "preprocessing": "Per seed, fit once on distinct selected profile snapshots used by the shared 2,745 recent training games.",
             "counts": {}, "profile_coverage": {}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".ta-opening-fill-", dir=output.parent) as temporary:
        staging = Path(temporary) / "data"
        for arm in ("six", "nine"):
            (staging / arm).mkdir(parents=True)
        for seed in reference.SEEDS:
            recent = reference.DATA / "recent_only" / f"seed_{seed}"
            recent_positions = np.load(recent / "train_source_indices.npy", allow_pickle=False)
            in_fit = slots.source_cohort_index.isin(recent_positions) & slots.profile_origin.ne("imputed")
            fit_keys = keys.iloc[np.unique(chosen[in_fit])]
            state, scaled, records = preprocessing.fit_training_profiles(
                raw, keys, fit_keys.itertuples(index=False, name=None), names, binary)
            normalized = np.vstack([scaled, np.zeros((1, len(names)), dtype=np.float32)])
            coverage = {}
            for arm, source in (("six", reference.DATA / "all_six"), ("nine", EXPERIMENT / "data")):
                origin, target = source / f"seed_{seed}", staging / arm / f"seed_{seed}"
                target.mkdir()
                coverage[arm] = {split: write_partition(origin, target, split, normalized, indices, slots)
                                 for split in PARTITIONS}
                write_json(target / "preprocessing.json", state)
                write_json(target / "training_profile_keys.json", records)
                manifest = reference.shared.read(origin / "feature_manifest.json")
                write_json(target / "feature_manifest.json", dict(manifest, feature_timing="opening_with_phase_final_fill"))
            audit["counts"][str(seed)] = {"train_six": coverage["six"]["train"]["games"],
                                         "train_nine": coverage["nine"]["train"]["games"],
                                         "validation": coverage["six"]["dev"]["games"], "test": coverage["six"]["test"]["games"]}
            audit["profile_coverage"][str(seed)] = coverage
            print(f"Prepared both arms for seed {seed}; fitted on {len(records):,} shared profile snapshots", flush=True)
        write_json(staging / "summary.json", audit)
        staging.rename(output)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT / "data")
    prepare(parser.parse_args().output)

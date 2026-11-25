"""Prepare the same recent holdout with and without three older training seasons."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from experiments.whole_game_shuffled import prepare as shared
from experiments.whole_game_shuffled.prepare_six_seasons import EXPECTED_SEASONS, split_counts


HERE = Path(__file__).resolve().parent
DEFAULT_SOURCE = HERE.parent / "whole_game_shuffled/data_6seasons/seed_42"
DEFAULT_OUTPUT = HERE / "data"
SEEDS = (42, 43, 44)
ARMS = ("recent_only", "all_six")
RECENT = EXPECTED_SEASONS[-3:]


def load_cohort(source):
    """Recover the audited game arrays and the aligned, unscaled profile rows."""
    manifest = shared._read(source / "feature_manifest.json")
    original_state = shared._read(source / "preprocessing.json")
    original_config = shared._read(source / "config.json")
    if (manifest["cleaning_version"] != "profiles_v2" or manifest["seasons"] != EXPECTED_SEASONS
            or manifest["feature_count"] != 507
            or manifest["feature_names"] != original_state["feature_names"]):
        raise ValueError("Require the audited six-season profiles with the original feature order")

    audits = []
    arrays = {key: [] for key in shared.UNCHANGED_KEYS}
    source_files = {"feature_manifest.json", "config.json", "preprocessing.json",
                    "player_minutes_audit.parquet", "profile_keys.parquet", "raw_profiles.npy"}
    for split in shared.SPLITS:
        audit_file = f"{split}_audit.parquet"
        arrays_file = f"{split}.npz"
        indices_file = f"{split}_source_indices.npy"
        source_files.update((audit_file, arrays_file, indices_file))
        audit = pd.read_parquet(source / audit_file).sort_values("array_index")
        indices = np.load(source / indices_file, allow_pickle=False)
        if (not np.array_equal(audit.array_index, np.arange(len(audit)))
                or not np.array_equal(indices, audit.source_cohort_index)
                or not audit.split.eq(split).all()):
            raise ValueError(f"Misaligned {split} source game identities")
        audits.append(audit)
        with np.load(source / arrays_file, allow_pickle=False) as values:
            if not np.array_equal(values["score"], audit.home_points - audit.away_points):
                raise ValueError(f"Misaligned {split} final scores")
            for key in arrays:
                value = values[key]
                if value.dtype != np.float32 or len(value) != len(audit) or not np.isfinite(value).all():
                    raise ValueError(f"Invalid {split} source {key} values")
                arrays[key].append(value)

    games = pd.concat(audits, ignore_index=True)
    order = np.argsort(games.source_cohort_index.to_numpy())
    games = games.iloc[order].reset_index(drop=True)
    if (len(games) != original_config["source_cohort_size"] or games.game_id.duplicated().any()
            or not np.array_equal(games.source_cohort_index, np.arange(len(games)))
            or sorted(games.season.unique()) != EXPECTED_SEASONS):
        raise ValueError("Source partitions must cover the whole audited cohort exactly once")
    game_arrays = {key: np.concatenate(parts)[order] for key, parts in arrays.items()}
    slots = pd.read_parquet(source / "player_minutes_audit.parquet")
    keys = pd.read_parquet(source / "profile_keys.parquet")
    raw = np.load(source / "raw_profiles.npy", allow_pickle=False)
    if raw.shape != (len(keys), 507) or raw.dtype != np.float32 or np.isinf(raw).any():
        raise ValueError("Unscaled feature cache has an invalid shape or infinite values")
    positions = slots.merge(keys.assign(profile_index=np.arange(len(keys))), on=shared.KEYS,
                            how="left", validate="many_to_one")
    if (positions.profile_index.isna().any() or positions.duplicated(["game_id", "side", "slot"]).any()
            or set(positions.side.unique()) != {"home", "away"}):
        raise ValueError("Invalid roster slots or missing source profile keys")
    g = positions.source_cohort_index.to_numpy(np.int64)
    if (not np.all((0 <= g) & (g < len(games)))
            or not np.array_equal(games.game_id.to_numpy()[g], positions.game_id)
            or not np.array_equal(games.season.to_numpy()[g], positions.season)
            or not np.array_equal(games.season_type.to_numpy()[g], positions.season_type)):
        raise ValueError("Source roster slots do not match their game identities")
    profile_indices = {}
    for side in ("home", "away"):
        weight = game_arrays[f"{side}_weights"]
        active = positions[positions.side.eq(side)]
        game_index = active.source_cohort_index.to_numpy(np.int64)
        slot = active.slot.to_numpy(np.int64)
        profile_index = np.full(weight.shape, len(keys), dtype=np.int64)
        if (weight.ndim != 2 or np.any(weight < 0) or not np.allclose(weight.sum(axis=1), 1)
                or not np.all((0 <= slot) & (slot < weight.shape[1]))
                or not np.array_equal(weight[game_index, slot], active.minute_share.to_numpy(np.float32))):
            raise ValueError(f"Invalid fixed minute shares for {side}")
        profile_index[game_index, slot] = active.profile_index.to_numpy(np.int64)
        if not np.array_equal(profile_index != len(keys), weight > 0):
            raise ValueError(f"Active {side} roster slots disagree with the player audit")
        profile_indices[side] = profile_index

    hashes = {name: shared._hash(source / name) for name in sorted(source_files)}
    for name, expected in original_config["output_sha256"].items():
        if name in hashes and hashes[name] != expected:
            raise ValueError(f"Cached source hash mismatch for {name}")
    return games, game_arrays, profile_indices, keys, raw, manifest, original_state, hashes


def write_split(directory, name, positions, games, game_arrays, profile_indices, normalized):
    audit = games.iloc[positions].assign(split=name, array_index=np.arange(len(positions)))
    audit.to_parquet(directory / f"{name}_audit.parquet", index=False)
    np.save(directory / f"{name}_source_indices.npy", positions, allow_pickle=False)
    arrays = {key: values[positions] for key, values in game_arrays.items()}
    for side in ("home", "away"):
        arrays[side] = normalized[profile_indices[side][positions]]
    np.savez(directory / f"{name}.npz", **arrays)


def prepare(output=DEFAULT_OUTPUT, source=DEFAULT_SOURCE):
    output, source = Path(output).resolve(), Path(source).resolve()
    if output.exists():
        raise ValueError(f"Choose a fresh prepared-data directory: {output}")
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Prepared inputs must stay outside the source data")
    games, game_arrays, profile_indices, keys, raw, manifest, original, hashes = load_cohort(source)
    recent = np.flatnonzero(games.season.isin(RECENT).to_numpy())
    older = np.flatnonzero(~games.season.isin(RECENT).to_numpy())
    counts = split_counts(len(recent))
    output.mkdir(parents=True)
    for arm in ARMS:
        (output / arm).mkdir()
    summary = dict(source_dir=str(source), source_sha256=hashes, total_games=len(games),
                   recent_seasons=RECENT, older_seasons=EXPECTED_SEASONS[:-3],
                   recent_games=len(recent), older_train_games=len(older),
                   cleaning_version=manifest["cleaning_version"], feature_count=len(manifest["feature_names"]),
                   preprocessing_fit="unique profiles in the shared recent training games",
                   seeds={}, preprocessing_sha256={})
    for seed in SEEDS:
        split = {name: recent[positions] for name, positions in
                 shared.shuffled_indices(len(recent), seed, counts).items()}
        train = split["train"]
        train_profiles = np.unique(np.concatenate([p[train].ravel() for p in profile_indices.values()]))
        train_profiles = train_profiles[train_profiles < len(keys)]
        state, normalized, records = shared.fit_training_profiles(
            raw, keys, keys.iloc[train_profiles][shared.KEYS].itertuples(index=False, name=None),
            manifest["feature_names"], original["binary_features"],
        )
        normalized = np.concatenate([normalized, np.zeros((1, 507), dtype=np.float32)])
        all_train = np.concatenate([train, older])
        combined = np.concatenate([all_train, split["dev"], split["test"]])
        if (not np.array_equal(np.sort(combined), np.arange(len(games)))
                or not np.array_equal(all_train[:len(train)], train)
                or not np.array_equal(np.sort(all_train[len(train):]), older)):
            raise ValueError("Each game must occur once and added games must stay in training")

        with tempfile.TemporaryDirectory(prefix=f".prepare-{seed}-", dir=output) as tmp:
            small, full = (Path(tmp) / arm for arm in ARMS)
            small.mkdir()
            full.mkdir()
            for name, positions in split.items():
                write_split(small, name, positions, games, game_arrays, profile_indices, normalized)
            write_split(full, "train", all_train, games, game_arrays, profile_indices, normalized)
            shared._write(small / "preprocessing.json", state)
            shared._write(small / "training_profile_keys.json", records)
            shared._write(small / "feature_manifest.json", dict(
                manifest, preprocessing_fit_partition="shared_recent_training", preprocessing_refit=True))
            for file in small.iterdir():
                if not file.name.startswith("train") or file.name == "training_profile_keys.json":
                    os.link(file, full / file.name)
            summary["preprocessing_sha256"][str(seed)] = shared._hash(small / "preprocessing.json")
            summary["seeds"][str(seed)] = dict(recent_only={k: len(v) for k, v in split.items()},
                                               all_six={**counts, "train": len(all_train)})
            for staged, arm in zip((small, full), ARMS):
                os.replace(staged, output / arm / f"seed_{seed}")
        print(f"Prepared both seed {seed} partitions: {summary['seeds'][str(seed)]}", flush=True)
    shared._write(output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    prepare(**vars(parser.parse_args()))

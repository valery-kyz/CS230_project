"""Prepare one strictly date-ordered split of the audited six-season cohort."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .prepare import DEFAULT_SOURCE, HERE, RECENT, load_cohort, shared, write_split


DEFAULT_OUTPUT = HERE / "data_historical"
TARGET_COUNTS = {"train": 6524, "dev": 582, "test": 590}


def date_partitions(games):
    days = pd.to_datetime(games.game_date).dt.normalize().to_numpy()
    if np.isnat(days).any() or len(days) != sum(TARGET_COUNTS.values()):
        raise ValueError("Require dated games from the complete matched six-season cohort")
    order = np.lexsort((games.source_cohort_index.to_numpy(), days))
    ordered_days = days[order]
    boundaries = np.flatnonzero(ordered_days[1:] != ordered_days[:-1]) + 1
    if len(boundaries) < 2:
        raise ValueError("Require at least three date groups")
    targets = np.cumsum(list(TARGET_COUNTS.values()))[:-1]
    cuts = [int(boundaries[np.abs(boundaries - target).argmin()]) for target in targets]
    if cuts[0] >= cuts[1]:
        raise ValueError("Chosen date boundaries leave an empty validation partition")
    partitions = dict(zip(TARGET_COUNTS, np.split(order, cuts)))
    dates = {name: {"min": pd.Timestamp(days[rows[0]]).date().isoformat(),
                    "max": pd.Timestamp(days[rows[-1]]).date().isoformat()}
             for name, rows in partitions.items()}
    if not (dates["train"]["max"] < dates["dev"]["min"] and dates["dev"]["max"] < dates["test"]["min"]):
        raise ValueError("A calendar date appears in multiple partitions")
    return partitions, dates


def prepare(output=DEFAULT_OUTPUT, source=DEFAULT_SOURCE):
    output, source = Path(output).resolve(), Path(source).resolve()
    if output.exists() or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Choose a fresh prepared-data directory outside the source data")
    games, arrays, profile_indices, keys, raw, source_manifest, original, hashes = load_cohort(source)
    splits, dates = date_partitions(games)
    train = splits["train"]
    recent_train = train[games.iloc[train].season.isin(RECENT).to_numpy()]
    train_profiles = np.unique(np.concatenate([p[recent_train].ravel() for p in profile_indices.values()]))
    train_profiles = train_profiles[train_profiles < len(keys)]
    state, normalized, records = shared.fit_training_profiles(
        raw, keys, keys.iloc[train_profiles][shared.KEYS].itertuples(index=False, name=None),
        source_manifest["feature_names"], original["binary_features"],
    )
    normalized = np.concatenate([normalized, np.zeros((1, raw.shape[1]), dtype=np.float32)])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-historical-", dir=output.parent) as temporary:
        staging = Path(temporary) / "data"
        staging.mkdir()
        for name, rows in splits.items():
            write_split(staging, name, rows, games, arrays, profile_indices, normalized)
        shared._write(staging / "preprocessing.json", state)
        shared._write(staging / "training_profile_keys.json", records)
        shared._write(staging / "feature_manifest.json", dict(
            source_manifest, preprocessing_fit_partition="recent_seasons_in_chronological_train",
            preprocessing_refit=True))
        manifest = dict(split="historical", grouping="calendar date", source_dir=str(source),
                        source_sha256=hashes, target_game_counts=TARGET_COUNTS,
                        split_game_counts={name: len(rows) for name, rows in splits.items()},
                        split_dates=dates, preprocessing_recent_train_games=len(recent_train),
                        output_sha256={path.name: shared._hash(path) for path in sorted(staging.iterdir())})
        shared._write(staging / "split_manifest.json", manifest)
        staging.rename(output)
    for name, date_range in dates.items():
        print(f"{name}: {manifest['split_game_counts'][name]:,} games, "
              f"{date_range['min']} through {date_range['max']}", flush=True)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    prepare(**vars(parser.parse_args()))

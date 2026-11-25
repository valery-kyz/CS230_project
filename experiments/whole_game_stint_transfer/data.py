"""Put the chronological stint lineups in the frozen whole-game feature space."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stints_ridge_pairs.data import (
    DEFAULT_DATA_DIR,
    FEATURE_COUNT,
    PLAYER_COLUMNS,
    StintSplit,
    load_feature_manifest,
    load_split,
)
from experiments.whole_game_shuffled.prepare_six_seasons import FEATURE_PLAN, cleaned_profiles
from whole_game.data_engineering.features import transform
from whole_game.data_engineering.prepare import KEYS


DEFAULT_WHOLE_GAME_DATA_DIR = Path(__file__).resolve().parents[1] / "whole_game_training_seasons/data_historical"


def _read_json(path):
    return json.loads(path.read_text())


def _check_hash(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Frozen whole-game input hash differs for {path}")


def _frozen_profiles(directory):
    split_manifest = _read_json(directory / "split_manifest.json")
    for name in ("feature_manifest.json", "preprocessing.json"):
        _check_hash(directory / name, split_manifest["output_sha256"][name])
    manifest = _read_json(directory / "feature_manifest.json")
    state = _read_json(directory / "preprocessing.json")
    names = state["feature_names"]
    if (split_manifest.get("split") != "historical" or split_manifest.get("grouping") != "calendar date"
            or names != manifest["feature_names"] or len(names) != FEATURE_COUNT
            or manifest.get("cleaning_version") != "profiles_v2"
            or manifest.get("feature_timing") != "same_season_final"):
        raise ValueError("Require the frozen historical whole-game data with 507 same-season features")

    source = Path(split_manifest["source_dir"])
    if not source.is_dir():
        source = directory.parents[1] / "whole_game_shuffled/data_6seasons/seed_42"
    for name in ("profile_keys.parquet", "raw_profiles.npy"):
        _check_hash(source / name, split_manifest["source_sha256"][name])
    keys = pd.read_parquet(source / "profile_keys.parquet", columns=KEYS)
    raw = np.load(source / "raw_profiles.npy", allow_pickle=False)
    if (keys.isna().any().any() or keys.duplicated(KEYS).any()
            or raw.shape != (len(keys), FEATURE_COUNT) or raw.dtype != np.float32):
        raise ValueError("Invalid frozen whole-game season, phase and player profile rows")
    return keys, raw, state, manifest, split_manifest, source


def _requested_keys(directory, split):
    # The stint loader already checks input alignment and player identities.
    audit = pd.read_parquet(directory / f"{split.split}_audit.parquet", columns=[*KEYS[:2], *PLAYER_COLUMNS])
    indices = np.column_stack((split.home_index, split.away_index)).ravel()
    first = np.full(len(split.profiles), len(indices), dtype=np.int64)
    np.minimum.at(first, indices, np.arange(len(indices), dtype=np.int64))
    if np.any(first == len(indices)):
        raise ValueError("A compact stint profile is missing all lineup appearances")
    stint_rows, lineup_slots = np.divmod(first, len(PLAYER_COLUMNS))
    keys = audit[KEYS[:2]].iloc[stint_rows].reset_index(drop=True)
    keys["player_id"] = audit[PLAYER_COLUMNS].to_numpy()[stint_rows, lineup_slots]
    if keys.duplicated(KEYS).any():
        raise ValueError("Multiple compact vectors were assigned to one season, phase and player key")
    return keys


def _additional_raw_profiles(requested, manifest, split_manifest, source):
    # Apply the same cleaning and missing-profile flags used before the frozen
    # whole-game scaler. This does not fit any preprocessing parameters.
    config_file = source / "config.json"
    _check_hash(config_file, split_manifest["source_sha256"][config_file.name])
    recorded = _read_json(config_file)["source_sha256"]
    raw_root = Path(manifest["baseline_data_dir"])
    if not raw_root.is_dir():
        raw_root = FEATURE_PLAN.parent / "raw_6seasons"
    for suffix, path in (("profiles/profiles.parquet", raw_root / "profiles/profiles.parquet"),
                         ("profiles/feature_manifest.json", raw_root / "profiles/feature_manifest.json"),
                         ("feature_plan.json", FEATURE_PLAN)):
        expected = [value for name, value in recorded.items() if name.endswith("/" + suffix)]
        if len(expected) != 1:
            raise ValueError(f"Missing historical source digest for {suffix}")
        _check_hash(path, expected[0])
    plan = _read_json(FEATURE_PLAN)
    if (plan["feature_names"] != manifest["feature_names"]
            or plan["source_feature_names"] != manifest["source_feature_names"]
            or plan["missing_fraction_denominator"] != manifest["missing_fraction_denominator"]):
        raise ValueError("Historical profile cleaning plan disagrees with the whole-game feature manifest")
    keys, raw, _, _ = cleaned_profiles(requested, raw_root, plan)
    order = pd.MultiIndex.from_frame(keys).get_indexer(pd.MultiIndex.from_frame(requested))
    if np.any(order < 0):
        raise ValueError("Historical profile cleaning failed to represent a requested stint player")
    return raw[order]


def load_transfer_split(data_dir, whole_game_data_dir, split) -> StintSplit:
    """Load stint labels and exposure with the exact historical normalization."""
    data_dir = Path(data_dir)
    whole_game_data_dir = Path(whole_game_data_dir).resolve()
    keys, raw, state, manifest, split_manifest, source = _frozen_profiles(whole_game_data_dir)
    stint_manifest = load_feature_manifest(data_dir)
    if any(stint_manifest.get(name) != manifest.get(name)
           for name in ("feature_names", "cleaning_version", "feature_timing")):
        raise ValueError("Stint and whole-game inputs must have the same feature order, cleaning and timing")

    stint_split = load_split(data_dir, split)
    dates = split_manifest["split_dates"][split]
    if stint_split.dates.min() < np.datetime64(dates["min"]) or stint_split.dates.max() > np.datetime64(dates["max"]):
        raise ValueError(f"{split}: stint dates extend outside the corresponding whole-game partition")

    requested = _requested_keys(data_dir, stint_split)
    cached = pd.MultiIndex.from_frame(keys).get_indexer(pd.MultiIndex.from_frame(requested))
    known = cached >= 0
    raw_stints = np.empty_like(stint_split.profiles)
    raw_stints[known] = raw[cached[known]]
    if not known.all():
        raw_stints[~known] = _additional_raw_profiles(requested.loc[~known], manifest, split_manifest, source)
    return replace(stint_split, profiles=transform(raw_stints, state))

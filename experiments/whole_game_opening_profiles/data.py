"""Join projected rotations to previous regular-season player profiles."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd

from experiments.whole_game_shuffled.prepare import KEYS, fit_training_profiles, shuffled_indices
from experiments.whole_game_shuffled.prepare_six_seasons import EXPECTED_SEASONS
from experiments.whole_game_team_history.data import ROOT as HISTORY_ROOT, game_cohort
from experiments.whole_game_training_seasons.historical import DATA_HISTORICAL
from experiments.whole_game_training_seasons.prepare import DEFAULT_SOURCE as PROFILE_SOURCE
from model.common import file_hash, write_json
from whole_game.data_engineering.features import transform


PROJECTION_SOURCE = HISTORY_ROOT / "outputs" / "chronological" / "data"
PARTITIONS = ("train", "dev", "test")
PRIOR_SEASONS = dict(zip(EXPECTED_SEASONS[1:], EXPECTED_SEASONS[:-1]))
REGULAR_SEASON = "Regular Season"
MISSING_FLAG = "missing_previous_regular_season_profile"
PROFILE_FEATURES = 507
SIDES = ("home", "away")
ROTATIONS = ("home_weights", "away_weights", "home_coplay", "away_coplay", "cross_coplay",
             "home_player_ids", "away_player_ids")
IDENTIFIERS = ("margin", "game_ids", "source_indices", "game_dates")
PROFILE_FILES = ("config.json", "feature_manifest.json", "preprocessing.json",
                 "profile_keys.parquet", "raw_profiles.npy")


def _read(path):
    return json.loads(path.read_text())


def load_projection():
    cohort = game_cohort().set_index("game_id", drop=False)
    games, arrays = [], []
    for partition in PARTITIONS:
        with np.load(PROJECTION_SOURCE / f"{partition}.npz", allow_pickle=False) as saved:
            values = {name: saved[name] for name in (*ROTATIONS, *IDENTIFIERS)}
        by_id = cohort.loc[values["game_ids"]]
        if (len(by_id) != len(values["game_ids"]) or by_id.game_id.duplicated().any()
                or not by_id.split.eq(partition).all()
                or not np.array_equal(by_id.source_cohort_index, values["source_indices"])
                or not np.array_equal(by_id.game_date.to_numpy(dtype="datetime64[D]"), values["game_dates"])
                or not np.array_equal(by_id.home_points - by_id.away_points, values["margin"])):
            raise ValueError(f"Projected game inputs disagree with the source audit for {partition}")
        eligible = by_id.season.isin(PRIOR_SEASONS).to_numpy()
        games.append(by_id.loc[eligible])
        arrays.append({key: array[eligible] for key, array in values.items()})
    games = pd.concat(games, ignore_index=True)
    if (games.game_id.duplicated().any() or not games.game_date.is_monotonic_increasing
            or set(games.season.unique()) != set(PRIOR_SEASONS)):
        raise ValueError("Require unique projected games in all five target seasons")
    values = {key: np.concatenate([partition[key] for partition in arrays])
              for key in (*ROTATIONS, *IDENTIFIERS)}
    for side in SIDES:
        minutes, player_ids = (values[f"{side}_{name}"] for name in ("weights", "player_ids"))
        if (minutes.shape != player_ids.shape or np.any(minutes < 0)
                or not np.allclose(minutes.sum(1), 1.)
                or not np.array_equal(minutes > 0, player_ids > 0)):
            raise ValueError(f"Projected minutes and roster slots disagree on the {side} side")
    return games, values


def load_profiles():
    manifest = _read(PROFILE_SOURCE / "feature_manifest.json")
    fitted = _read(PROFILE_SOURCE / "preprocessing.json")
    names = manifest["feature_names"]
    if (manifest["cleaning_version"] != "profiles_v2" or manifest["seasons"] != EXPECTED_SEASONS
            or len(names) != PROFILE_FEATURES or names != fitted["feature_names"]
            or "has_season_profile" not in names or "season_stats_missing_fraction" not in names):
        raise ValueError("Require the original audited 507 player features in their verified order")
    keys = pd.read_parquet(PROFILE_SOURCE / "profile_keys.parquet")
    raw = np.load(PROFILE_SOURCE / "raw_profiles.npy", allow_pickle=False)
    if (raw.shape != (len(keys), PROFILE_FEATURES) or raw.dtype != np.float32
            or keys.duplicated(KEYS).any() or np.isinf(raw).any()):
        raise ValueError("Unscaled profile values must align with distinct profile keys")
    available = (keys.season.isin(PRIOR_SEASONS.values()).to_numpy()
                 & keys.season_type.eq(REGULAR_SEASON).to_numpy()
                 & (raw[:, names.index("has_season_profile")] == 1.))
    return keys.loc[available].reset_index(drop=True), raw[available], names, fitted["binary_features"]


def opening_indices(games, values, keys):
    previous = games.season.map(PRIOR_SEASONS).to_numpy(dtype=str)
    lookup = pd.MultiIndex.from_frame(keys[["season", "player_id"]])
    indices = {}
    for side in SIDES:
        players = values[f"{side}_player_ids"]
        requested = pd.MultiIndex.from_arrays((np.repeat(previous, players.shape[1]), players.ravel()),
                                              names=lookup.names)
        matched = lookup.get_indexer(requested).reshape(players.shape)
        positive = matched >= 0
        if (np.any(positive & (players <= 0))
                or not np.array_equal(keys.season.to_numpy()[matched[positive]],
                                      np.broadcast_to(previous[:, None], players.shape)[positive])):
            raise ValueError("Resolved roster slots must come from the prior regular season")
        indices[side] = matched
    return indices


def normalize_profiles(raw, keys, names, binary, indices, train):
    used = np.unique(np.concatenate([indices[side][train].ravel() for side in SIDES]))
    used = used[used >= 0]
    training_keys = keys.iloc[used][KEYS].itertuples(index=False, name=None)
    state, normalized, records = fit_training_profiles(raw, keys, training_keys, names, binary)
    fallback = np.full((1, PROFILE_FEATURES), np.nan)
    fallback[0, names.index("has_season_profile")] = 0.
    fallback[0, names.index("season_stats_missing_fraction")] = 1.
    # The extra two rows are training-derived fallback and the inactive slot.
    table = np.zeros((len(keys) + 2, PROFILE_FEATURES + 1), dtype=np.float32)
    table[:len(keys), :PROFILE_FEATURES] = normalized
    table[len(keys), :PROFILE_FEATURES] = transform(fallback, state)[0]
    table[len(keys), -1] = 1.
    return table, state, records


def profile_coverage(indices, values, rows):
    active, matched, total_minutes, matched_minutes = 0, 0, 0., 0.
    for side in SIDES:
        weights = values[f"{side}_weights"][rows]
        available = indices[side][rows] >= 0
        active += int((weights > 0).sum())
        matched += int(available.sum())
        total_minutes += float(weights.sum(dtype=np.float64))
        matched_minutes += float(weights[available].sum(dtype=np.float64))
    return dict(active_player_slots=active, matched_player_slots=matched, slot_fraction=matched / active,
                minute_share_fraction=matched_minutes / total_minutes)


def source_fingerprints():
    profile_paths = {name: PROFILE_SOURCE / name for name in PROFILE_FILES}
    known = _read(profile_paths["config.json"])["output_sha256"]
    hashes = {str(path): file_hash(path) for path in profile_paths.values()}
    for name in ("preprocessing.json", "profile_keys.parquet", "raw_profiles.npy"):
        if hashes[str(profile_paths[name])] != known[name]:
            raise ValueError(f"Original unscaled profile source changed: {name}")
    for partition in PARTITIONS:
        for path in (PROJECTION_SOURCE / f"{partition}.npz", DATA_HISTORICAL / f"{partition}_audit.parquet"):
            hashes[str(path)] = file_hash(path)
    return hashes


def prepare(output: Path, protocol: str, seed: int | None = None) -> dict:
    """Create a compact, match-aligned partition with one normalized profile table."""
    output = Path(output)
    if protocol not in ("chronological", "shuffled") or (protocol == "shuffled" and seed is None):
        raise ValueError("Choose a chronological split or a seeded whole-game shuffle")
    seed = int(seed) if protocol == "shuffled" else None
    hashes = source_fingerprints()
    manifest = output / "data.json"
    if manifest.is_file():
        info = _read(manifest)
        if info["protocol"] != protocol or info["split_seed"] != seed or info["source_sha256"] != hashes:
            raise ValueError(f"Existing data at {output} do not match the requested split and source")
        return info
    games, values = load_projection()
    keys, raw, names, binary = load_profiles()
    indices = opening_indices(games, values, keys)
    historical = {name: np.flatnonzero(games.split.eq(name).to_numpy()) for name in PARTITIONS}
    counts = {name: len(rows) for name, rows in historical.items()}
    splits = historical if protocol == "chronological" else shuffled_indices(len(games), seed, counts)
    table, state, records = normalize_profiles(raw, keys, names, binary, indices, splits["train"])
    info = dict(protocol=protocol, split_seed=seed, game_counts=counts, target_seasons=list(PRIOR_SEASONS),
                prior_seasons=PRIOR_SEASONS, prior_phase=REGULAR_SEASON,
                player_feature_count=PROFILE_FEATURES + 1, feature_names=[*names, MISSING_FLAG],
                training_profile_keys_count=len(records), source_sha256=hashes,
                date_bounds={}, profile_coverage={}, season_counts={})

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=output) as temporary:
        staging = Path(temporary)
        np.save(staging / "normalized_profiles.npy", table, allow_pickle=False)
        write_json(staging / "preprocessing.json", state)
        write_json(staging / "training_profile_keys.json", records)
        for name, rows in splits.items():
            dated = games.iloc[rows]
            info["date_bounds"][name] = [dated.game_date.min().date().isoformat(),
                                         dated.game_date.max().date().isoformat()]
            info["season_counts"][name] = {str(s): int(n) for s, n in dated.season.value_counts().items()}
            info["profile_coverage"][name] = profile_coverage(indices, values, rows)
            roster = {}
            for side in SIDES:
                active = values[f"{side}_weights"][rows] > 0
                lookup = indices[side][rows]
                missing = active & (lookup < 0)
                roster[f"{side}_profile_indices"] = np.where(active,
                    np.where(missing, len(keys), lookup), len(keys) + 1).astype(np.int32)
                roster[f"{side}_profile_missing"] = missing
            np.savez(staging / f"{name}.npz", **roster, **{key: array[rows] for key, array in values.items()})
        for path in staging.iterdir():
            os.replace(path, output / path.name)
        write_json(staging / "data.json", info)
        os.replace(staging / "data.json", manifest)
    return info


def load_split(folder: Path, split: str) -> SimpleNamespace:
    """Load model tensors from the profile table and indexed projected roster."""
    if split not in PARTITIONS:
        raise ValueError(f"Unknown split: {split}")
    folder = Path(folder)
    table = np.load(folder / "normalized_profiles.npy", allow_pickle=False)
    with np.load(folder / f"{split}.npz", allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    for side in SIDES:
        indices = arrays.pop(f"{side}_profile_indices")
        if np.any((indices < 0) | (indices >= len(table))):
            raise ValueError(f"Invalid profile references on the {side} side")
        arrays[side] = table[indices]
    return SimpleNamespace(**arrays)

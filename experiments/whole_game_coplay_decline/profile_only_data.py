"""Change player-profile timing while preserving the retrospective inputs."""

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.whole_game_identity_ablation.data import DEFAULT_ROSTER, _roster_players
from experiments.whole_game_opening_profiles import data as opening
from experiments.whole_game_shuffled import run as shared
from experiments.whole_game_shuffled.prepare import KEYS, fit_training_profiles
from experiments.whole_game_training_seasons.historical import DATA_HISTORICAL
from experiments.whole_game_training_seasons.prepare import DEFAULT_OUTPUT, RECENT
from model.common import file_hash, write_json


PARTITIONS = ("train", "dev", "test")
SIDES = ("home", "away")
FEATURE_COUNT = 507
GRAPH_INPUTS = (*shared.CORE[2:], *shared.GRAPHS, "score")


def _selection(source, split):
    audit = pd.read_parquet(source / f"{split}_audit.parquet").sort_values("array_index").reset_index(drop=True)
    indices = np.load(source / f"{split}_source_indices.npy", allow_pickle=False)
    if (audit.game_id.duplicated().any() or not audit.split.eq(split).all()
            or not np.array_equal(audit.array_index, np.arange(len(audit)))
            or not np.array_equal(audit.source_cohort_index, indices)):
        raise ValueError(f"Original game audit and archive disagree in {source}/{split}")
    rows = np.flatnonzero(audit.season.isin(opening.PRIOR_SEASONS).to_numpy())
    if not len(rows):
        raise ValueError(f"No games in the requested five seasons in {source}/{split}")
    with np.load(source / f"{split}.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in (*shared.CORE[2:], "score")}
    if not np.array_equal(arrays["score"], audit.home_points - audit.away_points):
        raise ValueError(f"Scores disagree in {source}/{split}")
    rosters = _roster_players(shared.GameData(arrays, audit, indices), DEFAULT_ROSTER)
    weights = {side: arrays[f"{side}_weights"][rows] for side in SIDES}
    players = {side: roster[rows] for side, roster in zip(SIDES, rosters)}
    return rows, audit.iloc[rows], indices[rows], players, weights


def _roster_keys(audit, roster, *, previous):
    side_keys = {}
    if previous:
        season = audit.season.map(opening.PRIOR_SEASONS).to_numpy()
        phase = np.full(len(audit), opening.REGULAR_SEASON, dtype=object)
    else:
        season, phase = audit.season.to_numpy(), audit.season_type.to_numpy()
    for side, players in roster.items():
        game_rows = np.where(players > 0)[0]
        side_keys[side] = pd.MultiIndex.from_arrays(
            (season[game_rows], phase[game_rows], players[players > 0]), names=KEYS
        )
    return side_keys


def _coverage(indices, rosters, weights, available):
    total_slots, known_slots, known_minutes, total_minutes = 0, 0, 0., 0.
    for side in SIDES:
        active = rosters[side] > 0
        known = available[indices[side][active]]
        total_slots += int(active.sum())
        known_slots += int(known.sum())
        known_minutes += float(weights[side][active][known].sum(dtype=np.float64))
        total_minutes += float(weights[side].sum(dtype=np.float64))
    return dict(active_player_slots=total_slots, matched_player_slots=known_slots,
                slot_fraction=known_slots / total_slots, minute_share_fraction=known_minutes / total_minutes)


def _indexed_rosters(selections, requests, keys):
    lookup = pd.MultiIndex.from_frame(keys)
    result = {}
    for split, (_, _, _, roster, _) in selections.items():
        result[split] = {}
        for side, player_ids in roster.items():
            matched = lookup.get_indexer(requests[split][side])
            if np.any(matched < 0):
                raise ValueError(f"An active {side} roster slot has no profile at {split}")
            shape = np.full(player_ids.shape, len(keys), dtype=np.int32)
            shape[player_ids > 0] = matched
            result[split][side] = shape
    return result


def _prepare_source(output, protocol, split_seed, source, keys, raw, names, binary, raw_hashes):
    selections = {split: _selection(source, split) for split in PARTITIONS}
    games = pd.concat([row[1] for row in selections.values()], ignore_index=True)
    if games.game_id.duplicated().any() or set(games.season.unique()) != set(opening.PRIOR_SEASONS):
        raise ValueError("Requested five-season cohort must keep disjoint original partitions")
    if protocol == "chronological" and any(
        selections[a][1].game_date.max() >= selections[b][1].game_date.min()
        for a, b in zip(PARTITIONS, PARTITIONS[1:])
    ):
        raise ValueError("Chronological partitions overlap or are out of order")

    final_requests = {split: _roster_keys(audit, roster, previous=False)
                      for split, (_, audit, _, roster, _) in selections.items()}
    final_indices = _indexed_rosters(selections, final_requests, keys)
    opening_requests = {split: _roster_keys(audit, roster, previous=True)
                        for split, (_, audit, _, roster, _) in selections.items()}
    requested = pd.MultiIndex.from_tuples(
        sorted({key for sides in opening_requests.values() for values in sides.values() for key in values}),
        names=KEYS,
    )
    raw_positions = pd.MultiIndex.from_frame(keys).get_indexer(requested)
    matched = raw_positions >= 0
    opening_raw = np.full((len(requested), FEATURE_COUNT), np.nan, dtype=np.float32)
    has_profile = names.index("has_season_profile")
    missing_fraction = names.index("season_stats_missing_fraction")
    opening_raw[:, has_profile] = 0.
    opening_raw[:, missing_fraction] = 1.
    opening_raw[matched] = raw[raw_positions[matched]]
    opening_keys = requested.to_frame(index=False)
    opening_indices = _indexed_rosters(selections, opening_requests, opening_keys)

    recent_train = selections["train"][1].season.isin(RECENT).to_numpy()
    train_indices = np.unique(np.concatenate(
        [opening_indices["train"][side][recent_train].ravel() for side in SIDES]
    ))
    train_indices = train_indices[train_indices < len(opening_keys)]
    state, normalized, records = fit_training_profiles(
        opening_raw, opening_keys, opening_keys.iloc[train_indices].itertuples(index=False, name=None), names, binary
    )
    table = np.vstack((normalized, np.zeros((1, FEATURE_COUNT), dtype=np.float32)))

    files = [source / "preprocessing.json"]
    for split in PARTITIONS:
        files.extend(source / name for name in (
            f"{split}.npz", f"{split}_audit.parquet", f"{split}_source_indices.npy"
        ))
    hashes = {**raw_hashes, **{str(path): file_hash(path) for path in files}}
    folders = {}
    for timing, indexed, available in (("final", final_indices, raw[:, has_profile] == 1),
                                       ("opening", opening_indices, opening_raw[:, has_profile] == 1)):
        cell = f"{timing}_actual"
        folder = output / protocol / cell
        if split_seed is not None:
            folder /= f"seed_{split_seed}"
        folder.mkdir(parents=True, exist_ok=True)
        info = dict(protocol=protocol, split_seed=split_seed, profile_timing=timing,
                    rotation_inputs="original_observed", end_season_source=str(source),
                    target_seasons=list(opening.PRIOR_SEASONS), player_feature_count=FEATURE_COUNT,
                    feature_names=names, source_sha256=hashes,
                    game_counts={split: len(rows) for split, (rows, *_) in selections.items()},
                    profile_coverage={split: _coverage(indexed[split], roster, weights, available)
                                      for split, (_, _, _, roster, weights) in selections.items()},
                    preprocessing_fit="unique profiles from recent three target seasons in training")
        manifest = folder / "data.json"
        if manifest.is_file():
            if shared.read(manifest) != info:
                raise ValueError(f"Existing data at {folder} do not match the requested source")
        else:
            if timing == "opening":
                np.save(folder / "normalized_profiles.npy", table, allow_pickle=False)
                write_json(folder / "preprocessing.json", state)
                write_json(folder / "training_profile_keys.json", records)
            for split, (rows, _, indices, _, _) in selections.items():
                slots = indexed[split] if timing == "opening" else {}
                np.savez(folder / f"{split}_selection.npz", rows=rows, source_indices=indices, **slots)
            write_json(manifest, info)
        folders[cell] = folder
    return folders


def prepare(output: Path, seeds: tuple[int, ...]) -> dict[str, dict[str, dict[int, Path]]]:
    """Match the existing five-season subset of each retrospective split."""
    output = Path(output)
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Require one or more distinct training seeds")
    # This also validates the audited unscaled source and preserves the native feature order.
    _, _, names, binary = opening.load_profiles()
    keys = pd.read_parquet(opening.PROFILE_SOURCE / "profile_keys.parquet")
    raw = np.load(opening.PROFILE_SOURCE / "raw_profiles.npy", allow_pickle=False)
    paths = [opening.PROFILE_SOURCE / name for name in opening.PROFILE_FILES] + [DEFAULT_ROSTER]
    hashes = {str(path): file_hash(path) for path in paths}
    expected_hashes = shared.read(opening.PROFILE_SOURCE / "config.json")["output_sha256"]
    for path in paths:
        if path.name in expected_hashes and hashes[str(path)] != expected_hashes[path.name]:
            raise ValueError(f"Frozen profile or roster source changed: {path}")

    result = {"chronological": {}, "shuffled": {}}
    historical = _prepare_source(output, "chronological", None, DATA_HISTORICAL, keys, raw, names, binary, hashes)
    for cell, folder in historical.items():
        result["chronological"][cell] = {seed: folder for seed in seeds}
    for seed in seeds:
        source = DEFAULT_OUTPUT / "all_six" / f"seed_{seed}"
        folders = _prepare_source(output, "shuffled", seed, source, keys, raw, names, binary, hashes)
        for cell, folder in folders.items():
            result["shuffled"].setdefault(cell, {})[seed] = folder
    return result


def _read_audit(source, split, rows, indices, count):
    if split not in PARTITIONS:
        raise ValueError(f"Unknown split: {split}")
    audit = pd.read_parquet(source / f"{split}_audit.parquet").sort_values("array_index").iloc[rows].copy()
    if (len(rows) != count or not np.array_equal(audit.source_cohort_index, indices)
            or not np.array_equal(audit.array_index, rows)):
        raise ValueError(f"Frozen source order changed at {source}/{split}")
    audit["array_index"] = np.arange(len(audit))
    return audit.reset_index(drop=True)


def read_audit(folder: Path, split: str) -> pd.DataFrame:
    """Read matched game metadata without loading any model tensors."""
    folder = Path(folder)
    info = shared.read(folder / "data.json")
    source = Path(info["end_season_source"])
    with np.load(folder / f"{split}_selection.npz", allow_pickle=False) as selection:
        return _read_audit(source, split, selection["rows"], selection["source_indices"],
                           info["game_counts"][split])


def load_split(folder: Path, split: str) -> shared.GameData:
    """Read one native 507-feature split using the unchanged archived rotations."""
    folder = Path(folder)
    info = shared.read(folder / "data.json")
    source = Path(info["end_season_source"])
    with np.load(folder / f"{split}_selection.npz", allow_pickle=False) as selection:
        rows, indices = selection["rows"], selection["source_indices"]
        is_opening = info["profile_timing"] == "opening"
        if is_opening:
            table = np.load(folder / "normalized_profiles.npy", allow_pickle=False)
            profiles = {side: table[selection[side]] for side in SIDES}
    audit = _read_audit(source, split, rows, indices, info["game_counts"][split])

    with np.load(source / f"{split}.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key][rows] for key in GRAPH_INPUTS}
        arrays.update(profiles if is_opening else {side: archive[side][rows] for side in SIDES})
    if (not np.array_equal(arrays["score"], audit.home_points - audit.away_points)
            or any(not np.isfinite(value).all() or value.dtype != np.float32 for value in arrays.values())):
        raise ValueError(f"Invalid original targets or model inputs in {source}/{split}")
    for side in SIDES:
        weights, features = arrays[f"{side}_weights"], arrays[side]
        if features.shape != (*weights.shape, FEATURE_COUNT) or np.any(features[weights == 0] != 0):
            raise ValueError(f"Invalid {side} 507-feature roster or padding in {source}/{split}")
    return shared.GameData(arrays, audit, indices)

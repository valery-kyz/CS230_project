"""Build matched opening/final profile and projected/actual rotation inputs."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments.whole_game_identity_ablation.data import DEFAULT_ROSTER, _roster_players
from experiments.whole_game_opening_profiles import data as opening
from experiments.whole_game_opening_profiles.data import load_split as load_split
from experiments.whole_game_shuffled.run import GRAPHS, GameData
from model.common import file_hash, write_json


OPENING_PREPARED = Path(opening.__file__).resolve().parent / "outputs" / "matched" / "data" / "chronological"
ACTUAL = opening.DATA_HISTORICAL
PARTITIONS = opening.PARTITIONS
SIDES = opening.SIDES
ROTATION_INPUTS = ("home_weights", "away_weights", *GRAPHS)
CELLS = {
    "opening_projected": ("opening", "projected"),
    "opening_actual": ("opening", "actual"),
    "final_projected": ("final", "projected"),
    "final_actual": ("final", "actual"),
}


def _read(path):
    return json.loads(path.read_text())


def _source_fingerprints():
    hashes = opening.source_fingerprints()
    manifest = _read(ACTUAL / "split_manifest.json")
    roster_hash = file_hash(DEFAULT_ROSTER)
    if roster_hash != manifest["source_sha256"][DEFAULT_ROSTER.name]:
        raise ValueError("Observed roster rows disagree with the frozen historical source")
    hashes[str(DEFAULT_ROSTER)] = roster_hash
    for partition in PARTITIONS:
        path = ACTUAL / f"{partition}.npz"
        digest = file_hash(path)
        if digest != manifest["output_sha256"][path.name]:
            raise ValueError(f"Historical rotation archive changed: {path}")
        hashes[str(path)] = digest
    for name in ("data.json", "normalized_profiles.npy", *(f"{part}.npz" for part in PARTITIONS)):
        path = OPENING_PREPARED / name
        hashes[str(path)] = file_hash(path)
    return hashes


def _observed_rotations(games, projected, partitions):
    pieces = []
    for name, rows in partitions.items():
        audit = pd.read_parquet(ACTUAL / f"{name}_audit.parquet").sort_values("array_index")
        indices = audit.source_cohort_index.to_numpy()
        if (audit.game_id.duplicated().any() or not audit.split.eq(name).all()
                or not np.array_equal(audit.array_index, np.arange(len(audit)))):
            raise ValueError(f"Invalid historical game audit for {name}")
        with np.load(ACTUAL / f"{name}.npz", allow_pickle=False) as archive:
            actual = {key: archive[key] for key in (*ROTATION_INPUTS, "score")}
        if (any(value.dtype != np.float32 or len(value) != len(audit) or not np.isfinite(value).all()
                for value in actual.values())
                or not np.array_equal(actual["score"], audit.home_points - audit.away_points)):
            raise ValueError(f"Invalid observed inputs for {name}")
        positions = pd.Index(audit.game_id).get_indexer(games.game_id.iloc[rows])
        if (np.any(positions < 0)
                or not np.array_equal(indices[positions], projected["source_indices"][rows])
                or not np.array_equal(audit.game_date.to_numpy(dtype="datetime64[D]")[positions],
                                      projected["game_dates"][rows])
                or not np.array_equal(actual["score"][positions], projected["margin"][rows])):
            raise ValueError(f"Projected and observed game rows differ for {name}")
        rosters = _roster_players(GameData(actual, audit, indices), DEFAULT_ROSTER)
        selected = {key: actual[key][positions] for key in ROTATION_INPUTS}
        selected.update({f"{side}_player_ids": team[positions] for side, team in zip(SIDES, rosters)})
        pieces.append(selected)
    return {**{key: projected[key] for key in opening.IDENTIFIERS},
            **{key: np.concatenate([piece[key] for piece in pieces]) for key in opening.ROTATIONS}}


def _final_profiles(names):
    keys = pd.read_parquet(opening.PROFILE_SOURCE / "profile_keys.parquet")
    raw = np.load(opening.PROFILE_SOURCE / "raw_profiles.npy", allow_pickle=False)
    available = (keys.season.isin(opening.PRIOR_SEASONS).to_numpy()
                 & keys.season_type.eq(opening.REGULAR_SEASON).to_numpy()
                 & (raw[:, names.index("has_season_profile")] == 1.))
    return keys.loc[available].reset_index(drop=True), raw[available]


def _profile_indices(games, values, keys, timing):
    if timing == "opening":
        return opening.opening_indices(games, values, keys)
    lookup = pd.MultiIndex.from_frame(keys[["season", "player_id"]])
    seasons = games.season.to_numpy(dtype=str)
    result = {}
    for side in SIDES:
        players = values[f"{side}_player_ids"]
        request = pd.MultiIndex.from_arrays((np.repeat(seasons, players.shape[1]), players.ravel()),
                                            names=lookup.names)
        matched = lookup.get_indexer(request).reshape(players.shape)
        if np.any((matched >= 0) & (players <= 0)):
            raise ValueError("An inactive player slot has a matched profile")
        result[side] = matched
    return result


def _write_cell(path, reference, timing, rotation, values, partitions, keys, indices,
                table, state, records, hashes):
    info = dict(reference, profile_timing=timing, rotation_inputs=rotation,
                feature_names=[*reference["feature_names"][:-1], "missing_regular_season_profile"],
                training_profile_keys_count=len(records), source_sha256=hashes,
                prior_seasons=opening.PRIOR_SEASONS if timing == "opening" else {},
                profile_coverage={name: opening.profile_coverage(indices, values, rows)
                                  for name, rows in partitions.items()})
    manifest = path / "data.json"
    if manifest.is_file():
        if _read(manifest) != info:
            raise ValueError(f"Existing input metadata disagree for {path}")
        return
    path.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=path) as temporary:
        stage = Path(temporary)
        np.save(stage / "normalized_profiles.npy", table, allow_pickle=False)
        write_json(stage / "preprocessing.json", state)
        write_json(stage / "training_profile_keys.json", records)
        for name, rows in partitions.items():
            roster = {}
            for side in SIDES:
                active = values[f"{side}_weights"][rows] > 0
                lookup = indices[side][rows]
                missing = active & (lookup < 0)
                roster[f"{side}_profile_indices"] = np.where(
                    active, np.where(missing, len(keys), lookup), len(keys) + 1).astype(np.int32)
                roster[f"{side}_profile_missing"] = missing
            np.savez(stage / f"{name}.npz", **roster,
                     **{key: array[rows] for key, array in values.items()})
        for item in stage.iterdir():
            os.replace(item, path / item.name)
        write_json(stage / "data.json", info)
        os.replace(stage / "data.json", manifest)


def prepare_all(output: Path) -> dict[str, Path]:
    """Prepare the 2x2 comparison, fitting each profile scaler on projected training slots."""
    output = Path(output)
    hashes = _source_fingerprints()
    games, projected = opening.load_projection()
    reference = _read(OPENING_PREPARED / "data.json")
    partitions = {name: np.flatnonzero(games.split.eq(name).to_numpy()) for name in PARTITIONS}
    for name, rows in partitions.items():
        with np.load(OPENING_PREPARED / f"{name}.npz", allow_pickle=False) as frozen:
            for key in (*opening.IDENTIFIERS, *opening.ROTATIONS):
                np.testing.assert_array_equal(frozen[key], projected[key][rows], err_msg=f"{name}/{key}")
    rotation_values = {
        "projected": projected,
        "actual": _observed_rotations(games, projected, partitions),
    }
    opening_keys, opening_raw, names, binary = opening.load_profiles()
    final_keys, final_raw = _final_profiles(names)
    profile_sets = {"opening": (opening_keys, opening_raw), "final": (final_keys, final_raw)}
    result = {"opening_projected": OPENING_PREPARED}
    for timing, (keys, raw) in profile_sets.items():
        projected_indices = _profile_indices(games, projected, keys, timing)
        table, state, records = opening.normalize_profiles(
            raw, keys, names, binary, projected_indices, partitions["train"])
        if timing == "opening":
            np.testing.assert_array_equal(table, np.load(OPENING_PREPARED / "normalized_profiles.npy",
                                                       allow_pickle=False))
        for cell, (profile_time, rotation) in CELLS.items():
            if profile_time != timing or cell == "opening_projected":
                continue
            values = rotation_values[rotation]
            indices = projected_indices if rotation == "projected" else _profile_indices(games, values, keys, timing)
            path = output / cell
            _write_cell(path, reference, timing, rotation, values, partitions, keys, indices,
                        table, state, records, hashes)
            result[cell] = path
    return result

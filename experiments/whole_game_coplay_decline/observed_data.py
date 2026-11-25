"""Prepare matched profile-timing comparisons with rotations from observed stints."""

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.whole_game_opening_profiles import data as opening
from model.common import file_hash

from . import data


SHUFFLED_PREPARED = data.OPENING_PREPARED.parent / "shuffled"


def _stint_rotations(games, projected):
    chronological = {
        name: np.flatnonzero(games.split.eq(name).to_numpy()) for name in data.PARTITIONS
    }
    observed = data._observed_rotations(games, projected, chronological)
    expected_seconds = games.game_minutes.to_numpy(dtype=np.float64) * 60 * 5
    for side in data.SIDES:
        seconds = np.diagonal(observed[f"{side}_coplay"], axis1=1, axis2=2)
        team_seconds = seconds.sum(axis=1, keepdims=True, dtype=np.float64)
        if not np.array_equal(seconds > 0, observed[f"{side}_player_ids"] > 0):
            raise ValueError(f"Stint exposure and roster slots disagree on the {side} side")
        if not np.allclose(team_seconds[:, 0], expected_seconds, rtol=0, atol=.01):
            raise ValueError(f"Stint exposure does not cover the audited {side} game clock")
        observed[f"{side}_weights"] = (seconds / team_seconds).astype(np.float32)
    return observed


def _reference_splits(reference_dir, observed, protocol, seed):
    reference = data._read(reference_dir / "data.json")
    if reference["protocol"] != protocol or reference["split_seed"] != seed:
        raise ValueError(f"Unexpected split metadata in {reference_dir}")
    lookup = pd.Index(observed["game_ids"])
    partitions = {}
    for name in data.PARTITIONS:
        with np.load(reference_dir / f"{name}.npz", allow_pickle=False) as saved:
            rows = lookup.get_indexer(saved["game_ids"])
            if len(rows) != reference["game_counts"][name] or np.any(rows < 0):
                raise ValueError(f"Unknown observed game in {reference_dir}/{name}")
            for key in opening.IDENTIFIERS:
                np.testing.assert_array_equal(
                    saved[key], observed[key][rows], err_msg=f"{reference_dir}/{name}/{key}"
                )
        partitions[name] = rows
    joined = np.concatenate(tuple(partitions.values()))
    if not np.array_equal(np.sort(joined), np.arange(len(lookup))):
        raise ValueError(f"Partitions fail to cover each game once in {reference_dir}")
    return reference, partitions


def prepare_observed(output: Path, seeds: tuple[int, ...]) -> dict[str, dict[str, dict[int, Path]]]:
    """Match original split assignments and normalize from observed training rosters."""
    output = Path(output)
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Require one or more distinct training seeds")
    hashes = data._source_fingerprints()
    games, projected = opening.load_projection()
    observed = _stint_rotations(games, projected)
    opening_keys, opening_raw, names, binary = opening.load_profiles()
    final_keys, final_raw = data._final_profiles(names)
    profile_sets = {"opening": (opening_keys, opening_raw), "final": (final_keys, final_raw)}
    matches = {
        timing: data._profile_indices(games, observed, keys, timing)
        for timing, (keys, _) in profile_sets.items()
    }

    folders = {}
    for protocol, split_seeds in (("chronological", (None,)), ("shuffled", seeds)):
        folders[protocol] = {}
        for split_seed in split_seeds:
            reference_dir = (data.OPENING_PREPARED if split_seed is None
                             else SHUFFLED_PREPARED / f"seed_{split_seed}")
            reference, partitions = _reference_splits(reference_dir, observed, protocol, split_seed)
            reference.update(minute_weight_source="stint_overlap_diagonal",
                             preprocessing_rosters="observed_stint_training_rosters")
            paths = (reference_dir / name for name in (
                "data.json", *(f"{split}.npz" for split in data.PARTITIONS)
            ))
            split_hashes = {**hashes, **{str(path): file_hash(path) for path in paths}}
            for timing, (keys, raw) in profile_sets.items():
                cell = f"{timing}_actual"
                path = output / protocol / cell
                if split_seed is not None:
                    path /= f"seed_{split_seed}"
                indices = matches[timing]
                table, state, records = opening.normalize_profiles(
                    raw, keys, names, binary, indices, partitions["train"]
                )
                data._write_cell(path, reference, timing, "actual", observed, partitions, keys,
                                 indices, table, state, records, split_hashes)
                folders[protocol].setdefault(cell, {}).update(
                    {seed: path for seed in seeds} if split_seed is None else {split_seed: path}
                )
    return folders

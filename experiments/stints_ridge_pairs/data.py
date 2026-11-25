"""Load prepared chronological stints as a compact table of player profiles."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from experiments.stints_attention_regression import data as source_data


DEFAULT_DATA_DIR = source_data.DEFAULT_DATA_DIR
FEATURE_COUNT = 507
SIDES = ("home", "away")
PLAYER_COLUMNS = [f"{side}_player_{slot}_id" for side in SIDES for slot in range(1, 6)]
CHUNK_ROWS = 4096


@dataclass(frozen=True)
class StintSplit:
    profiles: np.ndarray
    home_index: np.ndarray
    away_index: np.ndarray
    margin: np.ndarray
    duration_seconds: np.ndarray
    game_ids: np.ndarray
    stint_ids: np.ndarray
    dates: np.ndarray
    split: str
    split_policy: str = "chronological"

    def __len__(self):
        return len(self.margin)

    @property
    def minutes(self):
        return self.duration_seconds / np.float32(60.0)


def load_feature_manifest(directory):
    manifest = json.loads((Path(directory) / "feature_manifest.json").read_text())
    names = manifest.get("feature_names")
    if (not isinstance(names, list) or len(names) != FEATURE_COUNT
            or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != FEATURE_COUNT or manifest.get("feature_count", FEATURE_COUNT) != FEATURE_COUNT):
        raise ValueError(f"Expected {FEATURE_COUNT} distinct feature names in the prepared feature manifest")
    return manifest


def _chronological_summary(directory):
    summary = json.loads((Path(directory) / "summary.json").read_text())
    if summary.get("split_policy", "chronological") != "chronological":
        raise ValueError("Ridge pairs require chronological splits with entire games held out")
    source_data.validate_stint_policy(summary)
    return summary


def check_audit_split_separation(directory, splits=("train", "dev", "test")):
    _chronological_summary(directory)
    source_data.check_audit_split_separation(directory, splits=splits)


def _lineup_indices(audit, split):
    if audit[["season", "season_type", *PLAYER_COLUMNS]].isna().any().any():
        raise ValueError(f"{split}: missing season, phase or player ID")
    players = source_data._numbers(audit, PLAYER_COLUMNS, split)
    if (np.any(players <= 0) or np.any(players != np.floor(players)) or np.any(players >= 2**53)
            or np.any(np.diff(np.sort(players, axis=1), axis=1) == 0)):
        raise ValueError(f"{split}: every stint must contain ten distinct positive integer player IDs")
    keys = pd.MultiIndex.from_arrays([
        np.repeat(audit.season.to_numpy(), 10),
        np.repeat(audit.season_type.to_numpy(), 10),
        players.astype(np.int64).ravel(),
    ])
    indices, unique = pd.factorize(keys, sort=False)
    return indices.reshape(-1, 10), len(unique)


def _read_profiles(path, indices, profile_count, split):
    """Read compressed NPY members in chunks and verify every repeated profile."""
    profiles = np.empty((profile_count, FEATURE_COUNT), dtype=np.float32)
    written = np.zeros(profile_count, dtype=bool)
    count = len(indices)
    expected_shape = (count, 5, FEATURE_COUNT)
    rowsize = 5 * FEATURE_COUNT * profiles.dtype.itemsize

    with ZipFile(path) as archive:
        for side_index, side in enumerate(SIDES):
            column = side_index * 5
            with archive.open(f"{side}.npy") as member:
                version = np.lib.format.read_magic(member)
                readers = {(1, 0): np.lib.format.read_array_header_1_0,
                           (2, 0): np.lib.format.read_array_header_2_0}
                if version not in readers:
                    raise ValueError(f"{split}/{side}: unsupported NPY version {version}")
                shape, fortran_order, dtype = readers[version](member)
                if shape != expected_shape or fortran_order or dtype != profiles.dtype:
                    raise ValueError(f"{split}/{side}: expected a row-major float32 array with shape {expected_shape}")

                for start in range(0, count, CHUNK_ROWS):
                    stop = min(start + CHUNK_ROWS, count)
                    size = (stop - start) * rowsize
                    buffer = member.read(size)
                    if len(buffer) != size:
                        raise ValueError(f"{split}/{side}: truncated player tensor")
                    rows = np.frombuffer(buffer, dtype=dtype).reshape(-1, FEATURE_COUNT)
                    row_indices = indices[start:stop, column:column + 5].ravel()
                    unique, first = np.unique(row_indices, return_index=True)
                    new = ~written[unique]
                    profiles[unique[new]] = rows[first[new]]
                    written[unique[new]] = True
                    if not np.array_equal(rows, profiles[row_indices]):
                        raise ValueError(f"{split}/{side}: inconsistent prepared vectors for a repeated player profile")
                if member.read(1):
                    raise ValueError(f"{split}/{side}: unexpected trailing data in the player tensor")

    if not written.all() or not np.isfinite(profiles).all():
        raise ValueError(f"{split}: incomplete or nonfinite prepared player profiles")
    return profiles


def load_split(directory, split, *, min_stint_seconds=0.0):
    """Reuse normalized features, preserving row identity and whole-game assignments."""
    if split not in {"train", "dev", "test"}:
        raise ValueError("Unknown split; use train, dev or test")
    if not np.isfinite(min_stint_seconds) or min_stint_seconds < 0:
        raise ValueError("Minimum stint duration must be finite and nonnegative")
    directory = Path(directory)
    summary = _chronological_summary(directory)
    load_feature_manifest(directory)
    audit_columns = ["game_id", "stint_id", "game_date", "array_index", "split", "season", "season_type",
                     "home_points", "away_points", "duration_seconds", *PLAYER_COLUMNS]
    audit = pd.read_parquet(directory / f"{split}_audit.parquet", columns=audit_columns)
    assignments = source_data._assignment_values(audit, summary, split)
    path = directory / f"{split}.npz"
    with np.load(path, allow_pickle=False) as archive:
        margin, duration = archive["margin"], archive["duration_seconds"]

    count = len(audit)
    if any(array.shape != (count,) or array.dtype != np.float32 or not np.isfinite(array).all()
           for array in (margin, duration)):
        raise ValueError(f"{split}: expected finite float32 margin and duration vectors aligned to the audit")
    points = source_data._numbers(audit, ["home_points", "away_points"], split)
    if (np.any(points < 0) or np.any(points != np.floor(points))
            or not np.array_equal(margin, points[:, 0] - points[:, 1])):
        raise ValueError(f"{split}: archive margin does not match valid audit point totals")
    audit_duration = source_data._numbers(audit, ["duration_seconds"], split)[:, 0]
    if (np.any(duration <= 0) or np.any(audit_duration <= 0)
            or not np.allclose(duration, audit_duration, rtol=1e-6, atol=1e-5)):
        raise ValueError(f"{split}: archive duration does not match positive audit duration")
    prepared_cutoff = summary.get("min_stint_seconds_inclusive", 0.0)
    if np.any(audit_duration < prepared_cutoff) or np.any(duration < prepared_cutoff):
        raise ValueError(f"{split}: stint duration violates the prepared dataset cutoff")

    selected = audit_duration >= min_stint_seconds
    if not selected.any():
        raise ValueError(f"{split}: no stints meet the minimum duration of {min_stint_seconds:g} seconds")
    indices, profile_count = _lineup_indices(audit, split)
    profiles = _read_profiles(path, indices, profile_count, split)
    identities = {name: assignments[name] for name in ("game_ids", "stint_ids", "dates")}
    if not selected.all():
        indices = indices[selected]
        used, inverse = np.unique(indices.ravel(), return_inverse=True)
        indices = inverse.reshape(-1, 10)
        profiles = profiles[used]
        margin, duration = margin[selected], duration[selected]
        identities = {name: values[selected] for name, values in identities.items()}
    return StintSplit(
        profiles=profiles,
        home_index=np.ascontiguousarray(indices[:, :5], dtype=np.int64),
        away_index=np.ascontiguousarray(indices[:, 5:], dtype=np.int64),
        margin=margin,
        duration_seconds=duration,
        split=split,
        **identities,
    )

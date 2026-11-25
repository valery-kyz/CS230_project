"""Adapt the validated six-season stint data to two-point-total prediction.

The prepared player tensors are reused without copying or refitting them here.
The vocabulary is fitted on training player IDs only, independently of season;
unseen development/test players use index zero.  Score labels never enter the
model features, while realized duration is the model's explicit exposure input.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
import json

import numpy as np
import pandas as pd

from experiments.stints_attention_regression import data as source_data


DEFAULT_DATA_DIR = source_data.DEFAULT_DATA_DIR
RANDOM_SPLIT_POLICIES = source_data.RANDOM_SPLIT_POLICIES
PLAYER_COLUMNS = [f"{side}_player_{slot}_id"
                  for side in ("home", "away") for slot in range(1, 6)]


@dataclass(frozen=True)
class ScoringSplit:
    features: dict[str, np.ndarray]
    target: np.ndarray
    game_ids: np.ndarray
    dates: np.ndarray
    stint_ids: np.ndarray
    split: str
    split_policy: str = "chronological"
    split_manifest_id: str | None = None
    source_row_indices: np.ndarray | None = None
    shuffled_row_indices: np.ndarray | None = None
    source_count: int | None = None
    retained_count: int | None = None

    def __len__(self) -> int:
        return len(self.target)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _player_ids(audit, split):
    _require(set(PLAYER_COLUMNS) <= set(audit), f"{split}: audit is missing player ID columns")
    try:
        values = audit[PLAYER_COLUMNS].to_numpy(dtype=np.float64)
    except (ValueError, TypeError) as error:
        raise ValueError(f"{split}: player IDs must be positive integers") from error
    # The float64 bound avoids lossy conversion of arbitrarily large numeric IDs.
    _require(np.isfinite(values).all() and np.all(values > 0)
             and np.all(values == np.floor(values)) and np.all(values < 2 ** 53),
             f"{split}: player IDs must be finite positive integers below 2**53")
    ids = values.astype(np.int64)
    _require(not np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0),
             f"{split}: each stint must contain ten distinct player IDs")
    return ids


def validate_vocabulary(vocabulary):
    """Require canonical positive player keys and contiguous learned indices.

    Zero is deliberately absent from the mapping and reserved for unseen IDs.
    Return a plain JSON-compatible copy so callers can persist it directly.
    """
    _require(isinstance(vocabulary, dict) and bool(vocabulary),
             "Player vocabulary must be a nonempty dictionary")
    result = {}
    for player_id, index in vocabulary.items():
        _require(isinstance(player_id, str) and player_id.isascii() and player_id.isdigit()
                 and 0 < int(player_id) < 2 ** 53 and str(int(player_id)) == player_id,
                 "Vocabulary keys must be canonical positive integer player IDs")
        _require(isinstance(index, Integral) and not isinstance(index, bool) and index > 0,
                 "Vocabulary indices must be positive integers; zero is reserved for unknown players")
        result[player_id] = int(index)
    _require(set(result.values()) == set(range(1, len(result) + 1)),
             "Vocabulary indices must be unique and contiguous from one")
    _require(len(result) < np.iinfo(np.int32).max, "Vocabulary exceeds int32 index range")
    return result


def build_vocabulary(directory):
    """Fit identity embeddings using only the training audit, never dev/test."""
    audit = pd.read_parquet(Path(directory) / "train_audit.parquet", columns=PLAYER_COLUMNS)
    _require(len(audit) > 0, "Training audit must contain at least one stint")
    ids = _player_ids(audit, "train")
    return validate_vocabulary({str(player): index for index, player in
                                enumerate(np.unique(ids), start=1)})


def load_split(directory, split, vocabulary, feature_count=507) -> ScoringSplit:
    """Load one partition, retaining the existing tensor and split validations."""
    vocabulary = validate_vocabulary(vocabulary)
    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text())
    source_data.validate_stint_policy(summary)
    source = source_data.load_split(directory, split, feature_count=feature_count)
    columns = [*PLAYER_COLUMNS, "home_points", "away_points", "game_id", "stint_id", "array_index"]
    audit = pd.read_parquet(directory / f"{split}_audit.parquet", columns=columns)
    _require(len(audit) == len(source)
             and np.array_equal(audit.array_index.to_numpy(), np.arange(len(source)))
             and np.array_equal(audit.game_id.astype(str).to_numpy(), source.game_ids)
             and np.array_equal(audit.stint_id.astype(str).to_numpy(), source.stint_ids),
             f"{split}: scoring audit no longer matches validated tensor assignments")
    ids = _player_ids(audit, split)
    encoded = np.fromiter((vocabulary.get(str(player), 0) for player in ids.ravel()),
                          dtype=np.int32, count=ids.size).reshape(ids.shape)
    # The source loader already checks finite, nonnegative, integer-valued scores
    # and their exact agreement with archive margins.  Recheck the second read
    # as well, since its point totals supply the actual two-column labels.
    try:
        points = audit[["home_points", "away_points"]].to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{split}: scoring targets must be numeric") from error
    _require(np.isfinite(points).all() and np.all(points >= 0)
             and np.all(points == np.floor(points))
             and np.array_equal(points[:, 0] - points[:, 1], source.target[:, 0]),
             f"{split}: invalid or misaligned home/away point targets")
    target = points.astype(np.float32)
    minutes = (source.metadata["duration_seconds"] / np.float32(60.)).reshape(-1, 1)
    _require(np.isfinite(target).all() and np.isfinite(minutes).all() and np.all(minutes > 0),
             f"{split}: point targets and duration must fit finite float32 values")
    features = dict(home_stats=source.features["home"], away_stats=source.features["away"],
                    home_ids=encoded[:, :5], away_ids=encoded[:, 5:], minutes=minutes)
    fields = {name: getattr(source, name) for name in (
        "game_ids", "dates", "stint_ids", "split", "split_policy", "split_manifest_id",
        "source_row_indices", "shuffled_row_indices", "source_count", "retained_count")}
    return ScoringSplit(features=features, target=target, **fields)


def check_split_separation(*splits: ScoringSplit) -> None:
    """Reuse strict chronological separation or explicit random-row provenance."""
    for split in splits:
        _require(len(split) == len(split.game_ids),
                 f"{split.split}: scoring targets and row assignments differ in length")
    source_data.check_split_separation(*splits)


def check_audit_split_separation(directory, splits=("train", "dev", "test")):
    """Validate the complete split manifest without loading large tensors."""
    source_data.check_audit_split_separation(directory, splits=splits)

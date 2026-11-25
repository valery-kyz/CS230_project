"""Read player identities and stint labels without opening player-stat tensors.

The prepared audits are the metadata source of truth. Array order and split
provenance retain the established preparation contract, but neither NPZ files
nor retrospective player profiles are inputs to this experiment.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stints_attention_regression import data as source_data
from experiments.stints_model_improvements.data import CONTEXT_DIM, CONTEXT_NAMES, attach_context
from experiments.stints_shared_mlp.data import (
    PLAYER_COLUMNS, RANDOM_SPLIT_POLICIES, ScoringSplit, _player_ids,
    build_vocabulary, check_audit_split_separation, check_split_separation,
    validate_vocabulary,
)


DEFAULT_DATA_DIR = source_data.DEFAULT_DATA_DIR.with_name(
    "stints_6seasons_unfiltered_features_v2_min60")
MIN_STINT_SECONDS = 60.0


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def load_split(directory, split, vocabulary, use_context=False) -> ScoringSplit:
    """Load IDs, actual minutes and home/away totals from one 60-second split.

    Vocabulary indices are global across seasons, sides and stints, and unknown
    evaluation players map to zero. Points are labels only. Optional context is
    derived from the starting score, clock and lineup metadata by the existing
    context adapter. No fixed player features are read, even for validation.
    """
    _require(split in {"train", "dev", "test"}, "Unknown split; use train, dev or test")
    _require(isinstance(use_context, bool), "use_context must be a boolean")
    vocabulary = validate_vocabulary(vocabulary)
    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text())
    cutoff = source_data.validate_stint_policy(summary)
    _require(cutoff == MIN_STINT_SECONDS,
             "Embedding-only experiment requires an inclusive 60-second cutoff on all splits")
    audit = pd.read_parquet(directory / f"{split}_audit.parquet")
    required = {"home_points", "away_points", "duration_seconds", *PLAYER_COLUMNS}
    _require(required <= set(audit), f"{split}: audit is missing point, duration or player ID columns")
    assignments = source_data._assignment_values(audit, summary, split)
    ids = _player_ids(audit, split)
    points = source_data._numbers(audit, ["home_points", "away_points"], split)
    _require(np.all(points >= 0) and np.all(points == np.floor(points)),
             f"{split}: point totals must be nonnegative integers")
    if "margin" in audit:
        margin = source_data._numbers(audit, ["margin"], split)[:, 0]
        _require(np.array_equal(margin, points[:, 0] - points[:, 1]),
                 f"{split}: audit margin differs from home minus away points")
    seconds = source_data._numbers(audit, ["duration_seconds"], split)
    _require(np.all(seconds >= cutoff), f"{split}: duration must be at least {cutoff} seconds")
    with np.errstate(over="ignore", invalid="ignore"):
        target = points.astype(np.float32)
        minutes = (seconds / 60.).astype(np.float32)
    _require(np.isfinite(target).all() and np.isfinite(minutes).all() and np.all(minutes > 0),
             f"{split}: point targets and durations must fit finite float32 values")
    _require(np.array_equal(target.astype(np.float64), points),
             f"{split}: integer point totals must be exactly representable in float32")
    encoded = np.fromiter((vocabulary.get(str(player), 0) for player in ids.ravel()),
                          dtype=np.int32, count=ids.size).reshape(ids.shape)
    features = dict(home_ids=encoded[:, :5], away_ids=encoded[:, 5:], minutes=minutes)
    result = ScoringSplit(features=features, target=target, **assignments)
    return attach_context(result, directory) if use_context else result

"""Reuse validated stint tensors and attach strictly pre-stint context.

Context has fixed natural-unit scaling, so it needs no fitted normalizer.  The
reader never loads points scored during the stint, its end state, or its target
when deriving context.  Large prepared player arrays are reused by reference.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from experiments.stints_shared_mlp import data as source_data


ScoringSplit = source_data.ScoringSplit
build_vocabulary = source_data.build_vocabulary
validate_vocabulary = source_data.validate_vocabulary
check_split_separation = source_data.check_split_separation
check_audit_split_separation = source_data.check_audit_split_separation
PLAYER_COLUMNS = source_data.PLAYER_COLUMNS
RANDOM_SPLIT_POLICIES = source_data.RANDOM_SPLIT_POLICIES
DEFAULT_DATA_DIR = source_data.DEFAULT_DATA_DIR

CONTEXT_NAMES = (
    "starting_home_margin_div_20",
    "elapsed_game_minutes_div_48",
    "starters_on_court_div_10",
    "is_fourth_quarter_or_overtime",
    "starting_margin_x_elapsed_time",
    "starting_margin_x_bench_fraction",
)
CONTEXT_DIM = len(CONTEXT_NAMES)
CONTEXT_COLUMNS = (
    "game_id", "stint_id", "array_index", "start_home_points", "start_away_points",
    "start_period", "start_seconds_remaining", "starters_on_court",
)
OPTIONAL_CONTEXT_COLUMNS = ("elapsed_game_minutes", "score_margin_at_start", "starting_margin")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _numbers(audit, columns, split):
    try:
        values = audit[list(columns)].to_numpy(np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{split}: pre-stint context must be numeric") from error
    _require(np.isfinite(values).all(), f"{split}: pre-stint context must be finite")
    return values


def _read_context_audit(directory, split):
    _require(split in {"train", "dev", "test"}, "Unknown split; use train, dev or test")
    path = Path(directory) / f"{split}_audit.parquet"
    available = set(pq.read_schema(path).names)
    _require(set(CONTEXT_COLUMNS) <= available, f"{split}: missing required pre-stint context columns")
    columns = [*CONTEXT_COLUMNS, *[name for name in OPTIONAL_CONTEXT_COLUMNS if name in available]]
    audit = pd.read_parquet(path, columns=columns)
    _require(len(audit) > 0, f"{split}: pre-stint audit must not be empty")
    _require(not audit[["game_id", "stint_id", "array_index"]].isna().any().any(),
             f"{split}: missing context identity or array index")
    _require(np.array_equal(audit.array_index.to_numpy(), np.arange(len(audit))),
             f"{split}: context array_index must preserve tensor row order")
    for column in ("game_id", "stint_id"):
        _require(audit[column].astype(str).str.strip().ne("").all(),
                 f"{split}: empty context identity")
    _require(not audit.duplicated(["game_id", "stint_id"]).any(),
             f"{split}: duplicate context stint identities")
    return audit


def _encode_context(audit, split):
    start_home, start_away, period, remaining, starters = _numbers(audit, (
        "start_home_points", "start_away_points", "start_period",
        "start_seconds_remaining", "starters_on_court"), split).T
    _require(np.all(start_home >= 0) and np.all(start_away >= 0)
             and np.all(start_home == np.floor(start_home))
             and np.all(start_away == np.floor(start_away)),
             f"{split}: starting scores must be nonnegative integers")
    _require(np.all(period >= 1) and np.all(period == np.floor(period)),
             f"{split}: starting periods must be positive integers")
    limits = np.where(period <= 4, 720., 300.)
    _require(np.all(remaining >= 0) and np.all(remaining <= limits),
             f"{split}: invalid seconds remaining in the starting period")
    _require(np.all(starters >= 0) and np.all(starters <= 10)
             and np.all(starters == np.floor(starters)),
             f"{split}: starter counts must be integers from zero to ten")
    elapsed = np.where(period <= 4,
        (period - 1.) * 12. + (720. - remaining) / 60.,
        48. + (period - 5.) * 5. + (300. - remaining) / 60.)
    margin = start_home - start_away
    if "elapsed_game_minutes" in audit:
        declared = _numbers(audit, ("elapsed_game_minutes",), split)[:, 0]
        _require(np.allclose(declared, elapsed, rtol=1e-6, atol=1e-6),
                 f"{split}: elapsed_game_minutes disagrees with starting period and clock")
    for column in ("score_margin_at_start", "starting_margin"):
        if column in audit:
            declared = _numbers(audit, (column,), split)[:, 0]
            _require(np.array_equal(declared, margin), f"{split}: {column} disagrees with starting scores")
    scaled_margin, scaled_elapsed, scaled_starters = margin / 20., elapsed / 48., starters / 10.
    result = np.column_stack((scaled_margin, scaled_elapsed, scaled_starters,
        (period >= 4).astype(float), scaled_margin * scaled_elapsed,
        scaled_margin * (1. - scaled_starters))).astype(np.float32)
    _require(result.shape == (len(audit), CONTEXT_DIM) and np.isfinite(result).all(),
             f"{split}: context exceeds finite float32 range")
    return result


def load_context(directory, split):
    """Return float32 (N, 6) context in validated audit/tensor row order."""
    return _encode_context(_read_context_audit(directory, split), split)


def attach_context(split, directory):
    """Attach context to a ScoringSplit without copying any player tensors."""
    audit = _read_context_audit(directory, split.split)
    _require(len(audit) == len(split)
             and np.array_equal(audit.game_id.astype(str).to_numpy(), split.game_ids.astype(str))
             and np.array_equal(audit.stint_id.astype(str).to_numpy(), split.stint_ids.astype(str)),
             f"{split.split}: context identities disagree with validated tensor assignments")
    context = _encode_context(audit, split.split)
    return replace(split, features=split.features | {"context": context})


def load_split(directory, split, vocabulary, feature_count=507, *, use_context=False):
    """Load the existing validated scoring split, optionally adding context."""
    _require(isinstance(use_context, bool), "use_context must be a boolean")
    result = source_data.load_split(directory, split, vocabulary, feature_count=feature_count)
    return attach_context(result, directory) if use_context else result

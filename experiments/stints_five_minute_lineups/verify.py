"""Audit every actual on-court segment without reading model performance.

Window score labels are compared bit-for-bit with the independently PBP-verified
parent. Every temporal overlap is independently rederived from the raw stints;
player preprocessing is independently fitted again in NumPy.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stints_five_minute_windows.verify import (
    digest, require, independent_normalization, reconstruct_profiles,
)


EXPERIMENT = Path(__file__).resolve().parent
DEFAULT_DATA = EXPERIMENT/"data/seed_42"
DEFAULT_OUTPUT = EXPERIMENT/"outputs/verification/verification.json"
SPLITS = ("train", "dev", "test")
KEYS = ["season", "season_type", "player_id"]
PLAYER_COLUMNS = {side: [f"{side}_player_{i}_id" for i in range(1, 6)] for side in ("home", "away")}


def read(path):
    return json.loads(Path(path).read_text())


def check_game_exposures(source_starts, source_ends, global_segments, window_starts, window_ends,
                         segment_indices, overlap_tenths, duration_weights):
    """Independently compare one game's padded bags to all raw time overlaps."""
    starts, ends, ids = [np.asarray(x) for x in (source_starts, source_ends, global_segments)]
    left, right = np.asarray(window_starts), np.asarray(window_ends)
    index, ticks, weights = map(np.asarray, (segment_indices, overlap_tenths, duration_weights))
    require(starts.ndim == 1 and ends.shape == starts.shape == ids.shape and len(ids), "Invalid source segment clocks")
    require(np.all(ends > starts) and np.all(starts[1:] == ends[:-1]), "Raw source intervals have gaps or overlaps")
    require(left.ndim == 1 and right.shape == left.shape and np.all(right-left == 3000), "Invalid window clocks")
    require(index.ndim == 2 and index.shape == ticks.shape == weights.shape and len(index) == len(left), "Invalid padded segment arrays")
    require(index.dtype.kind in "iu" and ticks.dtype.kind in "iu", "Segment indices and ticks must be integer arrays")
    require(weights.dtype == np.float32 and np.isfinite(weights).all(), "Invalid duration weights")
    expected = np.maximum(0, np.minimum(right[:, None], ends[None, :])-np.maximum(left[:, None], starts[None, :]))
    require(np.all(expected.sum(axis=1) == 3000), "Raw stints do not cover a whole window")
    require(np.all(ticks.sum(axis=1) == 3000), "Window segment exposures do not sum to five minutes")
    require(np.array_equal(weights, (ticks/3000).astype(np.float32)), "Duration weights disagree with exact source exposure")
    for row in range(len(left)):
        active = np.flatnonzero(expected[row] > 0)
        count = len(active)
        require(np.array_equal(index[row, :count], ids[active]), "An actual on-court source segment is missing, duplicated, or out of order")
        require(np.array_equal(ticks[row, :count], expected[row, active]), "A source segment has incorrect clipped exposure")
        require(np.all(index[row, count:] == 0) and np.all(ticks[row, count:] == 0)
                and np.all(weights[row, count:] == 0), "Nonzero padded source segments")
        require(len(np.unique(index[row, :count])) == count, "An actual source segment occurs twice in a window")
    return int((expected > 0).sum())


def verify(data_dir=DEFAULT_DATA, output_path=DEFAULT_OUTPUT):
    data, output = Path(data_dir).resolve(), Path(output_path).resolve()
    require(not output.is_relative_to(data), "Write verification outside immutable prepared data")
    report, manifest, state = [read(data/name) for name in ("build_report.json", "feature_manifest.json", "preprocessing.json")]
    require(report["status"] == "complete", "Preparation did not complete")
    require(not report["duration_filter_applied"] and not report["garbage_time_filter_applied"]
            and not report["tied_score_filter_applied"], "A source modeling filter was applied")
    require(report["actual_rotations_are_inputs"] and not report["forecasting_appropriate"]
            and manifest["actual_rotations_are_inputs"] and not manifest["forecasting_appropriate"], "Conditional-rotation timing policy missing")
    require(report["no_within_window_score_context"] and manifest["no_within_window_score_context"], "Within-window score inputs are prohibited")
    raw, parent = Path(report["raw_dir"]), Path(report["parent_data_dir"])
    parent_report = read(parent/"build_report.json")
    parent_verification_path = parent.parents[1]/"outputs/verification/verification.json"
    parent_verification = read(parent_verification_path)
    require(parent_verification["status"] == "passed" and parent_verification["pbp_window_scores_recomputed"]
            and Path(parent_verification["data_dir"]).resolve() == parent, "Parent labels need their completed independent PBP audit")
    source = pd.read_parquet(raw/"stints/nba_5v5_stints.parquet")
    source["game_id"] = source.game_id.astype(str)
    source["source_row_index"] = np.arange(len(source), dtype=np.int64)
    assignments = pd.read_parquet(data/"games_audit.parquet")
    pd.testing.assert_frame_equal(assignments, pd.read_parquet(parent/"games_audit.parquet"))
    segments = pd.read_parquet(data/"source_stints_audit.parquet")
    keys = pd.read_parquet(data/"profile_keys.parquet")
    profiles = np.load(data/"profiles.npy", allow_pickle=False)
    require(profiles.shape == (len(keys), manifest["feature_count"]) and profiles.dtype == np.float32, "Player profile table dimensions disagree")
    require(set(keys.season_type) == {"Regular Season"}, "Nonregular player profile used")
    require(np.array_equal(segments.segment_index, np.arange(len(segments))), "Global source segment ordering mismatch")
    raw_groups = {str(game): group.sort_values(["start_tenths", "end_tenths"]).reset_index(drop=True)
                  for game, group in source.groupby("game_id", sort=False)}
    segment_groups = {str(game): group for game, group in segments.groupby("game_id", sort=False)}
    with np.load(data/"segments.npz", allow_pickle=False) as archive:
        require(set(archive.files) == {"home_indices", "away_indices", "game_ids", "start_tenths", "end_tenths"}, "Unexpected segment inputs, possibly scores")
        segment_arrays = {name: archive[name] for name in archive.files}
    for name in ("game_ids", "start_tenths", "end_tenths"):
        expected = segments.game_id.astype(str) if name == "game_ids" else segments[name]
        require(np.array_equal(segment_arrays[name], expected), f"Source segment archive/audit mismatch: {name}")
    identity = {tuple(row): index for index, row in enumerate(keys[KEYS].to_numpy())}
    for side, columns in PLAYER_COLUMNS.items():
        expected = np.array([[identity[(str(season), "Regular Season", int(player))] for player in players]
            for season, *players in segments[["profile_season", *columns]].itertuples(index=False, name=None)], np.int32)
        require(np.array_equal(segment_arrays[side+"_indices"], expected), "Actual source lineup/profile indices disagree")
    source_counts = dict(source_stints_used=0, short_stints_used=0, subminute_stints_used=0,
                         tied_stints_used=0, garbage_stints_used=0)
    for game in assignments.itertuples(index=False):
        original = raw_groups[str(game.game_id)]
        actual = segment_groups[str(game.game_id)]
        expected = original.loc[original.start_tenths.lt(28800)]
        require(np.array_equal(actual.source_row_index, expected.source_row_index), "A raw regulation stint is missing from the source table")
        for column in ("start_tenths", "end_tenths", *sum(PLAYER_COLUMNS.values(), [])):
            require(np.array_equal(actual[column], expected[column]), f"Raw on-court source mismatch: {column}")
        require(actual.split.eq(game.split).all(), "Source stint assigned to wrong game partition")
        prior = f"{int(game.season[:4])-1}-{game.season[2:4]}"
        require(actual.profile_season.eq(prior).all() and actual.profile_season_type.eq("Regular Season").all(), "A source player uses an incorrect profile season")
        source_counts["source_stints_used"] += len(original)
        source_counts["short_stints_used"] += int(original.duration_seconds.lt(120).sum())
        source_counts["subminute_stints_used"] += int(original.duration_seconds.lt(60).sum())
        source_counts["tied_stints_used"] += int(original.home_points.eq(original.away_points).sum())
        source_counts["garbage_stints_used"] += int(original.garbage_time.eq(True).sum())
    game_sets, split_counts, used_segments, train_segments = {}, {}, [], None
    split_keys = {"segment_indices", "duration_weights", "overlap_tenths", "context", "margin", "game_ids", "start_tenths", "end_tenths"}
    unchanged = ("context", "margin", "game_ids", "start_tenths", "end_tenths")
    for split in SPLITS:
        audit = pd.read_parquet(data/f"{split}_audit.parquet")
        original_audit = pd.read_parquet(parent/f"{split}_audit.parquet")
        pd.testing.assert_frame_equal(audit[original_audit.columns], original_audit)
        with np.load(data/f"{split}.npz", allow_pickle=False) as archive, np.load(parent/f"{split}.npz", allow_pickle=False) as original:
            require(set(archive.files) == split_keys, "Unexpected window inputs, possibly within-window scores")
            arrays = {name: archive[name] for name in archive.files}
            for name in unchanged:
                require(np.array_equal(arrays[name], original[name]), f"Parent labels, context, or window IDs changed: {name}")
        require(np.array_equal(audit.array_index, np.arange(len(audit))) and audit.split.eq(split).all(), "Invalid window audit order or split")
        ids, weights, ticks = (arrays[name] for name in ("segment_indices", "duration_weights", "overlap_tenths"))
        require(ids.shape == weights.shape == ticks.shape == (len(audit), report["maximum_segments"]), "Incorrect padded window shape")
        require(np.all(ids >= 0) and np.all(ids < len(segments)), "Out-of-range source segment index")
        game_sets[split] = set(audit.game_id.astype(str))
        require(game_sets[split] == set(assignments.loc[assignments.split.eq(split), "game_id"].astype(str)), "Window/game partition mismatch")
        occurrence_count = 0
        for game_id, windows in audit.groupby("game_id", sort=False):
            original = raw_groups[str(game_id)].loc[lambda frame: frame.start_tenths.lt(28800)]
            actual = segment_groups[str(game_id)]
            require(np.array_equal(windows.start_tenths, np.arange(44)*600), "Incorrect window-start grid")
            row = windows.index.to_numpy()
            occurrence_count += check_game_exposures(original.start_tenths, original.end_tenths,
                actual.segment_index, windows.start_tenths, windows.end_tenths,
                ids[row], ticks[row], weights[row])
            require(np.array_equal(windows.segment_count, (weights[row] > 0).sum(axis=1)), "Source-segment count audit mismatch")
        active = np.unique(ids[weights > 0])
        used_segments.append(active)
        if split == "train":
            train_segments = active
        split_counts[split] = dict(games=len(game_sets[split]), windows=len(audit), segment_occurrences=occurrence_count)
    require(all(not game_sets[a] & game_sets[b] for i, a in enumerate(SPLITS) for b in SPLITS[i+1:]), "A game crosses train/dev/test")
    require(np.array_equal(np.unique(np.concatenate(used_segments)), np.arange(len(segments))), "An actual source stint is never represented")
    train_profile_indices = np.unique(np.concatenate([segment_arrays[side+"_indices"][train_segments].ravel() for side in PLAYER_COLUMNS]))
    all_profile_indices = np.unique(np.concatenate([segment_arrays[side+"_indices"].ravel() for side in PLAYER_COLUMNS]))
    require(np.array_equal(all_profile_indices, np.arange(len(keys))), "Prepared player table omits or contains unused actual players")
    train_mask = np.zeros(len(keys), bool)
    train_mask[train_profile_indices] = True
    require(np.array_equal(train_mask, keys.used_in_training), "Training normalization keys exclude actual training players or include held-out players")
    raw_values, binary, present = reconstruct_profiles(raw, keys, manifest)
    require(np.array_equal(present, keys.has_season_profile), "Raw prior-profile availability differs")
    expected_profiles, expected_state = independent_normalization(raw_values, train_profile_indices,
        manifest["feature_names"], binary, fixed_ranges={"season_stats_missing_fraction": 1.})
    require(np.array_equal(profiles, expected_profiles), "Independent all-actual-player normalization differs")
    for name, value in expected_state.items():
        if name in ("impute_values", "centers", "scales"):
            require(np.array_equal(state[name], value), f"Independent normalizer differs: {name}")
        else:
            require(state[name] == value, f"Independent normalizer differs: {name}")
    require(state["feature_names"] == manifest["feature_names"], "Saved feature order differs")
    require(all(report[name] == value for name, value in source_counts.items()), "Unfiltered source stint accounting differs")
    require(len(segments) == report["source_segments"] == report["regulation_source_stints_used"], "Regulation source count differs")
    pbp_hashes = read(parent/"source_pbp_sha256.json")
    source_hashes = {**parent_report["source_sha256"], **pbp_hashes, **report["source_sha256"]}
    for path, expected_hash in source_hashes.items():
        require(digest(path) == expected_hash, f"Source or parent artifact changed: {path}")
    for name, expected_hash in parent_report["output_sha256"].items():
        require(digest(parent/name) == expected_hash, f"Parent prepared artifact changed: {name}")
    for name, expected_hash in report["output_sha256"].items():
        require(digest(data/name) == expected_hash, f"Corrected prepared artifact changed: {name}")
    result = dict(status="passed", data_dir=str(data), parent_data_dir=str(parent),
        splits=split_counts, windows=sum(value["windows"] for value in split_counts.values()),
        actual_source_segments=len(segments), every_actual_regulation_stint_represented=True,
        exact_overlap_tenths_recomputed=True, actual_matchups_match_raw=True,
        parent_game_partitions_unchanged=True, parent_window_labels_context_and_order_unchanged=True,
        game_partitions_disjoint=True, no_within_window_score_inputs=True,
        actual_rotations_are_inputs=True, forecasting_appropriate=False,
        parent_pbp_labels_previously_reconstructed=True, pbp_replayed_again=False,
        parent_pbp_verification=str(parent_verification_path),
        normalized_profile_values_compared=int(profiles.size), normalized_profiles_bit_exact=True,
        train_only_all_actual_player_normalization_independently_recomputed=True,
        unique_profiles=len(keys), training_unique_profiles=len(train_profile_indices),
        source_hashes_verified=len(source_hashes), parent_output_hashes_verified=len(parent_report["output_sha256"]),
        corrected_output_hashes_verified=len(report["output_sha256"]), test_performance_evaluated=False,
        **source_counts)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    verify(args.data_dir, args.output)


if __name__ == "__main__":
    main()

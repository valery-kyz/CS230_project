"""Represent each five-minute window by every actual 5-vs-5 matchup inside it.

The window labels and shuffled whole-game partitions are inherited unchanged
from stints_five_minute_windows. Actual rotations are inputs, so this is a
conditional-on-rotation analysis, not a forecast from a window's starting state.
No source-stint duration, tied-score, or garbage-time filter is applied.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd

from project.data_pipeline.prepare import profile_vectors
from experiments.stints_five_minute_windows.prepare import (
    PLAYER_COLUMNS, SPLITS, SIDES, validate_stints, profile_key_sets,
    previous_season, read_json, write_json, digest,
)


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = Path(__file__).resolve().parent
DEFAULT_PARENT = ROOT / "experiments/stints_five_minute_windows/data/seed_42"
DEFAULT_OUTPUT = EXPERIMENT / "data/seed_42"
FEATURE_PLAN = ROOT / "project/data/feature_plan.json"
REGULATION_TENTHS = 28800
WINDOW_TENTHS = 3000


def window_overlaps(stints, starts, ends):
    """Return source-row indices and exact positive overlap tenths per window.

    Time exposures use [start,end); scoring labels retain the parent's exact
    (start,end] convention. A stint that merely touches a window gets no weight.
    Every window must have complete coverage, including subsecond intervals.
    """
    starts, ends = np.asarray(starts), np.asarray(ends)
    if (starts.ndim != 1 or ends.shape != starts.shape or
            not np.isfinite(starts).all() or not np.isfinite(ends).all() or
            np.any(starts != np.floor(starts)) or np.any(ends != np.floor(ends)) or
            np.any(starts < 0) or np.any(ends > REGULATION_TENTHS) or
            np.any(ends-starts != WINDOW_TENTHS)):
        raise ValueError("Require aligned five-minute regulation window clocks")
    frame = stints.sort_values(["start_tenths", "end_tenths"], kind="stable")
    source_starts = frame.start_tenths.to_numpy(np.int64)
    source_ends = frame.end_tenths.to_numpy(np.int64)
    if (np.any(source_ends <= source_starts) or len(source_starts) == 0 or
            np.any(source_starts[1:] != source_ends[:-1])):
        raise ValueError("Source intervals must have positive duration and exact contiguous coverage")
    positions, ticks = [], []
    for left, right in zip(starts, ends):
        overlap = np.maximum(0, np.minimum(source_ends, right)-np.maximum(source_starts, left))
        active = np.flatnonzero(overlap > 0)
        if overlap.sum() != WINDOW_TENTHS:
            raise ValueError("Source stints do not cover an entire five-minute window")
        positions.append(active.astype(np.int32))
        ticks.append(overlap[active].astype(np.int32))
    return positions, ticks


def _parent_arrays(parent, split):
    keys = ("context", "margin", "game_ids", "start_tenths", "end_tenths")
    with np.load(parent/f"{split}.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in keys}
    audit = pd.read_parquet(parent/f"{split}_audit.parquet").sort_values("array_index").reset_index(drop=True)
    if (not np.array_equal(audit.array_index, np.arange(len(audit))) or
            any(len(value) != len(audit) for value in arrays.values()) or
            not np.array_equal(arrays["game_ids"], audit.game_id.astype(str)) or
            not np.array_equal(arrays["margin"], audit.home_points-audit.away_points) or
            not np.array_equal(arrays["start_tenths"], audit.start_tenths) or
            not np.array_equal(arrays["end_tenths"], audit.end_tenths)):
        raise ValueError("Parent arrays and window audit are not aligned")
    if (not audit.groupby("game_id").size().eq(44).all() or
            not np.array_equal(arrays["context"][:, 0], (audit.score_margin_at_start/20).to_numpy(np.float32)) or
            not np.array_equal(arrays["context"][:, 1], (audit.elapsed_game_minutes/48).to_numpy(np.float32))):
        raise ValueError("Parent windows or window-start contexts changed")
    return arrays, audit


def prepare(output_dir=DEFAULT_OUTPUT, *, parent_dir=DEFAULT_PARENT, raw_dir=None):
    """Write actual-stint bags while preserving every parent game and window."""
    parent, output = Path(parent_dir).resolve(), Path(output_dir).resolve()
    parent_report = read_json(parent/"build_report.json")
    raw = Path(raw_dir or parent_report["raw_dir"]).resolve()
    if output.exists():
        raise ValueError("Choose a fresh output directory; existing artifacts are preserved")
    for source in (parent, raw):
        if output == source or output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError("Keep output separate from immutable source datasets")
    if parent_report.get("status") != "complete":
        raise ValueError("Require completed parent preparation")
    for name, expected in parent_report["output_sha256"].items():
        if digest(parent/name) != expected:
            raise ValueError(f"Parent artifact changed: {name}")
    source_stints_path = raw/"stints/nba_5v5_stints.parquet"
    expected_stints_hash = parent_report["source_sha256"].get(str(source_stints_path))
    if expected_stints_hash is None or digest(source_stints_path) != expected_stints_hash:
        raise ValueError("Use the unchanged raw stints validated by the parent experiment")
    games = pd.read_parquet(parent/"games_audit.parquet").sort_values("shuffled_game_index").reset_index(drop=True)
    if games.game_id.duplicated().any() or not set(games.split) == set(SPLITS):
        raise ValueError("Parent game assignment must be unique and cover all splits")
    source = pd.read_parquet(source_stints_path)
    source["game_id"] = source.game_id.astype(str)
    source["source_row_index"] = np.arange(len(source), dtype=np.int64)
    groups = {str(key): group for key, group in source.groupby("game_id", sort=False)}
    segment_frames, source_counts, offset = [], Counter(), 0
    segments_by_game = {}
    for game in games.itertuples(index=False):
        checked = validate_stints(groups.get(str(game.game_id), pd.DataFrame()))
        source_counts.update(stints=len(checked), short_stints=int(checked.duration_seconds.lt(120).sum()),
                             subminute_stints=int(checked.duration_seconds.lt(60).sum()),
                             tied_stints=int(checked.home_points.eq(checked.away_points).sum()))
        if "garbage_time" in checked:
            source_counts["garbage_stints"] += int(checked.garbage_time.eq(True).sum())
        regulation = checked.loc[checked.start_tenths.lt(REGULATION_TENTHS)].copy().reset_index(drop=True)
        regulation["split"] = game.split
        regulation["season"] = game.season
        regulation["profile_season"] = previous_season(game.season)
        regulation["profile_season_type"] = "Regular Season"
        regulation["segment_index"] = np.arange(offset, offset+len(regulation), dtype=np.int32)
        segments_by_game[str(game.game_id)] = regulation
        segment_frames.append(regulation)
        offset += len(regulation)
    segments = pd.concat(segment_frames, ignore_index=True)
    if not np.array_equal(segments.segment_index, np.arange(len(segments))):
        raise ValueError("Source segment indices are not contiguous")
    arrays_by_split, audits, raw_bags = {}, {}, {}
    maximum = 0
    for split in SPLITS:
        arrays, audit = _parent_arrays(parent, split)
        if set(audit.game_id) != set(games.loc[games.split.eq(split), "game_id"]):
            raise ValueError("Parent window and game partitions disagree")
        bags, ticks = [None]*len(audit), [None]*len(audit)
        counts = np.zeros(len(audit), np.int32)
        home_counts, away_counts = np.zeros(len(audit), np.int32), np.zeros(len(audit), np.int32)
        for game_id, rows in audit.groupby("game_id", sort=False):
            frame = segments_by_game[str(game_id)]
            local, durations = window_overlaps(frame, rows.start_tenths, rows.end_tenths)
            players = {side: frame[columns].to_numpy(np.int64) for side, columns in PLAYER_COLUMNS.items()}
            global_indices = frame.segment_index.to_numpy(np.int32)
            for row_index, active, exposure in zip(rows.index, local, durations):
                bags[row_index] = global_indices[active]
                ticks[row_index] = exposure
                counts[row_index] = len(active)
                home_counts[row_index] = len(np.unique(players["home"][active]))
                away_counts[row_index] = len(np.unique(players["away"][active]))
                maximum = max(maximum, len(active))
        if any(bag is None for bag in bags):
            raise ValueError("Every parent window must have actual source stints")
        audit["segment_count"] = counts
        audit["home_players_on_court_count"] = home_counts
        audit["away_players_on_court_count"] = away_counts
        arrays_by_split[split], audits[split], raw_bags[split] = arrays, audit, (bags, ticks)
    # Every positive-duration regulation source stint must occur in some bag.
    used = np.unique(np.concatenate([np.concatenate(bags) for bags, _ in raw_bags.values()]))
    if not np.array_equal(used, np.arange(len(segments))):
        raise ValueError("An actual regulation source stint was omitted")
    requests = profile_key_sets(segments)
    training_keys = profile_key_sets(segments.loc[segments.split.eq("train")])
    manifest = read_json(parent/"feature_manifest.json")
    plan = read_json(FEATURE_PLAN)
    plan["feature_names"] = manifest["feature_names"]
    if plan["source_feature_names"] != manifest["source_feature_names"]:
        raise ValueError("Parent profile source columns disagree with the feature plan")
    vectors, state = profile_vectors(raw, requests, training_keys, plan)
    ordered_keys = sorted(vectors)
    lookup = {key: i for i, key in enumerate(ordered_keys)}
    profiles = np.stack([vectors[key] for key in ordered_keys]).astype(np.float32)
    original_profile_keys = pd.read_parquet(raw/"profiles/profiles.parquet", columns=["season", "season_type", "player_id"])
    present = set(map(tuple, original_profile_keys.to_numpy()))
    keys = pd.DataFrame(ordered_keys, columns=["season", "season_type", "player_id"])
    keys["has_season_profile"] = [key in present for key in ordered_keys]
    keys["used_in_training"] = [key in training_keys for key in ordered_keys]
    segment_arrays = {}
    for side, columns in PLAYER_COLUMNS.items():
        segment_arrays[side+"_indices"] = np.array([
            [lookup[(str(season), "Regular Season", int(player))] for player in players]
            for season, *players in segments[["profile_season", *columns]].itertuples(index=False, name=None)
        ], np.int32)
    segment_arrays.update(game_ids=segments.game_id.astype(str).to_numpy(dtype=str),
                          start_tenths=segments.start_tenths.to_numpy(np.int32),
                          end_tenths=segments.end_tenths.to_numpy(np.int32))
    parent_files = [parent/name for name in ("build_report.json", "games_audit.parquet", "feature_manifest.json", "feature_set.json",
                    "split_manifest.json", "train.npz", "dev.npz", "test.npz", "train_audit.parquet", "dev_audit.parquet", "test_audit.parquet")]
    files = [*parent_files, source_stints_path, raw/"profiles/profiles.parquet", raw/"profiles/feature_manifest.json",
             FEATURE_PLAN, Path(__file__), ROOT/"project/data_pipeline/prepare.py", ROOT/"project/data_pipeline/features.py"]
    source_hashes = {str(path.resolve()): digest(path) for path in files}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".building-five-minute-lineups-", dir=output.parent) as temporary:
        staging = Path(temporary)/"dataset"
        staging.mkdir()
        np.save(staging/"profiles.npy", profiles, allow_pickle=False)
        keys.to_parquet(staging/"profile_keys.parquet", index=False)
        np.savez_compressed(staging/"segments.npz", **segment_arrays)
        segments.to_parquet(staging/"source_stints_audit.parquet", index=False)
        shutil.copy2(parent/"games_audit.parquet", staging/"games_audit.parquet")
        split_counts = {}
        for split in SPLITS:
            arrays, audit = arrays_by_split[split], audits[split]
            bags, ticks = raw_bags[split]
            indices = np.zeros((len(audit), maximum), np.int32)
            exposure = np.zeros_like(indices)
            for row, (bag, duration) in enumerate(zip(bags, ticks)):
                indices[row, :len(bag)] = bag
                exposure[row, :len(bag)] = duration
            weights = (exposure/WINDOW_TENTHS).astype(np.float32)
            if not np.all(exposure.sum(axis=1) == WINDOW_TENTHS) or not np.allclose(weights.sum(axis=1), 1., atol=1e-6):
                raise ValueError("Every window must contain exactly five minutes of actual stints")
            arrays.update(segment_indices=indices, duration_weights=weights, overlap_tenths=exposure)
            np.savez_compressed(staging/f"{split}.npz", **arrays)
            audit.to_parquet(staging/f"{split}_audit.parquet", index=False)
            split_counts[split] = dict(games=int(audit.game_id.nunique()), windows=len(audit),
                segment_occurrences=int(audit.segment_count.sum()), maximum_segments=int(audit.segment_count.max()),
                mean_segments=float(audit.segment_count.mean()),
                zero_margin_windows=int(audit.margin.eq(0).sum()),
                mean_home_players=float(audit.home_players_on_court_count.mean()),
                mean_away_players=float(audit.away_players_on_court_count.mean()))
        write_json(staging/"preprocessing.json", state)
        shutil.copy2(parent/"feature_set.json", staging/"feature_set.json")
        changed_manifest = dict(manifest,
            sample_unit="five-minute window containing every actual 5-vs-5 stint",
            preprocessing_fit_partition="unique prior-season profiles of ALL actual training-window players",
            player_shape=[5, profiles.shape[1]], per_window_shape=[maximum, 5, profiles.shape[1]],
            actual_rotations_are_inputs=True, forecasting_appropriate=False,
            no_future_rotations_minutes_or_coplay_inputs=False,
            no_within_window_score_context=True,
            interpretation="Conditional on actual supplied rotations; future use requires planned or predicted rotations.")
        write_json(staging/"feature_manifest.json", changed_manifest)
        split_manifest = dict(read_json(parent/"split_manifest.json"),
            parent_data_dir=str(parent), assignments_unchanged=True, labels_unchanged=True,
            window_order_unchanged=True, source_stint_duration_filter=None,
            representation="actual 5-vs-5 source stints weighted by overlap_seconds/300",
            context="Only the parent window-start score and clock, shared by every source stint",
            actual_rotations_are_inputs=True, forecasting_appropriate=False)
        write_json(staging/"split_manifest.json", split_manifest)
        report = dict(status="complete", parent_data_dir=str(parent), raw_dir=str(raw), output_dir=str(output),
            seed=parent_report["seed"], windows=sum(len(a) for a in audits.values()), eligible_games=len(games),
            target_seasons=sorted(set(games.season)), splits=split_counts, source_segments=len(segments),
            source_stints_used=source_counts["stints"], regulation_source_stints_used=len(segments),
            short_stints_used=source_counts["short_stints"], subminute_stints_used=source_counts["subminute_stints"],
            tied_stints_used=source_counts["tied_stints"], garbage_stints_used=source_counts["garbage_stints"],
            duration_filter_applied=False, garbage_time_filter_applied=False, tied_score_filter_applied=False,
            maximum_segments=maximum, feature_count=profiles.shape[1], requested_profiles=len(keys),
            training_profiles=len(training_keys), missing_profile_keys=int((~keys.has_season_profile).sum()),
            parent_requested_profiles=parent_report["requested_profiles"],
            additional_profile_keys=len(requests-profile_key_sets(pd.concat([audits[s] for s in SPLITS], ignore_index=True))),
            every_regulation_source_stint_represented=True, actual_rotations_are_inputs=True,
            forecasting_appropriate=False, no_within_window_score_context=True,
            game_partitions_unchanged=True, window_labels_unchanged=True, window_order_unchanged=True,
            window_seconds=300, stride_seconds=60, source_sha256=source_hashes,
            parent_source_integrity_report=str(parent/"build_report.json"), test_performance_evaluated=False,
            output_sha256={path.name: digest(path) for path in sorted(staging.iterdir()) if path.is_file()})
        write_json(staging/"build_report.json", report)
        os.replace(staging, output)
    print({key: report[key] for key in ("status", "eligible_games", "windows", "source_segments", "maximum_segments", "requested_profiles", "additional_profile_keys", "splits")}, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-dir", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--raw-dir", type=Path)
    args = parser.parse_args()
    prepare(args.output_dir, parent_dir=args.parent_dir, raw_dir=args.raw_dir)


if __name__ == "__main__":
    main()

"""Independently audit prepared window data without reading model outputs.

The normalizer is rederived in NumPy from cleaned raw profiles. Every window
is checked against its raw starting lineup and (by default) exact cached PBP
scores. Train/dev/test labels are inspected for integrity, never performance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from project.data_pipeline.features import clean_profiles
from project.download.stints import scoring_events


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = Path(__file__).resolve().parent
DEFAULT_DATA = EXPERIMENT / "data/seed_42"
DEFAULT_OUTPUT = EXPERIMENT / "outputs/verification/verification.json"
SPLITS = ("train", "dev", "test")
KEYS = ["season", "season_type", "player_id"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            value.update(block)
    return value.hexdigest()


def independent_normalization(raw_values, training_indices, feature_names, binary_features=(),
                              fixed_ranges=None, percentiles=(.5, 99.5)):
    """Recompute the documented training policy, without calling its fitter."""
    # profile_vectors deliberately rounds cleaned source values to float32
    # before fitting. Reproduce this boundary before computing in float64.
    values = np.asarray(raw_values, dtype=np.float32).astype(np.float64)
    selected = np.asarray(training_indices, dtype=np.int64)
    require(values.ndim == 2 and values.shape[1] == len(feature_names), "Raw feature shape mismatch")
    require(selected.ndim == 1 and len(selected) and len(np.unique(selected)) == len(selected), "Invalid unique training indices")
    require(not np.isinf(values).any(), "Infinite raw profile value")
    train = values[selected]
    binary = set(binary_features)
    fixed = dict(fixed_ranges or {})
    result = dict(impute_values=[], centers=[], scales=[], clipping_bounds={}, observed_counts=[], missing_counts=[],
                  constant_features=[], all_missing_features=[], training_unique_profiles=len(selected))
    for column, name in enumerate(feature_names):
        present = np.isfinite(train[:, column])
        observed = train[present, column].copy()
        result["observed_counts"].append(int(present.sum()))
        result["missing_counts"].append(int((~present).sum()))
        if len(observed) and name not in binary and name not in fixed:
            bounds = np.percentile(observed, percentiles)
            result["clipping_bounds"][name] = bounds.tolist()
            observed = np.clip(observed, bounds[0], bounds[1])
        if not len(observed):
            impute, center, scale = 0., 0., 1.
            result["all_missing_features"].append(name)
            result["constant_features"].append(name)
        elif name in binary:
            require(np.isin(observed, [0, 1]).all(), f"Invalid binary source {name}")
            impute, center, scale = float((observed == 1).sum() > len(observed)/2), 0., 1.
            if observed.min() == observed.max():
                result["constant_features"].append(name)
        elif name in fixed:
            require(np.all((observed >= 0) & (observed <= fixed[name])), f"Invalid bounded source {name}")
            impute, center, scale = float(observed.mean()), 0., float(fixed[name])
            if observed.min() == observed.max():
                result["constant_features"].append(name)
        else:
            impute = center = float(observed.mean())
            # Missing values are imputed at the mean; their squared residual is
            # zero, so all unique training profiles enter the denominator.
            scale = float(np.sqrt(np.square(observed-center).sum()/len(train)))
            if scale == 0:
                scale = 1.
                result["constant_features"].append(name)
        result["impute_values"].append(impute)
        result["centers"].append(center)
        result["scales"].append(scale)
        if name in result["clipping_bounds"]:
            lo, hi = result["clipping_bounds"][name]
            values[:, column] = np.clip(values[:, column], lo, hi)
        values[~np.isfinite(values[:, column]), column] = impute
    normalized = ((values-np.asarray(result["centers"]))/np.asarray(result["scales"])).astype(np.float32)
    require(np.isfinite(normalized).all(), "Independent normalization produced nonfinite values")
    return normalized, result


def reconstruct_profiles(raw_dir, keys, manifest):
    source = pd.read_parquet(Path(raw_dir)/"profiles/profiles.parquet")
    metadata = json.loads((Path(raw_dir)/"profiles/feature_manifest.json").read_text())["features"]
    require(not source.duplicated(KEYS).any(), "Duplicate raw player profile key")
    require(not keys.duplicated(KEYS).any(), "Duplicate prepared profile key")
    candidates = manifest["source_feature_names"]
    require(len(candidates) == manifest["missing_fraction_denominator"], "Missing-fraction denominator mismatch")
    requested = pd.MultiIndex.from_frame(keys[KEYS])
    present = requested.isin(pd.MultiIndex.from_frame(source[KEYS]))
    # Clean actual source observations before reindexing, matching the same
    # source validity policy while independently aligning requested identities.
    cleaned = clean_profiles(source, candidates, metadata, minimum_minutes=30.)
    cleaned.index = pd.MultiIndex.from_frame(source[KEYS])
    aligned = cleaned.reindex(requested).copy()
    fraction = aligned.isna().sum(axis=1).to_numpy(float)/len(candidates)
    aligned["has_season_profile"] = present.astype(float)
    aligned["season_stats_missing_fraction"] = fraction
    names = manifest["feature_names"]
    binary = [name for name in names if name == "has_season_profile" or name.startswith("POSITION_")
              or metadata.get(name, {}).get("kind") == "position"]
    return aligned[names].to_numpy(np.float32), binary, present


def verify(data_dir=DEFAULT_DATA, output_path=DEFAULT_OUTPUT, *, check_pbp_scores=True):
    data, output = Path(data_dir).resolve(), Path(output_path).resolve()
    require(not output.is_relative_to(data), "Verification report must be outside immutable prepared data")
    report = json.loads((data/"build_report.json").read_text())
    require(report["status"] == "complete", "Preparation is incomplete")
    require(not report["duration_filter_applied"] and not report["garbage_time_filter_applied"]
            and not report["tied_score_filter_applied"], "Source modeling filters were applied")
    require(report["window_seconds"] == 300 and report["stride_seconds"] == 60, "Unexpected window policy")
    raw_dir = Path(report["raw_dir"])
    manifest = json.loads((data/"feature_manifest.json").read_text())
    state = json.loads((data/"preprocessing.json").read_text())
    assignments = pd.read_parquet(data/"games_audit.parquet")
    keys = pd.read_parquet(data/"profile_keys.parquet")
    profiles = np.load(data/"profiles.npy", allow_pickle=False)
    require(profiles.dtype == np.float32 and profiles.shape == (len(keys), manifest["feature_count"]), "Profile table shape/dtype mismatch")
    require(set(keys.season_type) == {"Regular Season"}, "Nonregular profile used")
    source = pd.read_parquet(raw_dir/"stints/nba_5v5_stints.parquet")
    source["game_id"] = source.game_id.astype(str)
    source_groups = {str(game): frame.sort_values(["start_tenths", "end_tenths"]).reset_index(drop=True)
                     for game, frame in source.groupby("game_id", sort=False)}
    identity = {tuple(row): index for index, row in enumerate(keys[KEYS].to_numpy())}
    train_indices, game_sets, audits, counts = None, {}, [], {}
    expected_keys = {"home_indices", "away_indices", "context", "margin", "game_ids", "start_tenths", "end_tenths"}
    for split in SPLITS:
        audit = pd.read_parquet(data/f"{split}_audit.parquet")
        with np.load(data/f"{split}.npz", allow_pickle=False) as archive:
            require(set(archive.files) == expected_keys, "Unexpected inputs, possibly future rotation/minute/co-play data")
            arrays = {name: archive[name] for name in archive.files}
        n = len(audit)
        require(n and np.array_equal(audit.array_index, np.arange(n)), "Window audit ordering mismatch")
        require(audit.split.eq(split).all(), "Incorrect split annotation")
        require(np.array_equal(arrays["game_ids"], audit.game_id.astype(str)), "Game ID alignment mismatch")
        for name in ("start_tenths", "end_tenths", "margin"):
            require(np.array_equal(arrays[name], audit[name]), f"Archive/audit mismatch: {name}")
        require(np.all(audit.end_tenths-audit.start_tenths == 3000), "Non-five-minute window")
        require(np.array_equal(audit.margin, audit.home_points-audit.away_points), "Incorrect target point difference")
        require(np.array_equal(audit.home_points, audit.end_home_points-audit.start_home_points)
                and np.array_equal(audit.away_points, audit.end_away_points-audit.start_away_points), "Incorrect target score changes")
        expected_context = np.column_stack([(audit.start_home_points-audit.start_away_points)/20., audit.start_tenths/28800.]).astype(np.float32)
        require(np.array_equal(arrays["context"], expected_context), "Starting context mismatch")
        expected_prior = audit.season.map(lambda season: f"{int(season[:4])-1}-{season[2:4]}")
        require(np.array_equal(expected_prior, audit.profile_season) and audit.profile_season_type.eq("Regular Season").all(), "Profiles are not lagged regular-season-only")
        for side in ("home", "away"):
            columns = [f"{side}_player_{slot}_id" for slot in range(1, 6)]
            indices = np.array([[identity[(season, "Regular Season", int(player))] for player in players]
                                for season, *players in audit[["profile_season", *columns]].itertuples(index=False, name=None)], dtype=np.int32)
            require(np.array_equal(indices, arrays[side+"_indices"]), "Player/profile index mismatch")
            for slot in range(5):
                require(np.array_equal(audit[f"{side}_player_{slot+1}_has_previous_profile"], keys.has_season_profile.to_numpy()[indices[:,slot]]), "Missing-profile flag mismatch")
        if split == "train":
            train_indices = np.unique(np.r_[arrays["home_indices"].ravel(), arrays["away_indices"].ravel()])
        game_sets[split] = set(audit.game_id.astype(str))
        expected_games = set(assignments.loc[assignments.split.eq(split), "game_id"].astype(str))
        require(game_sets[split] == expected_games, "Windows do not inherit whole-game assignments")
        for game, windows in audit.groupby("game_id", sort=False):
            require(np.array_equal(windows.start_tenths, np.arange(44)*600), "A game is missing or duplicating window starts")
            original = source_groups[str(game)]
            positions = np.searchsorted(original.start_tenths, windows.start_tenths, side="right")-1
            selected = original.iloc[positions]
            require(np.array_equal(selected.start_tenths, windows.source_stint_start_tenths)
                    and np.array_equal(selected.end_tenths, windows.source_stint_end_tenths), "Starting source interval mismatch")
            for side in ("home", "away"):
                columns = [f"{side}_player_{slot}_id" for slot in range(1, 6)]
                require(np.array_equal(selected[columns], windows[columns]), "Raw starting lineup mismatch")
        counts[split] = dict(games=len(game_sets[split]), windows=n, zero_margin_windows=int(audit.margin.eq(0).sum()))
        audits.append(audit)
    require(all(not game_sets[a] & game_sets[b] for i, a in enumerate(SPLITS) for b in SPLITS[i+1:]), "A game crosses partitions")
    require(len(set.union(*game_sets.values())) == report["eligible_games"], "Eligible game coverage mismatch")
    all_audit = pd.concat(audits, ignore_index=True)
    require(not all_audit.duplicated(["game_id", "start_tenths"]).any(), "Duplicate game/window identity")
    used = np.zeros(len(keys), bool)
    used[train_indices] = True
    require(np.array_equal(used, keys.used_in_training), "Training profile keys do not match training window starters")
    raw_values, binary, present = reconstruct_profiles(raw_dir, keys, manifest)
    require(np.array_equal(present, keys.has_season_profile), "Raw profile availability mismatch")
    expected, independently_fitted = independent_normalization(raw_values, train_indices, manifest["feature_names"], binary,
        fixed_ranges={"season_stats_missing_fraction": 1.})
    require(np.array_equal(expected, profiles), f"Independent normalized profile table differs: max error {float(np.max(np.abs(expected-profiles)))}")
    require(state["feature_names"] == manifest["feature_names"], "Feature order mismatch")
    for name, value in independently_fitted.items():
        if name in ("impute_values", "centers", "scales"):
            require(np.array_equal(state[name], value), f"Independent normalizer differs: {name}")
        else:
            require(state[name] == value, f"Independent normalizer differs: {name}")
    raw_groups = [source_groups[game] for game in set.union(*game_sets.values())]
    source_counts = dict(source_stints_used=sum(len(frame) for frame in raw_groups),
                         short_stints_used=sum(int(frame.duration_seconds.lt(120).sum()) for frame in raw_groups),
                         subminute_stints_used=sum(int(frame.duration_seconds.lt(60).sum()) for frame in raw_groups),
                         tied_stints_used=sum(int(frame.home_points.eq(frame.away_points).sum()) for frame in raw_groups),
                         garbage_stints_used=sum(int(frame.garbage_time.eq(True).sum()) for frame in raw_groups))
    require(all(report[name] == value for name, value in source_counts.items()), "Unfiltered source stint accounting mismatch")
    require(source_counts["short_stints_used"] > 0 and source_counts["subminute_stints_used"] > 0, "No short source intervals were retained")
    pbp_hashes = json.loads((data/"source_pbp_sha256.json").read_text())
    for path, expected_hash in {**report["source_sha256"], **pbp_hashes}.items():
        require(digest(path) == expected_hash, f"Raw source changed: {path}")
    for name, expected_hash in report["output_sha256"].items():
        require(digest(data/name) == expected_hash, f"Prepared output changed: {name}")
    if check_pbp_scores:
        lookup = {Path(path).name.removesuffix("_pbp.parquet"): Path(path) for path in pbp_hashes}
        for number, (game, windows) in enumerate(all_audit.groupby("game_id", sort=False), start=1):
            events, _, _ = scoring_events(pd.read_parquet(lookup[str(game)]),
                home_team_id=int(windows.home_team_id.iloc[0]), away_team_id=int(windows.away_team_id.iloc[0]))
            # Independent right-continuous scoreboard lookups at all boundaries.
            for side in ("home", "away"):
                clock_scores = events.groupby("elapsed_tenths")[side+"_delta"].sum().sort_index()
                times = clock_scores.index.to_numpy(np.int64)
                scores = np.r_[0, clock_scores.to_numpy(np.int64).cumsum()]
                for boundary in ("start", "end"):
                    values = scores[np.searchsorted(times, windows[boundary+"_tenths"], side="right")]
                    require(np.array_equal(values, windows[f"{boundary}_{side}_points"]), "PBP window boundary score mismatch")
            if number % 500 == 0:
                print(f"Verified PBP window scores for {number}/{len(lookup)} games", flush=True)
    result = dict(status="passed", data_dir=str(data), splits=counts, windows=len(all_audit),
        feature_count=profiles.shape[1], unique_profiles=len(keys), training_unique_profiles=len(train_indices),
        normalized_profile_values_compared=int(profiles.size), normalized_profiles_bit_exact=True,
        train_only_normalization_independently_recomputed=True, game_partitions_disjoint=True,
        all_games_have_44_regulation_windows=True, all_starting_lineups_match_raw_stints=True,
        previous_regular_season_profiles_only=True, no_future_rotations_minutes_or_coplay_inputs=True,
        source_hashes_verified=len(report["source_sha256"])+len(pbp_hashes),
        output_hashes_verified=len(report["output_sha256"]), pbp_window_scores_recomputed=bool(check_pbp_scores),
        test_performance_evaluated=False, **source_counts)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--skip-pbp-scores", action="store_true", help="Keep hash, lineage, and normalization checks; skip event-score reconstruction")
    args = parser.parse_args()
    verify(args.data_dir, args.output, check_pbp_scores=not args.skip_pbp_scores)


if __name__ == "__main__":
    main()

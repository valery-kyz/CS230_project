"""Prepare five-minute forecasts from all source stints, grouped by game.

Each example uses the five players on each team at its starting clock and
previous-season regular-season profiles. Its label is the exact score change
over the next five minutes. Actual future rotations are never model inputs.
Whole games are shuffled once before their windows are assigned to partitions.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
import os

import numpy as np
import pandas as pd

from project.data_pipeline.prepare import profile_vectors
from project.download.stints import scoring_events
from experiments.stints_regular_season_features.feature_set import load_feature_set


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = Path(__file__).resolve().parent
DEFAULT_RAW = ROOT / "project/data/raw_6seasons"
DEFAULT_OUTPUT = EXPERIMENT / "data/seed_42"
DEFAULT_FEATURE_SET = ROOT / "experiments/stints_regular_season_features/feature_set.json"
FEATURE_PLAN = ROOT / "project/data/feature_plan.json"
DEFAULT_CACHE_ROOTS = (DEFAULT_RAW / "stints/cache", ROOT / "data_engineering/cache/stints")
TARGET_SEASONS = tuple(f"{y}-{str(y+1)[-2:]}" for y in range(2021, 2026))
SIDES = ("home", "away")
PLAYER_COLUMNS = {side: [f"{side}_player_{i}_id" for i in range(1, 6)] for side in SIDES}
SPLITS = ("train", "dev", "test")
REGULATION_TENTHS = 48 * 60 * 10


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def previous_season(season):
    year = int(str(season).split("-")[0])
    return f"{year-1}-{str(year)[-2:]}"


def shuffled_game_split(games, seed=42, fractions=(.70, .15, .15)):
    """Shuffle distinct games once; windows never participate in this choice."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    fractions = np.asarray(fractions, dtype=float)
    if (fractions.shape != (3,) or not np.isfinite(fractions).all()
            or np.any(fractions <= 0) or not np.isclose(fractions.sum(), 1.)):
        raise ValueError("Require three positive split fractions summing to one")
    if games.game_id.duplicated().any() or len(games) < 3:
        raise ValueError("Require at least three unique games")
    counts = [int(round(len(games) * fractions[i])) for i in (0, 1)]
    counts.append(len(games)-sum(counts))
    if min(counts) < 1:
        raise ValueError("Need at least one game in every partition")
    order = np.random.default_rng(seed).permutation(len(games))
    result = games.iloc[order].copy().reset_index(drop=True)
    result["split"] = np.repeat(SPLITS, counts)
    result["shuffled_game_index"] = np.arange(len(result), dtype=np.int64)
    return result


def validate_stints(stints):
    """Require complete exact lineups without applying any modeling filter."""
    required = {"start_tenths", "end_tenths", "duration_seconds", *sum(PLAYER_COLUMNS.values(), [])}
    if stints.empty or not required <= set(stints):
        raise ValueError("missing_source_stints_or_columns")
    frame = stints.sort_values(["start_tenths", "end_tenths"], kind="stable").reset_index(drop=True)
    clocks = frame[["start_tenths", "end_tenths"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    duration = pd.to_numeric(frame.duration_seconds, errors="coerce").to_numpy(float)
    if (not np.isfinite(clocks).all() or np.any(clocks != np.floor(clocks))
            or np.any(clocks[:, 0] < 0) or np.any(clocks[:, 1] <= clocks[:, 0])
            or not np.isfinite(duration).all() or not np.allclose(duration, (clocks[:, 1]-clocks[:, 0])/10., atol=1e-6)):
        raise ValueError("invalid_source_interval_or_duration")
    if (clocks[0, 0] != 0 or clocks[-1, 1] < REGULATION_TENTHS
            or np.any(clocks[1:, 0] != clocks[:-1, 1])):
        raise ValueError("incomplete_or_overlapping_source_clock")
    players = frame[sum(PLAYER_COLUMNS.values(), [])].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if (not np.isfinite(players).all() or np.any(players <= 0)
            or np.any(players != np.floor(players))
            or any(len(set(row)) != 10 for row in players)):
        raise ValueError("invalid_or_duplicate_source_players")
    return frame


def make_game_windows(stints, events, *, window_seconds=300, stride_seconds=60):
    """Use post-boundary lineups and scores; labels cover (start, end].

    A lineup beginning at the starting clock is selected, rather than the
    lineup ending there. All scoring events at that clock are already known
    starting context. Events at the ending clock enter the label. This is an
    explicit timestamp convention, not a claim to replay same-clock action
    ordering or the live scoreboard before later official score corrections.
    """
    for value in (window_seconds, stride_seconds):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
            raise ValueError("Window and stride must be positive integer seconds")
    if window_seconds > REGULATION_TENTHS/10:
        raise ValueError("Window must fit regulation")
    frame = validate_stints(stints)
    required = {"elapsed_tenths", "home_delta", "away_delta"}
    if not required <= set(events):
        raise ValueError("Missing scoring-event columns")
    ordered = events.sort_values("elapsed_tenths", kind="stable")
    event_values = ordered[list(sorted(required))].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if (not np.isfinite(event_values).all() or np.any(event_values < 0)
            or np.any(event_values != np.floor(event_values))):
        raise ValueError("Invalid scoring events")
    times = ordered.elapsed_tenths.to_numpy(np.int64)
    if len(times) and times[-1] > int(frame.end_tenths.iloc[-1]):
        raise ValueError("Scoring events extend beyond source coverage")
    starts = np.arange(0, REGULATION_TENTHS-window_seconds*10+1, stride_seconds*10, dtype=np.int64)
    ends = starts + window_seconds*10
    source_starts = frame.start_tenths.to_numpy(np.int64)
    source_ends = frame.end_tenths.to_numpy(np.int64)
    positions = np.searchsorted(source_starts, starts, side="right")-1
    if np.any(positions < 0) or np.any(source_ends[positions] <= starts):
        raise ValueError("No starting lineup covers a window")
    selected = frame.iloc[positions]
    rows = pd.DataFrame({"start_tenths": starts, "end_tenths": ends,
                         "duration_seconds": float(window_seconds),
                         "source_stint_start_tenths": selected.start_tenths.to_numpy(np.int64),
                         "source_stint_end_tenths": selected.end_tenths.to_numpy(np.int64)})
    if "stint_id" in selected:
        rows["source_stint_id"] = selected.stint_id.to_numpy()
    for side in SIDES:
        totals = np.r_[0, ordered[f"{side}_delta"].to_numpy(np.int64).cumsum()]
        begin = totals[np.searchsorted(times, starts, side="right")]
        finish = totals[np.searchsorted(times, ends, side="right")]
        rows[f"start_{side}_points"] = begin
        rows[f"end_{side}_points"] = finish
        rows[f"{side}_points"] = finish-begin
        for column in PLAYER_COLUMNS[side]:
            rows[column] = selected[column].to_numpy(np.int64)
    rows["margin"] = rows.home_points-rows.away_points
    rows["score_margin_at_start"] = rows.start_home_points-rows.start_away_points
    rows["elapsed_game_minutes"] = starts/600.
    rows["start_period"] = starts//7200+1
    rows["start_seconds_remaining"] = ((starts//7200+1)*7200-starts)/10.
    return rows


def cache_index(roots):
    """Resolve existing caches only; preparation never requests network data."""
    result = {}
    for root in map(Path, roots):
        for path in sorted(root.glob("*/*_pbp.parquet")):
            result.setdefault(path.name.removesuffix("_pbp.parquet"), path)
    return result


def load_windows(raw_dir, cache_roots, *, seed=42, window_seconds=300, stride_seconds=60, target_seasons=TARGET_SEASONS):
    """Validate each full game and build windows from every source interval."""
    raw = Path(raw_dir)
    games = pd.read_parquet(raw / "stints/discovered_games.parquet")
    canonical = pd.read_parquet(raw / "stints/nba_games.parquet")
    stints = pd.read_parquet(raw / "stints/nba_5v5_stints.parquet")
    for frame in (games, canonical, stints):
        frame["game_id"] = frame.game_id.astype(str)
    if games.game_id.duplicated().any() or canonical.game_id.duplicated().any():
        raise ValueError("Duplicate source game metadata")
    candidate = games.loc[games.season.isin(target_seasons)].sort_values(["game_date", "game_id"]).reset_index(drop=True)
    canonical = canonical.set_index("game_id")
    groups = {str(key): group for key, group in stints.groupby("game_id", sort=False)}
    cached = cache_index(cache_roots)
    payloads, retained, excluded, pbp_files = {}, [], [], {}
    source_counts = Counter()
    for position, game in candidate.iterrows():
        game_id = game.game_id
        try:
            if game_id not in canonical.index:
                raise ValueError("missing_canonical_game")
            if game_id not in cached:
                raise ValueError("missing_cached_play_by_play")
            group = groups.get(game_id, pd.DataFrame())
            checked = validate_stints(group)
            for name in ("home_team_id", "away_team_id"):
                if name in checked and not checked[name].eq(game[name]).all():
                    raise ValueError("stint_team_metadata_mismatch")
            pbp_path = cached[game_id]
            events, home, away = scoring_events(pd.read_parquet(pbp_path),
                home_team_id=int(game.home_team_id), away_team_id=int(game.away_team_id))
            expected = canonical.loc[game_id]
            if home != expected.pbp_final_home or away != expected.pbp_final_away:
                raise ValueError("reconstructed_final_score_mismatch")
            if {"home_points", "away_points"} <= set(checked):
                if checked.home_points.sum() != home or checked.away_points.sum() != away:
                    raise ValueError("source_stint_point_totals_mismatch")
                # Exact source-boundary reconciliation catches score drift
                # hidden by matching game totals. At a shared boundary the
                # event belongs to the interval ending there, as attach_scores.
                event_positions = np.searchsorted(checked.end_tenths.to_numpy(np.int64),
                    events.elapsed_tenths.to_numpy(np.int64), side="left")
                if np.any(event_positions >= len(checked)):
                    raise ValueError("scoring_events_beyond_source_intervals")
                for side in SIDES:
                    reconstructed = np.zeros(len(checked), dtype=np.int64)
                    np.add.at(reconstructed, event_positions, events[f"{side}_delta"].to_numpy(np.int64))
                    if not np.array_equal(reconstructed, checked[f"{side}_points"].to_numpy()):
                        raise ValueError("source_stint_scoring_event_mismatch")
            if not events.empty and events.elapsed_tenths.max() > int(checked.end_tenths.iloc[-1]):
                raise ValueError("Scoring events extend beyond source coverage")
            payloads[game_id] = (checked, events)
            retained.append(game.to_dict())
            pbp_files[str(pbp_path.resolve())] = digest(pbp_path)
            source_counts.update(stints=len(checked), short_stints=int(checked.duration_seconds.lt(120).sum()),
                                 subminute_stints=int(checked.duration_seconds.lt(60).sum()),
                                 tied_stints=int(checked.home_points.eq(checked.away_points).sum()),
                                 garbage_stints=int(checked.get("garbage_time", pd.Series(False, index=checked.index)).fillna(False).sum()))
        except (ValueError, KeyError) as exc:
            excluded.append(dict(game_id=str(game_id), season=str(game.season), reason=str(exc)))
        if (position+1) % 250 == 0:
            print(f"Checked {position+1}/{len(candidate)} games; retained {len(retained)}", flush=True)
    if not retained:
        raise ValueError("No games support complete windows")
    assignment = shuffled_game_split(pd.DataFrame(retained), seed)
    windows = []
    # Partition whole games FIRST. All windows and all source stints used below
    # inherit that immutable assignment; no window is ever independently split.
    for _, game in assignment.iterrows():
        checked, events = payloads[game.game_id]
        rows = make_game_windows(checked, events, window_seconds=window_seconds, stride_seconds=stride_seconds)
        for column in ("game_id", "season", "season_type", "game_date", "home_team_id", "away_team_id", "home_team_abbr", "away_team_abbr", "split", "shuffled_game_index"):
            if column in game:
                rows[column] = game[column]
        rows["profile_season"] = previous_season(game.season)
        rows["profile_season_type"] = "Regular Season"
        windows.append(rows)
    all_rows = pd.concat(windows, ignore_index=True)
    coverage = dict(candidate_games=len(candidate), eligible_games=len(retained), quarantined_games=len(excluded),
        exclusions=excluded, reasons=dict(Counter(row["reason"] for row in excluded)),
        target_seasons=sorted(set(all_rows.season)), omitted_source_seasons=sorted(set(games.season)-set(target_seasons)),
        omitted_season_reason="Earliest source season supplies previous-season profiles; no earlier profile season was collected.",
        source_stints_used=int(source_counts["stints"]), short_stints_used=int(source_counts["short_stints"]),
        subminute_stints_used=int(source_counts["subminute_stints"]), tied_stints_used=int(source_counts["tied_stints"]),
        garbage_stints_used=int(source_counts["garbage_stints"]), duration_filter_applied=False,
        garbage_time_filter_applied=False, tied_score_filter_applied=False,
        all_source_intervals_used_for_clock_validation=True,
        regulation_only=True, overtime_policy="No overtime windows; all source overtime intervals remain in game validation.")
    return assignment, all_rows, coverage, pbp_files


def profile_key_sets(rows):
    result = set()
    for columns in PLAYER_COLUMNS.values():
        for column in columns:
            result.update((str(season), "Regular Season", int(player))
                          for season, player in rows[["profile_season", column]].drop_duplicates().itertuples(index=False, name=None))
    return result


def prepare(output_dir=DEFAULT_OUTPUT, *, seed=42, raw_dir=DEFAULT_RAW, cache_roots=None,
            feature_set_path=DEFAULT_FEATURE_SET, window_seconds=300, stride_seconds=60):
    """Write compact train/dev/test arrays with one shared normalized profile table."""
    raw, output = Path(raw_dir).resolve(), Path(output_dir).resolve()
    if output.exists():
        raise ValueError("Choose a fresh output directory; existing artifacts are preserved")
    if output == raw or output.is_relative_to(raw) or raw.is_relative_to(output):
        raise ValueError("Output must be separate from immutable raw data")
    roots = tuple(map(Path, cache_roots)) if cache_roots is not None else (raw/"stints/cache", DEFAULT_CACHE_ROOTS[1])
    spec = load_feature_set(feature_set_path)
    plan = read_json(FEATURE_PLAN)
    if spec["original_feature_names"] != plan["feature_names"]:
        raise ValueError("Frozen 452-feature selection disagrees with source plan")
    assignment, rows, coverage, pbp_hashes = load_windows(raw, roots, seed=seed,
        window_seconds=window_seconds, stride_seconds=stride_seconds)
    rows = rows.sort_values(["shuffled_game_index", "start_tenths"], kind="stable").reset_index(drop=True)
    requests = profile_key_sets(rows)
    training_keys = profile_key_sets(rows.loc[rows.split.eq("train")])
    vectors, state = profile_vectors(raw, requests, training_keys, dict(plan, feature_names=spec["feature_names"]))
    ordered_keys = sorted(vectors)
    lookup = {key: index for index, key in enumerate(ordered_keys)}
    profiles = np.stack([vectors[key] for key in ordered_keys]).astype(np.float32)
    source = pd.read_parquet(raw / "profiles/profiles.parquet", columns=["season", "season_type", "player_id"])
    present = set(map(tuple, source.to_numpy()))
    keys = pd.DataFrame(ordered_keys, columns=["season", "season_type", "player_id"])
    keys["has_season_profile"] = [key in present for key in ordered_keys]
    keys["used_in_training"] = [key in training_keys for key in ordered_keys]
    files = [raw/name for name in ("stints/discovered_games.parquet", "stints/nba_games.parquet", "stints/nba_5v5_stints.parquet",
                                  "profiles/profiles.parquet", "profiles/feature_manifest.json")]
    files += [Path(feature_set_path), FEATURE_PLAN, Path(__file__),
              ROOT/"project/download/stints.py", ROOT/"project/data_pipeline/features.py", ROOT/"project/data_pipeline/prepare.py"]
    source_hashes = {str(path.resolve()): digest(path) for path in files}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".building-five-minute-", dir=output.parent) as temporary:
        staging = Path(temporary)/"dataset"
        staging.mkdir()
        np.save(staging/"profiles.npy", profiles, allow_pickle=False)
        keys.to_parquet(staging/"profile_keys.parquet", index=False)
        assignment.to_parquet(staging/"games_audit.parquet", index=False)
        split_counts = {}
        for split in SPLITS:
            audit = rows.loc[rows.split.eq(split)].copy().reset_index(drop=True)
            audit["array_index"] = np.arange(len(audit), dtype=np.int64)
            arrays = {}
            for side, columns in PLAYER_COLUMNS.items():
                indices = np.array([[lookup[(str(season), "Regular Season", int(player))] for player in players]
                                    for season, *players in audit[["profile_season", *columns]].itertuples(index=False, name=None)], dtype=np.int32)
                arrays[side+"_indices"] = indices
                for slot in range(5):
                    audit[f"{side}_player_{slot+1}_has_previous_profile"] = keys.has_season_profile.to_numpy()[indices[:,slot]]
            arrays.update(context=np.column_stack([audit.score_margin_at_start/20., audit.elapsed_game_minutes/48.]).astype(np.float32),
                          margin=audit.margin.to_numpy(np.float32), game_ids=audit.game_id.astype(str).to_numpy(dtype=str),
                          start_tenths=audit.start_tenths.to_numpy(np.int32), end_tenths=audit.end_tenths.to_numpy(np.int32))
            if any(not np.isfinite(value).all() for value in arrays.values() if value.dtype.kind in "iuf"):
                raise ValueError("Nonfinite prepared arrays")
            np.savez_compressed(staging/f"{split}.npz", **arrays)
            audit.to_parquet(staging/f"{split}_audit.parquet", index=False)
            split_counts[split] = dict(games=int(audit.game_id.nunique()), windows=len(audit),
                zero_margin_windows=int(audit.margin.eq(0).sum()), missing_profile_appearances=int(sum(
                    (~audit[f"{side}_player_{slot+1}_has_previous_profile"]).sum() for side in SIDES for slot in range(5))))
        write_json(staging/"preprocessing.json", state)
        write_json(staging/"feature_set.json", spec)
        write_json(staging/"feature_manifest.json", dict(feature_count=len(spec["feature_names"]), feature_names=spec["feature_names"],
            feature_set_id=spec["feature_set_id"], cleaning_version="profiles_v2", feature_timing="previous_season_regular_season_final",
            missing_profile_policy="Training-only imputation plus has_season_profile=0; retain every window.",
            preprocessing_fit_partition="unique prior-season profiles requested by training window starters only",
            player_shape=[5, len(spec["feature_names"])], source_feature_names=plan["source_feature_names"],
            missing_fraction_denominator=plan["missing_fraction_denominator"],
            profile_season_mapping="Target season Y-(Y+1) uses Regular Season profile (Y-1)-Y.",
            context_features=["starting_score_margin_divided_by_20", "elapsed_regulation_minutes_divided_by_48"],
            target="Home minus away score change over the next five game-clock minutes, including ties.",
            no_future_rotations_minutes_or_coplay_inputs=True,
            timing_limitations="Official corrected PBP history and rotation-derived clock-aligned lineups; not an action-by-action replay of live score edits."))
        write_json(staging/"split_manifest.json", dict(seed=int(seed), protocol="uniform_game_permutation_once", fractions=[.7,.15,.15],
            sample_unit="whole_game", split_counts=split_counts, overlapping_windows_never_cross_partitions=True,
            window_seconds=window_seconds, stride_seconds=stride_seconds, window_boundary="Scores in (start,end]; starting scores include events at start.",
            starting_lineup_boundary="Source interval start <= window start < interval end.",
            regulation_start_minutes=list(range(0, (REGULATION_TENTHS//10-window_seconds)//60+1, stride_seconds//60)) if stride_seconds % 60 == 0 else None,
            game_shuffle_once=True, training_epoch_shuffle=False, source_stint_duration_filter=None,
            chronological=False, interpretation="Generalization to held-out shuffled games, not a strict future-season holdout."))
        write_json(staging/"coverage.json", coverage)
        write_json(staging/"source_pbp_sha256.json", pbp_hashes)
        report = dict(status="complete", seed=int(seed), raw_dir=str(raw), output_dir=str(output),
            splits=split_counts, **coverage, windows=len(rows), feature_count=profiles.shape[1],
            requested_profiles=len(keys), training_profiles=len(training_keys), missing_profile_keys=int((~keys.has_season_profile).sum()),
            window_seconds=window_seconds, stride_seconds=stride_seconds,
            source_sha256=source_hashes, source_pbp_files=len(pbp_hashes), test_performance_evaluated=False,
            output_sha256={path.name: digest(path) for path in sorted(staging.iterdir()) if path.is_file()})
        write_json(staging/"build_report.json", report)
        os.replace(staging, output)
    print({key: report[key] for key in ("status", "eligible_games", "windows", "feature_count", "splits", "short_stints_used")}, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-roots", nargs="+", type=Path)
    args = parser.parse_args()
    prepare(args.output_dir, seed=args.seed, raw_dir=args.raw_dir, cache_roots=args.cache_roots)


if __name__ == "__main__":
    main()

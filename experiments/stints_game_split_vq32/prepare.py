"""Whole-game stint splits with previous-season Regular Season player features.

The source cohort is the earlier 120,086-stint audit, not a newly selected set
of games. Random and chronological policies share every stint and raw profile;
only game membership and training-fitted preprocessing differ.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile

import numpy as np
import pandas as pd

from experiments.stints_unfiltered_bce.prepare import (
    PLAYER_COLUMNS, SIDES, SPLITS, digest, fit_training_profiles, read_json,
    targets, write_json,
)
from project.data_pipeline.features import clean_profiles


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_COHORT = ROOT / "experiments/stints_unfiltered_bce/data/stints_audit.parquet"
DEFAULT_RAW = ROOT / "project/data/raw_6seasons"
DEFAULT_PLAN = ROOT / "project/data/feature_plan.json"
POLICIES = ("random_game", "chronological_game")
SEEDS = (42, 43, 44)
KEYS = ["season", "season_type", "player_id"]
FEATURE_TIMING = "previous_season_regular_season"


def previous_season(season):
    value = str(season)
    match = re.fullmatch(r"(\d{4})-(\d{2})", value)
    if not match or int(match[2]) != (int(match[1]) + 1) % 100:
        raise ValueError(f"Invalid NBA season: {value}")
    year = int(match[1])
    return f"{year - 1}-{year % 100:02d}"


def load_cohort(path):
    """Retain source row identities and labels; malformed rows are errors."""
    rows = pd.read_parquet(path).sort_values("row_index").reset_index(drop=True)
    required = {"row_index", "game_id", "stint_id", "season", "season_type",
                "game_date", "home_team_id", "away_team_id", "home_points",
                "away_points", "duration_seconds", *sum(PLAYER_COLUMNS.values(), [])}
    if rows.empty or not required <= set(rows):
        raise ValueError("Require the complete original stint audit")
    if not np.array_equal(rows.row_index.to_numpy(), np.arange(len(rows))):
        raise ValueError("Original source-row identities must be contiguous from zero")
    if rows[list(required)].isna().any().any() or rows.duplicated(["game_id", "stint_id"]).any():
        raise ValueError("Source cohort contains missing identities or duplicate stints")
    for column in ("game_id", "season", "season_type"):
        rows[column] = rows[column].astype(str)
    rows["game_date"] = pd.to_datetime(rows.game_date, errors="raise")
    if any(rows.groupby("game_id")[name].nunique().ne(1).any()
           for name in ("game_date", "season", "season_type", "home_team_id", "away_team_id")):
        raise ValueError("One game must have exactly one date, season, phase and matchup")
    player_columns = sum(PLAYER_COLUMNS.values(), [])
    identities = rows[["home_team_id", "away_team_id", *player_columns]].to_numpy(float)
    points = rows[["home_points", "away_points"]].to_numpy(float)
    durations = rows.duration_seconds.to_numpy(float)
    if (not np.isfinite(identities).all() or np.any(identities <= 0)
            or np.any(identities != np.floor(identities))
            or np.any(np.diff(np.sort(identities[:, 2:], axis=1), axis=1) <= 0)
            or np.any(identities[:, 0] == identities[:, 1])
            or not np.isfinite(points).all() or np.any(points < 0)
            or np.any(points != np.floor(points))
            or not np.isfinite(durations).all() or np.any(durations < 0)):
        raise ValueError("Malformed source players, teams, scores or durations")
    rows[["home_team_id", "away_team_id", *player_columns]] = identities.astype(np.int64)
    expected = targets(points[:, 0] - points[:, 1])
    if "target" in rows and not np.array_equal(rows.target.to_numpy(), expected):
        raise ValueError("Saved labels disagree with source home/away points")
    rows["target"] = expected
    rows["profile_season"] = rows.season.map(previous_season)
    rows["profile_season_type"] = "Regular Season"
    # Every completed prior-season aggregate precedes these target games. This
    # also rejects inconsistent target-season metadata instead of trusting it.
    starts = pd.to_datetime(rows.season.str[:4] + "-07-01")
    ends = pd.to_datetime((rows.season.str[:4].astype(int) + 1).astype(str) + "-07-01")
    if not ((rows.game_date >= starts) & (rows.game_date < ends)).all():
        raise ValueError("Target game dates must fall after the previous NBA season")
    return rows


def split_games(rows, policy, seed):
    """Assign complete games; chronological boundaries also preserve whole dates."""
    if policy not in POLICIES:
        raise ValueError("Unknown whole-game splitting policy")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Require a nonnegative integer split seed")
    games = rows[["game_id", "game_date"]].drop_duplicates()
    if games.game_id.duplicated().any() or len(games) < 7:
        raise ValueError("Require at least seven uniquely dated games")
    if policy == "random_game":
        games = games.sort_values("game_id").reset_index(drop=True)
        order = np.random.default_rng(seed).permutation(len(games))
        first, second = int(.70 * len(games)), int(.70 * len(games)) + int(.15 * len(games))
        groups = np.split(order, [first, second])
        game_sets = {split: set(games.iloc[positions].game_id) for split, positions in zip(SPLITS, groups)}
    else:
        games = games.sort_values(["game_date", "game_id"]).reset_index(drop=True)
        counts = games.groupby("game_date", sort=True).size()
        if len(counts) < 3:
            raise ValueError("Chronological partitions need at least three distinct dates")
        cumulative = counts.to_numpy().cumsum()
        first = int(np.argmin(np.abs(cumulative[:-2] - .70 * len(games)))) + 1
        candidates = np.arange(first + 1, len(counts))
        second = int(candidates[np.argmin(np.abs(cumulative[candidates - 1] - .85 * len(games)))])
        date_groups = np.split(counts.index.to_numpy(), [first, second])
        game_sets = {split: set(games.loc[games.game_date.isin(dates), "game_id"])
                     for split, dates in zip(SPLITS, date_groups)}
    partitions = {split: np.flatnonzero(rows.game_id.isin(game_sets[split]).to_numpy()).astype(np.int64)
                  for split in SPLITS}
    combined = np.concatenate(list(partitions.values()))
    if any(not len(values) for values in partitions.values()) or not np.array_equal(np.sort(combined), np.arange(len(rows))):
        raise AssertionError("Every source stint must occur exactly once in nonempty partitions")
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1:]:
            if game_sets[left] & game_sets[right]:
                raise AssertionError("A game crosses partition boundaries")
    if policy == "chronological_game":
        for left, right in zip(SPLITS, SPLITS[1:]):
            if rows.iloc[partitions[left]].game_date.max() >= rows.iloc[partitions[right]].game_date.min():
                raise AssertionError("Chronological partitions cross date boundaries")
    return partitions


def profile_matrix(raw, rows, plan):
    """Read prior-season profiles only, with missing players retained explicitly."""
    names, candidates = plan["feature_names"], plan["source_feature_names"]
    if (len(names) != 507 or len(set(names)) != 507 or len(candidates) != len(set(candidates))
            or len(candidates) != plan["missing_fraction_denominator"]):
        raise ValueError("Require the exact full 507-feature plan")
    source = pd.read_parquet(Path(raw) / "profiles/profiles.parquet").copy()
    if source[KEYS].isna().any().any() or not set(candidates) <= set(source):
        raise ValueError("Profile table has missing identities or planned source features")
    source["season"] = source.season.astype(str)
    source["season_type"] = source.season_type.astype(str)
    ids = pd.to_numeric(source.player_id, errors="raise").to_numpy(float)
    if not np.isfinite(ids).all() or np.any(ids <= 0) or np.any(ids != np.floor(ids)):
        raise ValueError("Profile player IDs must be positive integers")
    source["player_id"] = ids.astype(np.int64)
    if source.duplicated(KEYS).any():
        raise ValueError("Duplicate source player-season-phase profiles")
    manifest = read_json(Path(raw) / "profiles/feature_manifest.json")
    if manifest.get("feature_timing") != "same_season_final":
        raise ValueError("Prior-season lookup requires explicitly season-final source aggregates")
    pieces = []
    for columns in PLAYER_COLUMNS.values():
        for column in columns:
            piece = rows[["profile_season", "profile_season_type", column]].rename(
                columns={"profile_season": "season", "profile_season_type": "season_type", column: "player_id"})
            pieces.append(piece)
    requested = pd.concat(pieces, ignore_index=True).drop_duplicates().sort_values(KEYS).reset_index(drop=True)
    source = source.merge(requested, on=KEYS, how="inner", validate="one_to_one")
    requested_phases = set(map(tuple, requested[["season", "season_type"]].drop_duplicates().to_numpy()))
    present_phases = set(map(tuple, source[["season", "season_type"]].drop_duplicates().to_numpy()))
    if not requested_phases <= present_phases:
        raise ValueError("An entire requested previous-season phase has no source profiles")
    metadata = manifest["features"]
    cleaned = clean_profiles(source, candidates, metadata, minimum_minutes=30.)
    source_index, lookup = pd.MultiIndex.from_frame(source[KEYS]), pd.MultiIndex.from_frame(requested)
    frame = cleaned.set_axis(source_index).reindex(lookup)
    frame["has_season_profile"] = (source_index.get_indexer(lookup) >= 0).astype(float)
    frame["season_stats_missing_fraction"] = frame[candidates].isna().sum(axis=1).to_numpy(float) / len(candidates)
    values = frame[names].to_numpy(np.float32)
    binary = [name for name in names if metadata.get(name, {}).get("kind") == "position"
              or name.startswith("POSITION_") or name == "has_season_profile"]
    lineups = {}
    for side in SIDES:
        blocks = []
        for column in PLAYER_COLUMNS[side]:
            keys = pd.MultiIndex.from_arrays([rows.profile_season, rows.profile_season_type, rows[column]])
            positions = lookup.get_indexer(keys)
            if np.any(positions < 0):
                raise AssertionError("Every lineup player must have a prior-profile row, even if missing")
            blocks.append(positions)
        lineups[side + "_indices"] = np.column_stack(blocks).astype(np.int64)
    requested["profile_index"] = np.arange(len(requested), dtype=np.int64)
    requested["has_season_profile"] = frame.has_season_profile.to_numpy(bool)
    return values, lineups, requested, binary


def _counts(rows, positions, lineups, available):
    selected = rows.iloc[positions]
    profile_ids = np.concatenate([value[positions].reshape(-1) for value in lineups.values()])
    missing = int((~available[profile_ids]).sum())
    return dict(examples=len(positions), games=int(selected.game_id.nunique()),
                date_min=str(selected.game_date.min().date()), date_max=str(selected.game_date.max().date()),
                wins=int(selected.target.eq(1).sum()), ties=int(selected.target.eq(.5).sum()),
                losses=int(selected.target.eq(0).sum()), player_slots=len(profile_ids),
                missing_profile_slots=missing, missing_profile_fraction=missing / len(profile_ids))


def prepare(output_dir=HERE / "data", *, seeds=SEEDS, cohort_path=DEFAULT_COHORT,
            raw_dir=DEFAULT_RAW, plan_path=DEFAULT_PLAN):
    output, cohort, raw, plan_path = map(lambda path: Path(path).resolve(), (output_dir, cohort_path, raw_dir, plan_path))
    seeds = tuple(seeds)
    if not seeds or len(seeds) != len(set(seeds)) or any(
            isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in seeds):
        raise ValueError("Require distinct nonnegative integer seeds")
    if output.exists():
        raise ValueError("Choose a fresh output directory; completed data can be checked with verify()")
    if output == raw or output.is_relative_to(raw) or raw.is_relative_to(output):
        raise ValueError("Keep output separate from source data")
    sources = [cohort, plan_path, raw / "profiles/profiles.parquet", raw / "profiles/feature_manifest.json"]
    source_hashes = {str(path): digest(path) for path in sources}
    rows = load_cohort(cohort)
    plan = read_json(plan_path)
    values, lineups, keys, binary = profile_matrix(raw, rows, plan)
    summary = dict(status="complete", source_stints=len(rows), retained_stints=len(rows), excluded_stints=0,
        games=int(rows.game_id.nunique()), unique_profiles=len(values), feature_count=507,
        feature_timing=FEATURE_TIMING, profile_phase="Regular Season",
        cohort_seasons=sorted(rows.season.unique().tolist()), profile_source_seasons=sorted(keys.season.unique().tolist()),
        cohort_path=str(cohort), raw_dir=str(raw), plan_path=str(plan_path), source_sha256=source_hashes,
        split_unit="game", requested_game_fractions={"train": .70, "dev": .15, "test": .15},
        source_row_order_preserved=True, duration_filter_applied=False, context_features=[],
        target={"home_win": 1., "tie": .5, "home_loss": 0.},
        previous_season_missing_profiles=int((~keys.has_season_profile).sum()),
        short_stints_under_60=int(rows.duration_seconds.lt(60).sum()),
        uses_observed_lineups=True, policies={})
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-game-splits-", dir=output.parent) as temporary:
        staging = Path(temporary) / "dataset"
        staging.mkdir()
        for policy in POLICIES:
            policy_dir = staging / policy
            policy_dir.mkdir()
            rows.to_parquet(policy_dir / "stints_audit.parquet", index=False)
            keys.to_parquet(policy_dir / "profile_keys.parquet", index=False)
            np.save(policy_dir / "raw_profiles.npy", values, allow_pickle=False)
            policy_summary = {key: value for key, value in summary.items() if key != "policies"}
            policy_summary.update(split_policy=policy, seeds={})
            for seed in seeds:
                partitions = split_games(rows, policy, seed)
                normalized, state = fit_training_profiles(values, lineups, partitions["train"], plan["feature_names"], binary)
                directory = policy_dir / f"seed_{seed}"
                directory.mkdir()
                np.save(directory / "profiles.npy", normalized, allow_pickle=False)
                assignments = rows.copy()
                assignments["split"] = ""
                assignments["array_index"] = np.full(len(rows), -1, dtype=np.int64)
                counts = {}
                for split, positions in partitions.items():
                    np.savez_compressed(directory / f"{split}.npz",
                        **{key: array[positions] for key, array in lineups.items()},
                        target=rows.iloc[positions].target.to_numpy(np.float32), row_indices=positions)
                    assignments.loc[positions, "split"] = split
                    assignments.loc[positions, "array_index"] = np.arange(len(positions), dtype=np.int64)
                    counts[split] = _counts(rows, positions, lineups, keys.has_season_profile.to_numpy(bool))
                assignments.to_parquet(directory / "split_assignments.parquet", index=False)
                write_json(directory / "preprocessing.json", state)
                write_json(directory / "feature_manifest.json", dict(feature_count=507, feature_names=plan["feature_names"],
                    source_feature_names=plan["source_feature_names"], missing_fraction_denominator=plan["missing_fraction_denominator"],
                    feature_timing=FEATURE_TIMING, profile_phase="Regular Season", profile_season_offset=-1,
                    analysis_mode="conditional_on_observed_lineups_with_past_season_profiles", context_features=[],
                    targets=summary["target"], input_storage="profiles.npy + lineup index arrays"))
                per_seed = dict(seed=seed, split_seed=seed if policy == "random_game" else None,
                    split_policy=policy, source_stints=len(rows), excluded_stints=0, counts=counts,
                    training_unique_profiles=state["training_unique_profiles"], source_sha256=source_hashes,
                    feature_timing=FEATURE_TIMING, split_unit="game", all_source_rows_exactly_once=True,
                    same_game_across_partitions_allowed=False,
                    game_overlap_pairs={"train_dev": 0, "train_test": 0, "dev_test": 0},
                    chronology_date_boundaries={"train_end": counts["train"]["date_max"],
                        "dev_start": counts["dev"]["date_min"], "dev_end": counts["dev"]["date_max"],
                        "test_start": counts["test"]["date_min"]} if policy == "chronological_game" else None,
                    training_row_sha256=hashlib.sha256(partitions["train"].tobytes()).hexdigest())
                write_json(directory / "summary.json", per_seed)
                policy_summary["seeds"][str(seed)] = per_seed
            write_json(policy_dir / "summary.json", policy_summary)
            summary["policies"][policy] = policy_summary
        # Source changes while building must not silently produce mixed versions.
        if any(digest(path) != source_hashes[str(path)] for path in sources):
            raise ValueError("Source files changed during preparation")
        write_json(staging / "summary.json", summary)
        staging.rename(output)
    return summary


def verify(output_dir=HERE / "data"):
    """Convenience entry point for the independent integrity verifier."""
    from .verify import verify as verify_dataset
    return verify_dataset(output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "data")
    parser.add_argument("--cohort-path", type=Path, default=DEFAULT_COHORT)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--plan-path", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    summary = prepare(args.output_dir, seeds=tuple(args.seeds), cohort_path=args.cohort_path,
                      raw_dir=args.raw_dir, plan_path=args.plan_path)
    print(json.dumps({key: summary[key] for key in ("status", "source_stints", "games", "feature_timing")}, indent=2))


if __name__ == "__main__":
    main()

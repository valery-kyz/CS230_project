"""Prepare every source stint for three train-only, no-context BCE datasets.

Player profiles are stored once per split seed. Each partition references them
by index instead of duplicating 507 features for ten players in every stint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from project.data_pipeline.features import clean_profiles, fit_preprocessor, transform


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1] / "project"
KEYS = ["season", "season_type", "player_id"]
SIDES = ("home", "away")
SPLITS = ("train", "dev", "test")
SEEDS = (42, 43, 44)
PLAYER_COLUMNS = {side: [f"{side}_player_{i}_id" for i in range(1, 6)] for side in SIDES}


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def targets(margins):
    margins = np.asarray(margins, dtype=float)
    if margins.ndim != 1 or not np.isfinite(margins).all():
        raise ValueError("Require finite one-dimensional stint margins")
    return np.where(margins > 0, 1., np.where(margins < 0, 0., .5)).astype(np.float32)


def split_indices(count, seed):
    """Randomize rows, then allocate 70/15/15 without grouping or filtering."""
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 7:
        raise ValueError("At least seven source stints are needed for three nonempty splits")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("The split seed must be a nonnegative integer")
    order = np.random.default_rng(seed).permutation(count).astype(np.int64)
    first, second = int(.70 * count), int(.70 * count) + int(.15 * count)
    partitions = dict(zip(SPLITS, np.split(order, [first, second])))
    combined = np.concatenate(list(partitions.values()))
    if not np.array_equal(np.sort(combined), np.arange(count)):
        raise AssertionError("Every source row must occur exactly once in a split")
    return partitions


def load_all_stints(raw):
    """Validate all rows, raising on malformed data instead of dropping rows."""
    raw = Path(raw)
    rows = pd.read_parquet(raw / "stints/nba_5v5_stints.parquet").reset_index(drop=True)
    games = pd.read_parquet(raw / "stints/nba_games.parquet")
    if rows.empty or rows[["game_id", "stint_id"]].isna().any().any():
        raise ValueError("Require identified, nonempty source stints")
    if games.game_id.isna().any():
        raise ValueError("Game identifiers must be present")
    rows["game_id"], games["game_id"] = rows.game_id.astype(str), games.game_id.astype(str)
    if rows.duplicated(["game_id", "stint_id"]).any() or games.game_id.duplicated().any():
        raise ValueError("Require unique source stint keys and game metadata")
    if not set(rows.game_id) <= set(games.game_id):
        raise ValueError("Every source stint must have game metadata; no rows may be dropped")
    count = len(rows)
    rows["row_index"] = np.arange(count, dtype=np.int64)
    metadata = ["season", "season_type", "game_date"]
    rows = rows.drop(columns=[name for name in (*metadata, "split") if name in rows])
    rows = rows.merge(games[["game_id", *metadata]], on="game_id", how="left", validate="many_to_one", sort=False)
    rows = rows.sort_values("row_index").reset_index(drop=True)
    if len(rows) != count or rows[metadata].isna().any().any():
        raise ValueError("Every original source row needs complete season/game metadata")
    for name in ("season", "season_type"):
        rows[name] = rows[name].astype(str)
    rows["game_date"] = pd.to_datetime(rows.game_date, errors="raise")
    columns = [name for names in PLAYER_COLUMNS.values() for name in names]
    ids = rows[columns].to_numpy(dtype=float)
    if (not np.isfinite(ids).all() or np.any(ids <= 0) or np.any(ids != np.floor(ids))
            or np.any(np.diff(np.sort(ids, axis=1), axis=1) <= 0)):
        raise ValueError("Each source stint needs ten distinct positive integer player IDs")
    rows[columns] = ids.astype(np.int64)
    points = rows[["home_points", "away_points"]].to_numpy(dtype=float)
    seconds = rows.duration_seconds.to_numpy(dtype=float)
    if (not np.isfinite(points).all() or np.any(points < 0) or np.any(points != np.floor(points))
            or not np.isfinite(seconds).all() or np.any(seconds < 0)):
        raise ValueError("Require finite nonnegative stint scores and durations")
    rows["margin"] = rows.home_points - rows.away_points
    rows["target"] = targets(rows.margin)
    return rows


def profile_matrix(raw, rows, plan):
    """Build one raw feature row per requested season/phase/player key."""
    names, candidates = plan["feature_names"], plan["source_feature_names"]
    if (len(names) != 507 or len(set(names)) != 507 or len(candidates) != plan["missing_fraction_denominator"]
            or len(candidates) != len(set(candidates))):
        raise ValueError("Require the exact distinct 507-feature project plan")
    source = pd.read_parquet(Path(raw) / "profiles/profiles.parquet").copy()
    if source[KEYS].isna().any().any():
        raise ValueError("Profile keys must be present")
    for name in ("season", "season_type"):
        source[name] = source[name].astype(str)
    ids = pd.to_numeric(source.player_id, errors="raise").to_numpy(float)
    if not np.isfinite(ids).all() or np.any(ids <= 0) or np.any(ids != np.floor(ids)):
        raise ValueError("Profile player IDs must be positive integers")
    source["player_id"] = ids.astype(np.int64)
    if source.duplicated(KEYS).any() or not set(candidates) <= set(source):
        raise ValueError("Profile table must have unique keys and all planned source features")
    manifest = read_json(Path(raw) / "profiles/feature_manifest.json")
    if manifest.get("feature_timing") != "same_season_final":
        raise ValueError("Require explicitly season-final project profiles")
    metadata = manifest["features"]
    pieces = []
    for side in SIDES:
        for column in PLAYER_COLUMNS[side]:
            piece = rows[["season", "season_type", column]].rename(columns={column: "player_id"})
            pieces.append(piece)
    requested = pd.concat(pieces, ignore_index=True).drop_duplicates().sort_values(KEYS).reset_index(drop=True)
    source = source.merge(requested, on=KEYS, how="inner", validate="one_to_one")
    cleaned = clean_profiles(source, candidates, metadata, minimum_minutes=30.)
    source_index, requested_index = pd.MultiIndex.from_frame(source[KEYS]), pd.MultiIndex.from_frame(requested)
    frame = cleaned.set_axis(source_index).reindex(requested_index)
    frame["has_season_profile"] = (source_index.get_indexer(requested_index) >= 0).astype(float)
    frame["season_stats_missing_fraction"] = frame[candidates].isna().sum(axis=1).to_numpy(float) / len(candidates)
    values = frame[names].to_numpy(np.float32)
    binary = [name for name in names if metadata.get(name, {}).get("kind") == "position"
              or name.startswith("POSITION_") or name == "has_season_profile"]
    lookup = requested_index
    lineups = {}
    for side in SIDES:
        blocks = []
        for column in PLAYER_COLUMNS[side]:
            keys = pd.MultiIndex.from_arrays([rows.season, rows.season_type, rows[column]])
            positions = lookup.get_indexer(keys)
            if np.any(positions < 0):
                raise AssertionError("Every source lineup player must have a profile row, even if missing")
            blocks.append(positions)
        lineups[side + "_indices"] = np.column_stack(blocks).astype(np.int64)
    requested["profile_index"] = np.arange(len(requested), dtype=np.int64)
    return values, lineups, requested, binary


def fit_training_profiles(values, lineups, train_rows, names, binary):
    training = np.unique(np.concatenate([array[train_rows].ravel() for array in lineups.values()]))
    state = fit_preprocessor(values[training], names, binary, clip_percentiles=(3., 97.))
    state["training_profile_indices"] = training.tolist()
    return transform(values, state), state


def prepare(output_dir=HERE / "data", project_dir=PROJECT, seeds=SEEDS):
    """Write a fresh, atomically completed dataset directory for the sweep."""
    output, project = Path(output_dir).resolve(), Path(project_dir).resolve()
    seeds = tuple(seeds)
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Require distinct split seeds")
    if output.exists():
        raise ValueError("Choose a fresh output directory; existing datasets are preserved")
    if output == project or output.is_relative_to(project) or project.is_relative_to(output):
        raise ValueError("Keep experiment output outside the source project directory")
    raw = project / "data/raw"
    source_paths = [project / "data/feature_plan.json", raw / "stints/nba_5v5_stints.parquet",
                    raw / "stints/nba_games.parquet", raw / "profiles/profiles.parquet",
                    raw / "profiles/feature_manifest.json"]
    provenance = {str(path.relative_to(project)): digest(path) for path in source_paths}
    rows = load_all_stints(raw)
    plan = read_json(project / "data/feature_plan.json")
    values, lineups, keys, binary = profile_matrix(raw, rows, plan)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary = dict(source_stints=len(rows), retained_stints=len(rows), excluded_stints=0,
                   games=int(rows.game_id.nunique()), unique_profiles=len(values), feature_count=507,
                   context_features=[], targets={"home_win": 1., "tie": .5, "home_loss": 0.},
                   tie_stints=int(rows.target.eq(.5).sum()), short_stints_under_60=int(rows.duration_seconds.lt(60).sum()),
                   source_garbage_time_stints=int(rows.garbage_time.sum()) if "garbage_time" in rows else None,
                   minimum_duration_seconds=float(rows.duration_seconds.min()),
                   analysis_mode="retrospective_same_season_end", feature_timing="same_season_final",
                   stint_filters=[], split_unit="stint", split_fractions={"train": .7, "dev": .15, "test": .15},
                   same_game_across_partitions_allowed=True, source_sha256=provenance, seeds={})
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=output.parent) as temporary:
        staging = Path(temporary)
        rows.to_parquet(staging / "stints_audit.parquet", index=False)
        keys.to_parquet(staging / "profile_keys.parquet", index=False)
        np.save(staging / "raw_profiles.npy", values, allow_pickle=False)
        for seed in seeds:
            partitions = split_indices(len(rows), seed)
            normalized, state = fit_training_profiles(values, lineups, partitions["train"], plan["feature_names"], binary)
            directory = staging / f"seed_{seed}"
            directory.mkdir()
            np.save(directory / "profiles.npy", normalized, allow_pickle=False)
            assignments = rows.copy()
            assignments["split"] = ""
            assignments["array_index"] = np.full(len(rows), -1, dtype=np.int64)
            counts = {}
            for split, positions in partitions.items():
                selected = rows.iloc[positions]
                np.savez_compressed(directory / f"{split}.npz", **{key: array[positions] for key, array in lineups.items()},
                                    target=selected.target.to_numpy(np.float32), row_indices=positions)
                assignments.loc[positions, "split"] = split
                assignments.loc[positions, "array_index"] = np.arange(len(positions), dtype=np.int64)
                counts[split] = dict(examples=len(positions), games=int(selected.game_id.nunique()),
                                     home_wins=int(selected.target.eq(1).sum()), ties=int(selected.target.eq(.5).sum()),
                                     home_losses=int(selected.target.eq(0).sum()))
            assignments.to_parquet(directory / "split_assignments.parquet", index=False)
            write_json(directory / "preprocessing.json", state)
            write_json(directory / "feature_manifest.json", dict(feature_count=507, feature_names=plan["feature_names"],
                       feature_timing="same_season_final", analysis_mode="retrospective_same_season_end",
                       context_features=[], targets=summary["targets"], input_storage="profiles.npy + lineup index arrays"))
            per_seed = dict(seed=int(seed), counts=counts, source_stints=len(rows), excluded_stints=0,
                            training_unique_profiles=state["training_unique_profiles"], source_sha256=provenance,
                            split_unit="stint", all_source_rows_exactly_once=True,
                            training_row_sha256=hashlib.sha256(partitions["train"].tobytes()).hexdigest())
            write_json(directory / "summary.json", per_seed)
            summary["seeds"][str(seed)] = per_seed
        write_json(staging / "summary.json", summary)
        staging.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "data")
    parser.add_argument("--project-dir", type=Path, default=PROJECT)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    result = prepare(args.output_dir, args.project_dir, args.seeds)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

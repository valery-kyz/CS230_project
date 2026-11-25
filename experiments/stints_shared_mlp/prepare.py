"""Prepare duration-filtered stint splits with retained-training-only scaling.

The inclusive cutoff applies identically to train/dev/test.  Every retained row
keeps its parent split and relative order.  Player profiles remain the same
season/phase, season-final features, and only clipping/imputation/normalization
is fitted again using unique profiles in the retained training partition.
"""
from __future__ import annotations

import argparse
import hashlib
import math
from numbers import Real
from pathlib import Path
import shutil
import zipfile

import numpy as np
import pandas as pd

from project.data_pipeline.prepare import profile_vectors
from experiments.stints_attention_regression import rebuild_features as rebuild
from experiments.stints_attention_regression.data import check_audit_split_separation
from .data import _player_ids


DEFAULT_DATA = rebuild.DEFAULT_OUTPUT
DEFAULT_RAW = rebuild.DEFAULT_RAW
FEATURE_PLAN = rebuild.FEATURE_PLAN
SPLITS = rebuild.SPLITS


def retained_rows(audit, min_stint_seconds=60):
    """Return parent row positions with positive duration at least the cutoff."""
    if (isinstance(min_stint_seconds, bool) or not isinstance(min_stint_seconds, Real)
            or not math.isfinite(min_stint_seconds) or min_stint_seconds <= 0):
        raise ValueError("min_stint_seconds must be finite and positive")
    seconds = pd.to_numeric(audit.duration_seconds, errors="coerce").to_numpy(float)
    if not np.isfinite(seconds).all() or np.any(seconds <= 0):
        raise ValueError("Source stint durations must be finite and positive")
    return np.flatnonzero(seconds >= min_stint_seconds)


def subset_audit(audit, indices):
    """Renumber archive positions while preserving parent and shuffle indices."""
    if "parent_array_index" in audit:
        raise ValueError("Use an original all-stints parent, not an already filtered dataset")
    selected = audit.iloc[indices].copy().reset_index(drop=True)
    selected["parent_array_index"] = selected.array_index.to_numpy()
    selected["array_index"] = np.arange(len(selected), dtype=np.int64)
    return selected


def profile_keys(audit):
    """Keep actual season/phase/player identities; no profile remapping occurs."""
    result = set()
    for column in rebuild.PLAYER_COLUMNS:
        records = audit[["season", "season_type", column]].drop_duplicates()
        result.update((season, phase, int(player))
                      for season, phase, player in records.itertuples(index=False, name=None))
    return result


def _archive(source, destination, audit, indices, vectors, feature_count, chunk_rows, parent_count):
    with np.load(source, allow_pickle=False) as old:
        names = old.files
        nonplayers = {}
        for name in names:
            if name in {"home", "away"}:
                continue
            value = old[name]
            if value.ndim < 1 or value.shape[0] != parent_count or value.dtype.hasobject:
                raise ValueError(f"{source.name}: {name} is not row-aligned numeric source data")
            nonplayers[name] = value[indices]
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6, allowZip64=True) as new:
        for name in names:
            with new.open(name + ".npy", "w", force_zip64=True) as stream:
                if name in {"home", "away"}:
                    print(f"Writing {destination.name}: {name} ({len(audit)} retained stints)", flush=True)
                    rebuild._write_players(stream, audit, name, vectors, feature_count, chunk_rows)
                else:
                    np.lib.format.write_array(stream, nonplayers[name], allow_pickle=False)
    rebuild._check_archive(destination, audit, feature_count)
    with np.load(destination, allow_pickle=False) as actual:
        for name, expected in nonplayers.items():
            if not np.array_equal(actual[name], expected, equal_nan=True):
                raise ValueError(f"Filtered {name} lost parent-row alignment")


def run(data_dir=DEFAULT_DATA, output_dir=None, min_stint_seconds=60,
        raw_dir=DEFAULT_RAW, chunk_rows=1024):
    """Build a fresh filtered dataset without changing any parent artifacts."""
    data, raw = Path(data_dir).resolve(), Path(raw_dir).resolve()
    if output_dir is None:
        raise ValueError("An explicit fresh output_dir is required")
    output = Path(output_dir).resolve()
    if output.exists():
        raise ValueError("Choose a fresh output directory; existing datasets are preserved")
    if any(output == source or output.is_relative_to(source) or source.is_relative_to(output)
           for source in (data, raw)):
        raise ValueError("Keep filtered output separate from prepared and raw inputs")
    if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows < 1:
        raise ValueError("chunk_rows must be a positive integer")
    # Validate the cutoff before opening or creating a dataset.
    retained_rows(pd.DataFrame({"duration_seconds": [1.]}), min_stint_seconds)
    summary, manifest, old_state = [rebuild._read(data / name) for name in (
        "summary.json", "feature_manifest.json", "preprocessing.json")]
    plan = rebuild._read(FEATURE_PLAN)
    names = plan["feature_names"]
    parent_policy = summary.get("split_policy", "chronological")
    if (summary.get("stint_policy") != "all" or summary.get("excluded_stints", 0) != 0
            or summary.get("source_stints") != summary.get("retained_stints")
            or parent_policy not in {"chronological", "random_stint_once"}):
        raise ValueError("Require an original all-stints chronological or once-shuffled parent")
    if (not names or len(names) != len(set(names)) or manifest.get("feature_names") != names
            or old_state.get("feature_names") != names
            or manifest.get("feature_timing") != "same_season_final"):
        raise ValueError("Require the unchanged same-season-final feature plan and preprocessing order")
    check_audit_split_separation(data)
    originals = {split: pd.read_parquet(data / f"{split}_audit.parquet") for split in SPLITS}
    if sum(len(audit) for audit in originals.values()) != summary["source_stints"]:
        raise ValueError("Parent audit counts must cover every original stint")
    for split, audit in originals.items():
        if (not {"season", "season_type"} <= set(audit)
                or audit[["season", "season_type"]].isna().any().any()):
            raise ValueError(f"{split}: missing actual season/phase profile assignments")
        _player_ids(audit, split)
        points = audit[["home_points", "away_points"]].to_numpy(float)
        if not np.isfinite(points).all() or np.any(points < 0) or np.any(points != np.floor(points)):
            raise ValueError(f"{split}: point targets must be finite nonnegative integer counts")
        rebuild._check_archive(data / f"{split}.npz", audit, len(names))
    indices = {split: retained_rows(audit, min_stint_seconds) for split, audit in originals.items()}
    if any(not len(positions) for positions in indices.values()):
        raise ValueError("Every filtered split must contain at least one stint")
    audits = {split: subset_audit(originals[split], indices[split]) for split in SPLITS}
    requests = set.union(*(profile_keys(audit) for audit in audits.values()))
    training_keys = profile_keys(audits["train"])
    source_paths = [data / name for name in ("summary.json", "feature_manifest.json", "preprocessing.json")]
    source_paths += [data / f"{split}{suffix}" for split in SPLITS for suffix in (".npz", "_audit.parquet")]
    source_paths += [raw / "profiles/profiles.parquet", raw / "profiles/feature_manifest.json", FEATURE_PLAN,
                     Path(__file__), rebuild.REPO / "project/data_pipeline/prepare.py",
                     rebuild.REPO / "project/data_pipeline/features.py"]
    if parent_policy == "random_stint_once" and (data / "shuffle_order.npy").is_file():
        source_paths.append(data / "shuffle_order.npy")
    hashes = {str(path): rebuild._digest(path) for path in source_paths}
    vectors, state = profile_vectors(raw, requests, training_keys, plan)
    if (set(vectors) != requests or state.get("feature_names") != names
            or state.get("training_unique_profiles") != len(training_keys)
            or any(value.shape != (len(names),) or value.dtype != np.float32
                   or not np.isfinite(value).all() for value in vectors.values())):
        raise ValueError("Refitted profiles disagree with retained training keys and feature order")
    retained = sum(len(audit) for audit in audits.values())
    policy = dict(
        stint_policy="duration_gte", min_stint_seconds_inclusive=float(min_stint_seconds),
        filter_applies_to=list(SPLITS), source_stints=summary["source_stints"], retained_stints=retained,
        excluded_stints=summary["source_stints"] - retained, training_unique_profiles=len(training_keys),
        counts={split: dict(examples=len(audit), games=int(audit.game_id.nunique()))
                for split, audit in audits.items()}, split_policy=parent_policy)
    parent_order = permutation = None
    if parent_policy == "random_stint_once":
        parent_order = np.concatenate([audit.source_row_index.to_numpy(np.int64)
                                       for audit in originals.values()]).astype("<i8")
        if (data / "shuffle_order.npy").is_file():
            saved_order = np.load(data / "shuffle_order.npy", allow_pickle=False)
            if not np.array_equal(saved_order, parent_order):
                raise ValueError("Saved parent shuffle order differs from audit provenance")
        permutation = np.concatenate([audit.source_row_index.to_numpy(np.int64)
                                      for audit in audits.values()]).astype("<i8")
        positions = np.concatenate([audit.shuffled_row_index.to_numpy(np.int64) for audit in audits.values()])
        if not np.array_equal(parent_order[positions], permutation):
            raise ValueError("Filtered identities differ from the original one-time permutation")
        policy.update(split_policy="random_stint_once_subset", parent_counts=summary["counts"],
                      parent_split_manifest_id=summary["split_manifest_id"],
                      split_manifest_id=hashlib.sha256(permutation.tobytes()).hexdigest())
    output.mkdir(parents=True, exist_ok=False)
    for split, audit in audits.items():
        audit.to_parquet(output / f"{split}_audit.parquet", index=False)
        _archive(data / f"{split}.npz", output / f"{split}.npz", audit, indices[split],
                 vectors, len(names), chunk_rows, len(originals[split]))
    if permutation is not None:
        np.save(output / "shuffle_order.npy", permutation, allow_pickle=False)
        np.save(output / "parent_shuffle_order.npy", parent_order, allow_pickle=False)
    shutil.copy2(FEATURE_PLAN, output / "feature_plan.json")
    rebuild._write(output / "preprocessing.json", state)
    rebuild._write(output / "summary.json", summary | policy)
    manifest_policy = {key: value for key, value in policy.items()
                       if key not in {"counts", "parent_counts", "training_unique_profiles"}}
    rebuild._write(output / "feature_manifest.json", manifest | manifest_policy)
    check_audit_split_separation(output)
    for path, expected in hashes.items():
        if rebuild._digest(path) != expected:
            raise ValueError(f"Parent input changed during filtering: {path}")
    report = dict(
        status="complete", input_dir=str(data), raw_dir=str(raw), output_dir=str(output), **policy,
        feature_count=len(names), feature_timing=manifest["feature_timing"],
        rows_filtered_by_duration_only=True, actual_season_and_game_phase_preserved=True,
        preprocessing_refit_on_unique_retained_training_profiles=True,
        requested_unique_profiles=len(requests), source_files_unchanged=True, source_sha256=hashes,
        parent_split_membership_and_relative_order_preserved=True, test_performance_evaluated=False,
        splits={split: dict(rows=len(audit), parent_rows=len(originals[split]),
                           removed=len(originals[split]) - len(audit),
                           min_duration_seconds=float(audit.duration_seconds.min()))
                for split, audit in audits.items()},
        output_sha256={path.name: rebuild._digest(path) for path in sorted(output.iterdir()) if path.is_file()})
    rebuild._write(output / "filter_report.json", report)
    print({"status": "complete", "minimum_stint_seconds_inclusive": float(min_stint_seconds),
           "retained_stints": retained, "counts": policy["counts"]}, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-stint-seconds", type=float, default=60.)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--chunk-rows", type=int, default=1024)
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, args.min_stint_seconds, args.raw_dir, args.chunk_rows)


if __name__ == "__main__":
    main()

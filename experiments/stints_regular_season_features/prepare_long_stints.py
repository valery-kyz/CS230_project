"""Exclude stints shorter than 120 seconds from train, dev and test.

Existing split membership and relative row order are preserved. Player inputs
remain the frozen 452 regular-season features; preprocessing is refitted only
on unique regular-season player profiles used by the retained training rows.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import zipfile

import numpy as np
import pandas as pd

from project.data_pipeline.prepare import profile_vectors
from experiments.stints_attention_regression import rebuild_features as rebuild
from experiments.stints_attention_regression.data import check_audit_split_separation
from .prepare import DEFAULT_RAW, REPO, SPLITS, mapped_profile_keys
from .feature_set import load_feature_set, DEFAULT_FEATURE_SET


DEFAULT_DATA = REPO / "project/data/processed/stints_6seasons_regular_profiles_452"
DEFAULT_OUTPUT = REPO / "project/data/processed/stints_6seasons_regular_profiles_452_min120"
CUTOFF = 120.


def retained_rows(audit):
    seconds = pd.to_numeric(audit.duration_seconds, errors="coerce").to_numpy(float)
    if not np.isfinite(seconds).all() or np.any(seconds <= 0):
        raise ValueError("Source stint durations must be finite and positive")
    return np.flatnonzero(seconds >= CUTOFF)


def subset_audit(audit, indices):
    """Renumber archive rows while retaining the parent shuffle/provenance."""
    if "parent_array_index" in audit:
        raise ValueError("Use the original all-stints parent, not an already filtered dataset")
    selected = audit.iloc[indices].copy().reset_index(drop=True)
    selected["parent_array_index"] = selected.array_index.to_numpy()
    selected["array_index"] = np.arange(len(selected), dtype=np.int64)
    return selected


def _archive(source, destination, audit, indices, vectors, feature_count, chunk_rows):
    with np.load(source, allow_pickle=False) as old:
        names = old.files
        nonplayers = {name: old[name][indices] for name in names if name not in {"home", "away"}}
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as new:
        for name in names:
            with new.open(name + ".npy", "w", force_zip64=True) as stream:
                if name in {"home", "away"}:
                    print(f"Writing {destination.name}: {name} ({len(audit)} long stints)", flush=True)
                    rebuild._write_players(stream, audit.assign(season_type="Regular Season"),
                                           name, vectors, feature_count, chunk_rows)
                else:
                    np.lib.format.write_array(stream, nonplayers[name], allow_pickle=False)
    rebuild._check_archive(destination, audit, feature_count)
    with np.load(destination, allow_pickle=False) as actual:
        for name, expected in nonplayers.items():
            if not np.array_equal(actual[name], expected, equal_nan=True):
                raise ValueError(f"Filtered {name} lost source-row alignment")


def run(data_dir=DEFAULT_DATA, raw_dir=DEFAULT_RAW, output_dir=DEFAULT_OUTPUT,
        feature_set_path=DEFAULT_FEATURE_SET, chunk_rows=1024):
    data, raw, output = [Path(path).resolve() for path in (data_dir, raw_dir, output_dir)]
    if output.exists():
        raise ValueError("Choose a fresh output directory; existing datasets are preserved")
    if any(output == source or output.is_relative_to(source) or source.is_relative_to(output) for source in (data, raw)):
        raise ValueError("Keep filtered output separate from its inputs")
    if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")
    spec = load_feature_set(feature_set_path)
    summary, manifest, plan = [rebuild._read(data / name) for name in ("summary.json", "feature_manifest.json", "feature_plan.json")]
    if (summary.get("stint_policy") != "all" or summary.get("split_policy") != "random_stint_once"
            or summary.get("excluded_stints") != 0 or manifest.get("profile_source_policy") != "regular_season_only"
            or manifest.get("feature_set_id") != spec["feature_set_id"]
            or manifest.get("feature_names") != plan["feature_names"] or plan["feature_names"] != spec["feature_names"]):
        raise ValueError("Require the original once-shuffled, all-stints regular-profile feature set")
    if rebuild._read(data / "build_report.json").get("status") != "complete":
        raise ValueError("Parent dataset preparation is incomplete")
    check_audit_split_separation(data)
    originals = {split: pd.read_parquet(data / f"{split}_audit.parquet") for split in SPLITS}
    indices = {split: retained_rows(audit) for split, audit in originals.items()}
    if any(len(rows) == 0 for rows in indices.values()):
        raise ValueError("Every filtered split must contain at least one stint")
    audits = {split: subset_audit(originals[split], rows) for split, rows in indices.items()}
    for split, audit in originals.items():
        rebuild._check_archive(data / f"{split}.npz", audit, len(spec["feature_names"]))
    requests = set.union(*(mapped_profile_keys(audit) for audit in audits.values()))
    training_keys = mapped_profile_keys(audits["train"])
    sources = [data / name for name in ("summary.json", "feature_manifest.json", "feature_plan.json", "feature_set.json",
               "preprocessing.json", "build_report.json", "shuffle_order.npy")]
    sources += [data / f"{split}{suffix}" for split in SPLITS for suffix in (".npz", "_audit.parquet")]
    sources += [raw / "profiles/profiles.parquet", raw / "profiles/feature_manifest.json", Path(__file__)]
    hashes = {str(path): rebuild._digest(path) for path in sources}
    vectors, state = profile_vectors(raw, requests, training_keys, plan)
    names = spec["feature_names"]
    if (set(vectors) != requests or state["feature_names"] != names
            or state["training_unique_profiles"] != len(training_keys)
            or any(v.shape != (len(names),) or v.dtype != np.float32 or not np.isfinite(v).all() for v in vectors.values())):
        raise ValueError("Refitted profiles disagree with the filtered training cohort")
    permutation = np.concatenate([audit.source_row_index.to_numpy(np.int64) for audit in audits.values()]).astype("<i8")
    parent_order = np.load(data / "shuffle_order.npy", allow_pickle=False)
    positions = np.concatenate([audit.shuffled_row_index.to_numpy(np.int64) for audit in audits.values()])
    if not np.array_equal(parent_order[positions], permutation):
        raise ValueError("Filtered row identities disagree with the parent one-time permutation")
    total = len(permutation)
    policy = dict(stint_policy="duration_gte", min_stint_seconds_inclusive=CUTOFF,
                  filter_applies_to=list(SPLITS), split_policy="random_stint_once_subset",
                  parent_split_manifest_id=summary["split_manifest_id"], parent_counts=summary["counts"],
                  split_manifest_id=hashlib.sha256(permutation.tobytes()).hexdigest(),
                  source_stints=summary["source_stints"], retained_stints=total,
                  excluded_stints=summary["source_stints"]-total,
                  training_unique_profiles=len(training_keys),
                  counts={split: dict(examples=len(audit), games=int(audit.game_id.nunique())) for split, audit in audits.items()})
    output.mkdir(parents=True, exist_ok=False)
    for split, audit in audits.items():
        audit.to_parquet(output / f"{split}_audit.parquet", index=False)
        _archive(data / f"{split}.npz", output / f"{split}.npz", audit, indices[split],
                 vectors, len(names), chunk_rows)
    np.save(output / "shuffle_order.npy", permutation, allow_pickle=False)
    shutil.copy2(data / "shuffle_order.npy", output / "parent_shuffle_order.npy")
    for name in ("feature_set.json", "feature_plan.json"):
        shutil.copy2(data / name, output / name)
    rebuild._write(output / "preprocessing.json", state)
    rebuild._write(output / "feature_manifest.json", manifest | {key: value for key, value in policy.items()
                                                               if key not in {"counts", "parent_counts", "training_unique_profiles"}})
    rebuild._write(output / "summary.json", summary | policy)
    check_audit_split_separation(output)
    for path, expected in hashes.items():
        if rebuild._digest(path) != expected:
            raise ValueError(f"Parent input changed during filtering: {path}")
    profile_policy = {key: manifest[key] for key in ("profile_source_policy", "profile_season_type", "missing_profile_policy",
                      "feature_set_id", "original_feature_count", "feature_count", "excluded_feature_count", "excluded_feature_names")}
    report = dict(status="complete", input_dir=str(data), raw_dir=str(raw), **profile_policy, **policy,
        rows_filtered_by_duration_only=True, actual_game_phases_preserved=True,
        preprocessing_refit_on_unique_mapped_training_profiles=True,
        source_files_unchanged=True, source_sha256=hashes,
        missing_fraction_denominator=plan["missing_fraction_denominator"],
        parent_split_membership_and_relative_order_preserved=True,
        test_performance_evaluated=False,
        splits={split: dict(rows=len(audit), parent_rows=len(originals[split]),
                           removed=len(originals[split])-len(audit),
                           min_duration_seconds=float(audit.duration_seconds.min())) for split, audit in audits.items()},
        output_sha256={path.name: rebuild._digest(path) for path in sorted(output.iterdir()) if path.is_file()})
    rebuild._write(output / "build_report.json", report)
    print({"status": "complete", "cutoff": ">=120 seconds", "counts": policy["counts"],
           "training_unique_profiles": len(training_keys)}, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.data_dir, args.raw_dir, args.output_dir)


if __name__ == "__main__":
    main()

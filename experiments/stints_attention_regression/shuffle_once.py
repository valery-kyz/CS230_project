"""Shuffle all retained stints once, repartition, and refit training preprocessing.

The single seeded permutation is saved verbatim. Its consecutive slices form
train/dev/test, with the original partition sizes. No subsequent sorting occurs.
Player statistics remain season-final; preprocessing is fitted on the exact
player profiles appearing in the new training partition only.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from project.data_pipeline.prepare import profile_vectors
from . import rebuild_features as rebuild


DEFAULT_OUTPUT = rebuild.REPO / "project/data/processed/stints_6seasons_shuffled_once_seed43"
SPLITS = rebuild.SPLITS


def _profile_keys(audit):
    keys = set()
    for column in rebuild.PLAYER_COLUMNS:
        rows = audit[["season", "season_type", column]].drop_duplicates()
        keys.update((season, phase, int(player))
                    for season, phase, player in rows.itertuples(index=False, name=None))
    return keys


def _read_inputs(data, summary, feature_count):
    audits, scalar_parts, member_names = [], {}, None
    offset = 0
    for split in SPLITS:
        audit = pd.read_parquet(data / f"{split}_audit.parquet")
        rebuild._check_archive(data / f"{split}.npz", audit, feature_count)
        if (len(audit) != summary["counts"][split]["examples"]
                or not audit.split.eq(split).all()
                or not np.array_equal(audit.array_index.to_numpy(), np.arange(len(audit)))):
            raise ValueError(f"{split}: invalid source row assignments")
        for key in ("source_row_index", "source_split", "source_array_index", "shuffled_row_index"):
            if key in audit:
                raise ValueError("Input is already shuffled; use the original prepared dataset")
        audit["source_split"] = split
        audit["source_array_index"] = np.arange(len(audit), dtype=np.int64)
        audit["source_row_index"] = np.arange(offset, offset + len(audit), dtype=np.int64)
        offset += len(audit)
        audits.append(audit)
        with np.load(data / f"{split}.npz", allow_pickle=False) as archive:
            if member_names is None:
                member_names = archive.files
            elif archive.files != member_names:
                raise ValueError("Source partitions must contain the same ordered array fields")
            for name in archive.files:
                if name in {"home", "away"}:
                    continue
                value = archive[name]
                if value.ndim < 1 or value.shape[0] != len(audit) or value.dtype.hasobject:
                    raise ValueError(f"{split}: invalid row-aligned array {name}")
                scalar_parts.setdefault(name, []).append(value)
    audit = pd.concat(audits, ignore_index=True)
    if audit.duplicated(["game_id", "stint_id"]).any():
        raise ValueError("Source partitions contain duplicate game/stint rows")
    if len(audit) != summary["source_stints"] or len(audit) != summary["retained_stints"]:
        raise ValueError("Source and retained counts must match the complete input")
    return audit, {key: np.concatenate(parts) for key, parts in scalar_parts.items()}, member_names


def _write_archive(path, audit, index, scalar_arrays, members, vectors, feature_count, chunk_rows):
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6, allowZip64=True) as archive:
        for name in members:
            with archive.open(name + ".npy", "w", force_zip64=True) as stream:
                if name in {"home", "away"}:
                    print(f"Writing {path.name}: {name} ({len(audit)} stints)", flush=True)
                    rebuild._write_players(stream, audit, name, vectors, feature_count, chunk_rows)
                else:
                    np.lib.format.write_array(stream, scalar_arrays[name][index], allow_pickle=False)
    rebuild._check_archive(path, audit, feature_count)
    with np.load(path, allow_pickle=False) as archive:
        for name, values in scalar_arrays.items():
            if not np.array_equal(archive[name], values[index], equal_nan=True):
                raise ValueError(f"Shuffled array lost alignment: {path.name}/{name}")


def run(data_dir=rebuild.DEFAULT_OUTPUT, raw_dir=rebuild.DEFAULT_RAW,
        output_dir=DEFAULT_OUTPUT, seed=43, chunk_rows=1024):
    data, raw, output = [Path(path).resolve() for path in (data_dir, raw_dir, output_dir)]
    if output.exists():
        raise ValueError("Choose a fresh output directory; existing artifacts are preserved")
    if any(output == source or output.is_relative_to(source) or source.is_relative_to(output)
           for source in (data, raw)):
        raise ValueError("Keep shuffled output separate from its prepared and raw inputs")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows < 1:
        raise ValueError("chunk_rows must be a positive integer")
    summary = rebuild._read(data / "summary.json")
    manifest = rebuild._read(data / "feature_manifest.json")
    plan = rebuild._read(rebuild.FEATURE_PLAN)
    if summary.get("stint_policy") != "all" or summary.get("excluded_stints") != 0:
        raise ValueError("Require an all-stints input with zero excluded rows")
    if summary.get("split_policy") == "random_stint_once":
        raise ValueError("Use the original dataset rather than an already shuffled partition")
    names = plan["feature_names"]
    if manifest["feature_names"] != names or len(names) != len(set(names)):
        raise ValueError("Source and selected feature order must agree")
    source_paths = [data / name for name in ("summary.json", "feature_manifest.json", "preprocessing.json")]
    source_paths += [data / f"{split}{suffix}" for split in SPLITS for suffix in (".npz", "_audit.parquet")]
    source_paths += [raw / "profiles/profiles.parquet", raw / "profiles/feature_manifest.json", rebuild.FEATURE_PLAN]
    source_hashes = {str(path): rebuild._digest(path) for path in source_paths}
    audit, scalar_arrays, members = _read_inputs(data, summary, len(names))
    order = np.random.default_rng(seed).permutation(len(audit)).astype("<i8")
    manifest_id = hashlib.sha256(order.tobytes()).hexdigest()
    shuffled = audit.iloc[order].copy().reset_index(drop=True)
    shuffled["shuffled_row_index"] = np.arange(len(shuffled), dtype=np.int64)
    partitions, offset = {}, 0
    for split in SPLITS:
        count = summary["counts"][split]["examples"]
        rows = shuffled.iloc[offset:offset + count].copy().reset_index(drop=True)
        rows["split"] = split
        rows["array_index"] = np.arange(count, dtype=np.int64)
        partitions[split] = rows
        offset += count
    if offset != len(audit):
        raise ValueError("Split sizes do not cover every source row")
    requests = _profile_keys(audit)
    training_keys = _profile_keys(partitions["train"])
    vectors, state = profile_vectors(raw, requests, training_keys, plan)
    if (set(vectors) != requests or state["training_unique_profiles"] != len(training_keys)
            or state["feature_names"] != names
            or any(v.shape != (len(names),) or v.dtype != np.float32 or not np.isfinite(v).all()
                   for v in vectors.values())):
        raise ValueError("Refitted vectors do not match the new training profile assignments")
    policy = dict(split_policy="random_stint_once", split_seed=seed, shuffle_once=True,
                  training_order="fixed", split_manifest_id=manifest_id)
    output.mkdir(parents=True, exist_ok=False)
    np.save(output / "shuffle_order.npy", order, allow_pickle=False)
    for split, rows in partitions.items():
        rows.to_parquet(output / f"{split}_audit.parquet", index=False)
        _write_archive(output / f"{split}.npz", rows, rows.source_row_index.to_numpy(),
                       scalar_arrays, members, vectors, len(names), chunk_rows)
    counts = {split: dict(examples=len(rows), games=rows.game_id.nunique())
              for split, rows in partitions.items()}
    new_summary = summary | policy | dict(counts=counts, training_unique_profiles=len(training_keys),
        source_splits=summary.get("splits"), splits=dict(policy=policy["split_policy"],
        note="One permutation of all source stints; original partition sizes; games may span partitions."))
    rebuild._write(output / "summary.json", new_summary)
    rebuild._write(output / "feature_manifest.json", manifest | policy)
    rebuild._write(output / "preprocessing.json", state)
    for path, expected in source_hashes.items():
        if rebuild._digest(path) != expected:
            raise ValueError(f"Source changed during shuffle: {path}")
    games = {split: set(rows.game_id) for split, rows in partitions.items()}
    overlap = {f"{left}_{right}": len(games[left] & games[right])
               for i, left in enumerate(SPLITS) for right in SPLITS[i + 1:]}
    report = dict(status="complete", **policy, input_dir=str(data), raw_dir=str(raw),
        output_dir=str(output), retained_stints=len(audit), excluded_stints=0,
        each_source_row_exactly_once=bool(np.array_equal(np.sort(order), np.arange(len(audit)))),
        counts=counts, training_unique_profiles=len(training_keys), requested_unique_profiles=len(requests),
        preprocessing_refit_on_new_training_profiles=True, source_files_unchanged=True,
        source_sha256=source_hashes, game_overlap_counts=overlap,
        target_context_duration_and_other_nonplayer_arrays_permuted_identically=True,
        test_performance_evaluated=False,
        output_sha256={path.name: rebuild._digest(path) for path in sorted(output.iterdir()) if path.is_file()})
    rebuild._write(output / "shuffle_report.json", report)
    print(f"Completed one-time shuffle: {len(audit)} rows; manifest {manifest_id}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=rebuild.DEFAULT_OUTPUT)
    parser.add_argument("--raw-dir", type=Path, default=rebuild.DEFAULT_RAW)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--chunk-rows", type=int, default=1024)
    args = parser.parse_args()
    run(args.data_dir, args.raw_dir, args.output_dir, args.seed, args.chunk_rows)


if __name__ == "__main__":
    main()

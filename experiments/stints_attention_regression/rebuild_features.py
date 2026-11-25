"""Stream corrected player tensors into a fresh dataset, preserving assignments.

Only home/away player features and their preprocessing state are rebuilt. Audit
files and every other NPY member are copied unchanged, including legacy outcome
labels. A completed rebuild_report.json is written only after all checks pass.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
import pandas as pd

from project.data_pipeline import features
from project.data_pipeline.prepare import KEYS, profile_vectors
from project.download import catalog


REPO = Path(__file__).resolve().parents[2]
FEATURE_PLAN = REPO / "project/data/feature_plan.json"
DEFAULT_DATA = REPO / "project/data/processed/stints_6seasons_unfiltered"
DEFAULT_RAW = REPO / "project/data/raw_6seasons"
DEFAULT_OUTPUT = REPO / "project/data/processed/stints_6seasons_unfiltered_features_v2"
SPLITS = ("train", "dev", "test")
PLAYER_COLUMNS = [f"{side}_player_{i}_id" for side in ("home", "away") for i in range(1, 6)]
AUDIT_COLUMNS = ["game_id", "stint_id", "game_date", "split", "season", "season_type", "array_index",
                 "home_points", "away_points", "duration_seconds", *PLAYER_COLUMNS]


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _header(stream):
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(stream)
    if version == (2, 0):
        return np.lib.format.read_array_header_2_0(stream)
    raise ValueError(f"Unsupported source NPY version: {version}")


def _read_audits(data, summary):
    audits, split_keys = {}, {}
    for split in SPLITS:
        audit = pd.read_parquet(data / f"{split}_audit.parquet", columns=AUDIT_COLUMNS)
        if audit.empty or audit.isna().any().any() or not audit.split.eq(split).all():
            raise ValueError(f"{split}: incomplete or incorrect audit assignments")
        if len(audit) != summary["counts"][split]["examples"]:
            raise ValueError(f"{split}: summary and audit row counts disagree")
        if not np.array_equal(audit.array_index.to_numpy(), np.arange(len(audit))):
            raise ValueError(f"{split}: audit array_index does not match tensor order")
        if audit.duplicated(["game_id", "stint_id"]).any():
            raise ValueError(f"{split}: duplicate game/stint keys")
        ids = audit[PLAYER_COLUMNS].to_numpy(float)
        if not np.isfinite(ids).all() or np.any(ids <= 0) or np.any(ids != np.floor(ids)):
            raise ValueError(f"{split}: invalid player IDs")
        keys = set()
        for column in PLAYER_COLUMNS:
            rows = audit[["season", "season_type", column]].drop_duplicates()
            keys.update((season, phase, int(player)) for season, phase, player in rows.itertuples(index=False, name=None))
        audits[split], split_keys[split] = audit, keys
    count = sum(len(audit) for audit in audits.values())
    if count != summary["source_stints"] or count != summary["retained_stints"]:
        raise ValueError("Source, retained and audited stint counts must all agree")
    return audits, split_keys


def _check_archive(path, audit, feature_count):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if (len(names) != len(set(names)) or any(Path(name).name != name or not name.endswith(".npy") for name in names)
                or not {"home.npy", "away.npy", "margin.npy", "duration_seconds.npy"} <= set(names)):
            raise ValueError(f"Unexpected or duplicate NPY members: {path}")
        for side in ("home", "away"):
            with archive.open(f"{side}.npy") as stream:
                shape, fortran, dtype = _header(stream)
            if shape != (len(audit), 5, feature_count) or dtype != np.dtype(np.float32) or fortran:
                raise ValueError(f"{path.name}: {side} tensor shape/dtype differs from audit/feature plan")
        for name, expected in (("margin", audit.home_points.to_numpy(float) - audit.away_points.to_numpy(float)),
                               ("duration_seconds", audit.duration_seconds.to_numpy(float))):
            with archive.open(name + ".npy") as stream:
                value = np.lib.format.read_array(stream, allow_pickle=False)
            if value.shape != (len(audit),) or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f"{path.name}: invalid {name}")
            if not np.allclose(value, expected, rtol=1e-6, atol=1e-5):
                raise ValueError(f"{path.name}: {name} differs from audit")
            if name == "duration_seconds" and np.any(value <= 0):
                raise ValueError(f"{path.name}: durations must be positive")


def _copy_member(source, destination):
    checksum = hashlib.sha256()
    while block := source.read(1024 * 1024):
        checksum.update(block)
        destination.write(block)
    return checksum.hexdigest()


def _write_players(stream, audit, side, vectors, feature_count, chunk_rows):
    np.lib.format.write_array_header_1_0(stream, dict(descr=np.dtype(np.float32).str,
                                                   fortran_order=False, shape=(len(audit), 5, feature_count)))
    columns = [f"{side}_player_{i}_id" for i in range(1, 6)]
    for start in range(0, len(audit), chunk_rows):
        rows = audit.iloc[start:start + chunk_rows]
        chunk = np.empty((len(rows), 5, feature_count), dtype=np.float32)
        for i, (season, phase, *players) in enumerate(rows[["season", "season_type", *columns]].itertuples(index=False, name=None)):
            chunk[i] = [vectors[(season, phase, int(player))] for player in players]
        stream.write(chunk.tobytes(order="C"))
    return dict(shape=[len(audit), 5, feature_count], dtype="float32", player_appearances=len(audit) * 5)


def _rewrite_archive(source, destination, audit, vectors, feature_count, chunk_rows):
    copied, rebuilt = {}, {}
    with zipfile.ZipFile(source) as old, zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED,
                                                       compresslevel=6, allowZip64=True) as new:
        for name in old.namelist():
            with new.open(name, "w", force_zip64=True) as outgoing:
                if name in {"home.npy", "away.npy"}:
                    side = name.removesuffix(".npy")
                    print(f"Writing {destination.name}: {side} ({len(audit)} stints)", flush=True)
                    rebuilt[side] = _write_players(outgoing, audit, side, vectors, feature_count, chunk_rows)
                else:
                    with old.open(name) as incoming:
                        copied[name] = _copy_member(incoming, outgoing)
    # Validate exact uncompressed NPY bytes for every copied field, not just labels.
    with zipfile.ZipFile(destination) as archive:
        for name, expected in copied.items():
            with archive.open(name) as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != expected:
                raise ValueError(f"Copied NPY member changed: {destination.name}/{name}")
    return dict(rebuilt_player_arrays=rebuilt, unchanged_npy_sha256=copied,
                all_nonplayer_members_byte_identical=True)


def _state_changes(old, new, names):
    changes = dict(changed_fields=sorted(key for key in set(old) | set(new) if old.get(key) != new.get(key)),
                   per_feature_fields={}, changed_feature_names=[])
    changed_names = set()
    for key in ("impute_values", "centers", "scales", "observed_counts", "missing_counts"):
        if key not in old or key not in new:
            continue
        before, after = np.asarray(old[key], float), np.asarray(new[key], float)
        if before.shape != after.shape or before.shape != (len(names),):
            raise ValueError(f"Preprocessing field shape changed: {key}")
        selected = before != after
        fields = [name for name, different in zip(names, selected) if different]
        changed_names.update(fields)
        changes["per_feature_fields"][key] = dict(changed_features=fields,
                                                 max_absolute_difference=float(np.max(np.abs(before-after))))
    for name in names:
        if old.get("clipping_bounds", {}).get(name) != new.get("clipping_bounds", {}).get(name):
            changed_names.add(name)
    changes["changed_feature_names"] = [name for name in names if name in changed_names]
    return changes


def run(data_dir=DEFAULT_DATA, raw_dir=DEFAULT_RAW, output_dir=DEFAULT_OUTPUT, chunk_rows=1024):
    data, raw, output = map(lambda path: Path(path).resolve(), (data_dir, raw_dir, output_dir))
    if output.exists():
        raise ValueError("Choose a fresh output directory; existing artifacts are preserved")
    if any(output == source or output.is_relative_to(source) or source.is_relative_to(output) for source in (data, raw)):
        raise ValueError("Keep rebuilt output separate from raw and prepared inputs")
    if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows < 1:
        raise ValueError("chunk_rows must be a positive integer")
    policy = getattr(features, "CLEANING_POLICY", None)
    if policy != "profiles_v2" or not hasattr(catalog, "correct_feature_descriptor"):
        raise ValueError("Corrected profiles_v2 source cleaning must be installed before rebuilding")
    plan, manifest = _read(FEATURE_PLAN), _read(data / "feature_manifest.json")
    old_state, summary = _read(data / "preprocessing.json"), _read(data / "summary.json")
    raw_manifest = _read(raw / "profiles/feature_manifest.json")
    names = plan["feature_names"]
    if (not names or len(names) != len(set(names)) or manifest["feature_names"] != names
            or old_state["feature_names"] != names):
        raise ValueError("Feature plan, manifest and saved preprocessing order must agree")
    if summary.get("stint_policy") != "all" or summary.get("excluded_stints") != 0:
        raise ValueError("Require the existing all-stints dataset with zero exclusions")
    audits, split_keys = _read_audits(data, summary)
    requests = set.union(*split_keys.values())
    training_keys = split_keys["train"]
    if len(training_keys) != old_state["training_unique_profiles"] or len(training_keys) != summary["training_unique_profiles"]:
        raise ValueError("Training profile assignments differ from saved preprocessing/summary")
    for split in SPLITS:
        _check_archive(data / f"{split}.npz", audits[split], len(names))
    source_files = [data / name for name in ("summary.json", "feature_manifest.json", "preprocessing.json")]
    source_files += [data / f"{split}{suffix}" for split in SPLITS for suffix in (".npz", "_audit.parquet")]
    source_files += [raw / "profiles/profiles.parquet", raw / "profiles/feature_manifest.json", FEATURE_PLAN]
    source_files += [Path(features.__file__), Path(catalog.__file__), REPO / "project/data_pipeline/prepare.py"]
    source_hashes = {str(path): _digest(path) for path in source_files}
    vectors, state = profile_vectors(raw, requests, training_keys, plan)
    if set(vectors) != requests or state["feature_names"] != names or state["training_unique_profiles"] != len(training_keys):
        raise ValueError("Rebuilt vectors/state disagree with exact requested training profiles")
    if any(value.shape != (len(names),) or value.dtype != np.float32 or not np.isfinite(value).all() for value in vectors.values()):
        raise ValueError("Rebuilt profile vectors must be finite float32 values in feature order")
    raw_keys = pd.read_parquet(raw / "profiles/profiles.parquet", columns=KEYS)
    source_profile_keys = set(map(tuple, raw_keys.to_numpy()))
    corrections = {}
    for name in names:
        descriptor = raw_manifest["features"].get(name)
        if descriptor is not None:
            corrected = catalog.correct_feature_descriptor(descriptor)
            if descriptor != corrected:
                corrections[name] = dict(before=descriptor, after=corrected)
    policy_metadata = dict(cleaning_version=policy, cleaning_policy_version=features.CLEANING_VERSION,
                           source_metadata_corrections=corrections,
                           cleaning_rule_notes=["EFF_FG_PCT shares the effective field-goal upper bound of 1.5."])
    output.mkdir(parents=True, exist_ok=False)
    split_reports = {}
    for split in SPLITS:
        split_reports[split] = _rewrite_archive(data / f"{split}.npz", output / f"{split}.npz", audits[split],
                                                vectors, len(names), chunk_rows)
        audit_name = f"{split}_audit.parquet"
        shutil.copy2(data / audit_name, output / audit_name)
        if _digest(output / audit_name) != source_hashes[str(data / audit_name)]:
            raise ValueError(f"Copied {split} audit changed")
        split_reports[split].update(rows=len(audits[split]), unique_profiles=len(split_keys[split]),
                                    missing_source_profiles=len(split_keys[split] - source_profile_keys),
                                    audit_byte_identical=True, row_keys_and_order_unchanged=True)
    _write(output / "preprocessing.json", state)
    _write(output / "feature_manifest.json", manifest | policy_metadata)
    _write(output / "summary.json", summary | policy_metadata)
    for path, expected in source_hashes.items():
        if _digest(path) != expected:
            raise ValueError(f"Source changed during rebuild: {path}")
    report = dict(status="complete", input_dir=str(data), raw_dir=str(raw), output_dir=str(output),
                  **policy_metadata, source_sha256=source_hashes, feature_count=len(names),
                  requested_unique_profiles=len(requests), training_unique_profiles=len(training_keys),
                  source_stints=summary["source_stints"], retained_stints=sum(len(audit) for audit in audits.values()),
                  excluded_stints=0, source_files_unchanged=True,
                  margins_context_duration_and_legacy_targets_unchanged=True,
                  preprocessing_changes=_state_changes(old_state, state, names), splits=split_reports,
                  output_sha256={path.name: _digest(path) for path in sorted(output.iterdir()) if path.is_file()},
                  test_performance_evaluated=False)
    _write(output / "rebuild_report.json", report)
    print(json.dumps({key: report[key] for key in ("status", "output_dir", "feature_count", "retained_stints",
                                                 "training_unique_profiles", "source_files_unchanged")}, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--chunk-rows", type=int, default=1024)
    args = parser.parse_args()
    run(args.data_dir, args.raw_dir, args.output_dir, args.chunk_rows)


if __name__ == "__main__":
    main()

"""Independently verify mapped regular-season preprocessing and every tensor.

All held-out inputs are inspected solely for integrity. No checkpoint,
prediction, training run, or model-performance metric is opened.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from project.data_pipeline.features import clean_profiles
from experiments.stints_attention_regression.audit_tensor_features import _array_header
from experiments.stints_attention_regression.data import check_audit_split_separation, validate_stint_policy
from .feature_set import load_feature_set


REPO = Path(__file__).resolve().parents[2]
EXPERIMENT = Path(__file__).resolve().parent
DEFAULT_DATA = REPO / "project/data/processed/stints_6seasons_regular_profiles_452_min120"
DEFAULT_RAW = REPO / "project/data/raw_6seasons"
DEFAULT_OUTPUT = EXPERIMENT / "outputs/verification_min120"
KEYS = ["season", "season_type", "player_id"]
SIDES = ("home", "away")
SPLITS = ("train", "dev", "test")
PLAYER_COLUMNS = [f"{side}_player_{i}_id" for side in SIDES for i in range(1, 6)]


def _read(path):
    return json.loads(Path(path).read_text())


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _mapped_keys(audit):
    keys = set()
    for column in PLAYER_COLUMNS:
        keys.update((season, "Regular Season", int(player)) for season, player in
                    audit[["season", column]].drop_duplicates().itertuples(index=False, name=None))
    return keys


def _manual_vectors(values, training_positions, names, metadata, state):
    """Fit and transform independently of profile_vectors/fit_preprocessor."""
    training = values[training_positions].astype(np.float64)
    binary = [name for name in names if metadata.get(name, {}).get("kind") == "position"
              or name.startswith("POSITION_") or name == "has_season_profile"]
    fixed = {"season_stats_missing_fraction": 1.}
    _require(state["binary_features"] == binary and state["fixed_ranges"] == fixed,
             "Saved binary/fixed-range policies differ")
    _require(state["clip_percentiles"] == [.5, 99.5] and state["ddof"] == 0,
             "Saved clipping or variance conventions differ")
    manual = {key: [] for key in ("impute_values", "centers", "scales", "observed_counts", "missing_counts")}
    clipping, constants, missing_features, rows = {}, [], [], []
    normalized = np.empty(values.shape, dtype=np.float32)
    max_mean, max_std = 0., 0.
    for index, name in enumerate(names):
        column = training[:, index]
        observed = column[np.isfinite(column)].copy()
        policy = "binary" if name in binary else "fixed_range" if name in fixed else "continuous"
        bounds = None
        if len(observed) and policy == "continuous":
            bounds = np.percentile(observed, [.5, 99.5])
            clipping[name] = bounds.tolist()
            observed = np.clip(observed, *bounds)
        if not len(observed):
            replacement, center, scale = 0., 0., 1.
            constants.append(name)
            missing_features.append(name)
        elif policy == "binary":
            _require(np.isin(observed, [0., 1.]).all(), f"Nonbinary observation: {name}")
            replacement = float(np.count_nonzero(observed) > len(observed) / 2)
            center, scale = 0., 1.
            if observed.min() == observed.max():
                constants.append(name)
        elif policy == "fixed_range":
            _require(np.all((observed >= 0) & (observed <= 1)), "Missing fraction outside [0,1]")
            replacement, center, scale = float(observed.mean()), 0., 1.
            if observed.min() == observed.max():
                constants.append(name)
        else:
            replacement = center = float(observed.mean())
            scale = float(np.sqrt(np.square(observed - center).sum() / len(training)))
            if scale == 0:
                scale = 1.
                constants.append(name)
        manual["impute_values"].append(replacement)
        manual["centers"].append(center)
        manual["scales"].append(scale)
        manual["observed_counts"].append(len(observed))
        manual["missing_counts"].append(len(training) - len(observed))
        full = values[:, index].astype(np.float64)
        finite = np.isfinite(full)
        if bounds is not None:
            full[finite] = np.clip(full[finite], *bounds)
        full[~finite] = replacement
        transformed = (full - center) / scale
        normalized[:, index] = transformed.astype(np.float32)
        train_values = transformed[training_positions]
        if policy == "continuous" and name not in constants:
            max_mean = max(max_mean, abs(float(train_values.mean())))
            max_std = max(max_std, abs(float(train_values.std()) - 1.))
        rows.append(dict(feature=name, policy=policy, observed=len(observed), missing=len(training)-len(observed),
                         impute=replacement, center=center, scale=scale,
                         training_normalized_mean=float(train_values.mean()),
                         training_normalized_std=float(train_values.std())))
    differences = {}
    for key, values in manual.items():
        expected = np.asarray(state[key], float)
        _require(expected.shape == (len(names),), f"Saved {key} shape differs")
        differences[key] = float(np.max(np.abs(np.asarray(values, float) - expected)))
        _require(np.allclose(values, expected, rtol=1e-12, atol=1e-12), f"Saved {key} differs from independent math")
    _require(set(clipping) == set(state["clipping_bounds"]), "Saved clipping feature set differs")
    differences["clipping_bounds"] = max((float(np.max(np.abs(np.asarray(value) - state["clipping_bounds"][name])))
                                          for name, value in clipping.items()), default=0.)
    _require(differences["clipping_bounds"] <= 1e-12, "Saved clipping percentiles differ")
    _require(constants == state["constant_features"] and missing_features == state["all_missing_features"],
             "Saved constant/missing feature declarations differ")
    _require(max_mean < 1e-10 and max_std < 1e-10 and np.isfinite(normalized).all(),
             "Independent continuous normalization is not finite/standardized")
    return normalized, rows, dict(saved_state_max_absolute_differences=differences,
                                  max_absolute_continuous_training_mean=max_mean,
                                  max_absolute_continuous_training_std_minus_one=max_std)


def _unchanged_source(data, source, audits):
    records = {}
    cutoff = validate_stint_policy(_read(data / "summary.json"))
    for split, audit in audits.items():
        original = pd.read_parquet(source / f"{split}_audit.parquet")
        indices = None
        if cutoff is not None:
            indices = np.flatnonzero(original.duration_seconds.to_numpy(float) >= cutoff)
            original = original.iloc[indices].copy().reset_index(drop=True)
            _require(np.array_equal(audit.parent_array_index, original.array_index), f"{split}: parent row alignment differs")
            original["array_index"] = np.arange(len(original))
        _require(set(original) <= set(audit), f"{split}: original audit columns were removed")
        pd.testing.assert_frame_equal(audit[original.columns], original)
        copied = []
        with zipfile.ZipFile(source / f"{split}.npz") as old, zipfile.ZipFile(data / f"{split}.npz") as new:
            _require(old.namelist() == new.namelist(), f"{split}: archive member set/order changed")
            for name in old.namelist():
                if name in {"home.npy", "away.npy"}:
                    continue
                if indices is None:
                    with old.open(name) as stream:
                        before = hashlib.file_digest(stream, "sha256").hexdigest()
                    with new.open(name) as stream:
                        after = hashlib.file_digest(stream, "sha256").hexdigest()
                    _require(before == after, f"{split}: nonplayer array changed: {name}")
                else:
                    with old.open(name) as stream:
                        before = np.lib.format.read_array(stream, allow_pickle=False)[indices]
                    with new.open(name) as stream:
                        after = np.lib.format.read_array(stream, allow_pickle=False)
                    _require(before.dtype == after.dtype and np.array_equal(before, after, equal_nan=True),
                             f"{split}: filtered nonplayer array differs: {name}")
                copied.append(name)
        records[split] = dict(rows=len(audit), original_audit_columns_unchanged=True,
                              unchanged_nonplayer_npy_members=copied)
    return records


def _check_build_fingerprints(data, build):
    verified = {}
    for group, paths in (("output", {str(data / name): expected for name, expected in build["output_sha256"].items()}),
                         ("source", build["source_sha256"])):
        checked = {}
        for filename, expected in paths.items():
            with Path(filename).open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            _require(actual == expected, f"Build {group} fingerprint changed: {filename}")
            checked[filename] = actual
        verified[f"verified_{group}_sha256"] = checked
        verified[f"{group}_fingerprints_match_build"] = True
    return verified


def verify(data_dir=DEFAULT_DATA, raw_dir=DEFAULT_RAW, output_dir=DEFAULT_OUTPUT, batch_rows=512):
    data, raw, output = [Path(value).resolve() for value in (data_dir, raw_dir, output_dir)]
    _require(not isinstance(batch_rows, bool) and isinstance(batch_rows, int) and batch_rows > 0,
             "batch_rows must be a positive integer")
    _require(not output.is_relative_to(data) and not output.is_relative_to(raw), "Audit output must be outside source data")
    plan, manifest = _read(data / "feature_plan.json"), _read(data / "feature_manifest.json")
    state, summary, build = [_read(data / name) for name in ("preprocessing.json", "summary.json", "build_report.json")]
    spec = load_feature_set(data / "feature_set.json")
    names, candidates = plan["feature_names"], plan["source_feature_names"]
    _require(names == spec["feature_names"] == manifest["feature_names"] == state["feature_names"],
             "Selected feature orders disagree")
    for value in (manifest, summary, build):
        _require(value.get("profile_source_policy") == "regular_season_only"
                 and value.get("profile_season_type") == "Regular Season"
                 and value.get("feature_set_id") == spec["feature_set_id"], "Regular-profile feature contract differs")
    _require(build["status"] == "complete", "Require a completed build")
    cutoff = validate_stint_policy(summary)
    _require(len(candidates) == plan["missing_fraction_denominator"] == build["missing_fraction_denominator"],
             "Missing-fraction denominator differs from source candidates")
    check_audit_split_separation(data)
    audits = {split: pd.read_parquet(data / f"{split}_audit.parquet") for split in SPLITS}
    for split, audit in audits.items():
        _require("profile_season_type" in audit and audit.profile_season_type.eq("Regular Season").all(),
                 f"{split}: profile_season_type must be Regular Season")
        if cutoff is not None:
            _require(audit.duration_seconds.ge(cutoff).all(), f"{split}: duration cutoff violated")
    original_checks = _unchanged_source(data, Path(build["input_dir"]), audits)
    per_split = {split: _mapped_keys(audit) for split, audit in audits.items()}
    all_keys = sorted(set.union(*per_split.values()))
    training_keys = per_split["train"]
    _require(len(training_keys) == state["training_unique_profiles"] == summary["training_unique_profiles"],
             "Mapped unique training-profile counts differ")
    source = pd.read_parquet(raw / "profiles/profiles.parquet")
    _require(not source.duplicated(KEYS).any(), "Duplicate raw profile keys")
    needed = pd.DataFrame(all_keys, columns=KEYS)
    matched = source.merge(needed, on=KEYS, how="inner", validate="one_to_one")
    _require(matched.season_type.eq("Regular Season").all(), "Playoff source profiles entered the reconstruction")
    source_index, requested_index = pd.MultiIndex.from_frame(matched[KEYS]), pd.MultiIndex.from_frame(needed)
    source_manifest = _read(raw / "profiles/feature_manifest.json")
    cleaned = clean_profiles(matched, candidates, source_manifest["features"], minimum_minutes=30.)
    frame = cleaned.set_axis(source_index).reindex(requested_index)
    frame["has_season_profile"] = (source_index.get_indexer(requested_index) >= 0).astype(float)
    frame["season_stats_missing_fraction"] = frame[candidates].isna().sum(axis=1).to_numpy(float) / len(candidates)
    values = frame[names].to_numpy(np.float32)
    lookup = {key: index for index, key in enumerate(all_keys)}
    training_positions = np.array([index for index, key in enumerate(all_keys) if key in training_keys])
    vectors, normalization_rows, math_report = _manual_vectors(values, training_positions, names,
                                                              source_manifest["features"], state)
    presence = names.index("has_season_profile")
    source_keys = set(map(tuple, source[KEYS].to_numpy()))
    missing = sorted(set(all_keys) - source_keys)
    _require(all(vectors[lookup[key], presence] == float(key in source_keys) for key in all_keys),
             "Normalized presence flags differ from exact regular-season coverage")
    tensors, missing_appearances = [], {}
    for split, audit in audits.items():
        missing_appearances[split] = 0
        with zipfile.ZipFile(data / f"{split}.npz") as archive:
            for side in SIDES:
                columns = [f"{side}_player_{i}_id" for i in range(1, 6)]
                ids = audit[columns].to_numpy(np.int64)
                positions = np.array([lookup[(season, "Regular Season", int(player))]
                                      for season, players in zip(audit.season, ids) for player in players]).reshape(-1, 5)
                for slot, column in enumerate(columns):
                    flag = column.removesuffix("_id") + "_has_regular_season_profile"
                    expected = np.array([(season, "Regular Season", int(player)) in source_keys
                                         for season, player in zip(audit.season, ids[:, slot])])
                    _require(flag in audit and np.array_equal(audit[flag].to_numpy(), expected),
                             f"{split}/{side}: regular-profile presence annotations differ")
                    missing_appearances[split] += int((~expected).sum())
                different = mismatches = nonfinite = 0
                maximum_error = 0.
                with archive.open(f"{side}.npy") as stream:
                    shape, dtype = _array_header(stream)
                    _require(shape == (len(audit), 5, len(names)), f"{split}/{side}: unexpected tensor shape")
                    for start in range(0, len(audit), batch_rows):
                        count = min(batch_rows, len(audit) - start)
                        size = count * 5 * len(names) * dtype.itemsize
                        payload = stream.read(size)
                        _require(len(payload) == size, f"{split}/{side}: truncated tensor")
                        actual = np.frombuffer(payload, dtype=dtype).reshape(count, 5, len(names))
                        expected = vectors[positions[start:start + count]]
                        error = np.abs(actual - expected)
                        different += int(np.count_nonzero(actual != expected))
                        mismatches += int(np.count_nonzero(error > 1e-6 + 1e-6 * np.abs(expected)))
                        nonfinite += int((~np.isfinite(actual)).sum())
                        maximum_error = max(maximum_error, float(np.max(error)))
                    _require(not stream.read(1), f"{split}/{side}: trailing tensor data")
                row = dict(split=split, side=side, rows=len(audit), feature_values=len(audit)*5*len(names),
                           differing_float_values=different, mismatched_values_at_tolerance=mismatches,
                           nonfinite_values=nonfinite, max_absolute_error=maximum_error)
                tensors.append(row)
                print(json.dumps(row), flush=True)
    report = dict(status="passed" if all(row["mismatched_values_at_tolerance"] == row["nonfinite_values"] == 0
                                         for row in tensors) else "failed",
                  data_dir=str(data), raw_dir=str(raw), feature_count=len(names),
                  profile_source_policy="regular_season_only", requested_unique_profiles=len(all_keys),
                  unique_training_profiles=len(training_keys), raw_regular_profiles_used=len(matched),
                  playoff_profiles_used=0, missing_regular_profile_keys=[list(key) for key in missing],
                  missing_regular_profile_appearances=missing_appearances, missing_fraction_denominator=len(candidates),
                  normalization=math_report, original_source_checks=original_checks, tensors=tensors,
                  retained_stints=sum(len(audit) for audit in audits.values()),
                  held_out_inputs_checked_for_integrity_only=True, model_test_performance_evaluated=False,
                  source_cleaning="Uses the tested clean_profiles rules; fitting and transformation are recomputed independently.")
    report.update(_check_build_fingerprints(data, build))
    output.mkdir(parents=True, exist_ok=True)
    with (output / "normalization_features.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(normalization_rows[0]))
        writer.writeheader()
        writer.writerows(normalization_rows)
    (output / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-rows", type=int, default=512)
    args = parser.parse_args()
    result = verify(args.data_dir, args.raw_dir, args.output_dir, args.batch_rows)
    print(json.dumps({key: result[key] for key in ("status", "feature_count", "retained_stints", "unique_training_profiles")}, indent=2))
    if result["status"] != "passed":
        raise SystemExit("Regular-profile tensor verification failed")


if __name__ == "__main__":
    main()

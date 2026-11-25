"""Rebuild profile preprocessing and export expected vectors for tensor auditing.

Reads all three assignment audits solely for data integrity. This helper never
loads stint tensor archives, model checkpoints, predictions, or test metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from project.data_pipeline.features import clean_profiles
from project.data_pipeline.prepare import KEYS, profile_vectors


REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA = REPO / "project/data/processed/stints_6seasons_unfiltered_features_v2"
DEFAULT_RAW = REPO / "project/data/raw_6seasons"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "outputs/followup_features_v2/feature_audit"
SPLITS = ("train", "dev", "test")
PLAYER_COLUMNS = [f"{side}_player_{i}_id" for side in ("home", "away") for i in range(1, 6)]


def read_json(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare_values(saved, rebuilt, *, atol=1e-6, rtol=1e-6, path=""):
    """Compare nested preprocessing fields, preserving list order and key sets."""
    if isinstance(saved, dict) and isinstance(rebuilt, dict):
        fields = set(saved) | set(rebuilt)
        children = [compare_values(saved[key], rebuilt[key], atol=atol, rtol=rtol, path=f"{path}.{key}")
                    if key in saved and key in rebuilt else dict(matches=False, max_absolute_difference=0.,
                                                                numeric_values=0, mismatches=[f"{path}.{key}: missing key"])
                    for key in sorted(fields)]
    elif isinstance(saved, list) and isinstance(rebuilt, list):
        if len(saved) != len(rebuilt):
            return dict(matches=False, max_absolute_difference=0., numeric_values=0,
                        mismatches=[f"{path}: different list lengths"])
        children = [compare_values(a, b, atol=atol, rtol=rtol, path=f"{path}[{i}]")
                    for i, (a, b) in enumerate(zip(saved, rebuilt))]
    elif isinstance(saved, (float, int)) and isinstance(rebuilt, (float, int)):
        difference = abs(saved - rebuilt)
        matches = bool(np.isfinite([saved, rebuilt]).all() and difference <= atol + rtol * abs(rebuilt))
        return dict(matches=matches, max_absolute_difference=difference, numeric_values=1,
                    mismatches=[] if matches else [f"{path}: {saved} != {rebuilt}"])
    else:
        matches = saved == rebuilt
        return dict(matches=matches, max_absolute_difference=0., numeric_values=0,
                    mismatches=[] if matches else [f"{path}: values differ"])
    return dict(matches=all(child["matches"] for child in children),
                max_absolute_difference=max((child["max_absolute_difference"] for child in children), default=0.),
                numeric_values=sum(child["numeric_values"] for child in children),
                mismatches=[mismatch for child in children for mismatch in child["mismatches"]])


def _coverage(values):
    present = np.isfinite(values)
    per_profile = present.mean(axis=1)
    return dict(profiles=len(values), features=values.shape[1], observed_cells=int(present.sum()),
                total_cells=int(present.size), observed_fraction=float(present.mean()),
                profiles_with_no_observations=int((~present.any(axis=1)).sum()),
                per_profile_fraction_min=float(per_profile.min()),
                per_profile_fraction_median=float(np.median(per_profile)),
                per_profile_fraction_max=float(per_profile.max()))


def run(data_dir=DEFAULT_DATA, raw_dir=DEFAULT_RAW, output_dir=DEFAULT_OUTPUT):
    data, raw, output = map(lambda value: Path(value).resolve(), (data_dir, raw_dir, output_dir))
    if output.is_relative_to(data) or output.is_relative_to(raw):
        raise ValueError("Audit artifacts must be outside prepared and raw data")
    plan_path = REPO / "project/data/feature_plan.json"
    plan = read_json(plan_path)
    manifest = read_json(data / "feature_manifest.json")
    saved_state = read_json(data / "preprocessing.json")
    summary = read_json(data / "summary.json")
    raw_manifest = read_json(raw / "profiles/feature_manifest.json")
    names, candidates = plan["feature_names"], plan["source_feature_names"]
    if names != manifest["feature_names"] or names != saved_state["feature_names"] or len(names) != 507:
        raise ValueError("Plan, prepared manifest and preprocessing feature orders disagree")
    if raw_manifest.get("feature_timing") != "same_season_final" or manifest.get("feature_timing") != "same_season_final":
        raise ValueError("Require explicitly retrospective same-season final profiles")
    source = pd.read_parquet(raw / "profiles/profiles.parquet")
    source_ids = pd.to_numeric(source.player_id, errors="raise").to_numpy(float)
    if not np.isfinite(source_ids).all() or np.any(source_ids <= 0) or np.any(source_ids != np.floor(source_ids)):
        raise ValueError("Raw profile player IDs must be positive finite integers")
    source["player_id"] = source.player_id.astype(np.int64)
    duplicate_keys = int(source.duplicated(KEYS).sum())
    if duplicate_keys:
        raise ValueError("Raw profiles contain duplicate season/phase/player keys")
    source_keys = set(map(tuple, source[KEYS].to_numpy()))
    per_split, requests, appearances = {}, set(), {}
    for split in SPLITS:
        audit = pd.read_parquet(data / f"{split}_audit.parquet", columns=[*KEYS[:2], *PLAYER_COLUMNS])
        if audit.isna().any().any():
            raise ValueError(f"{split}: missing player-profile assignment keys")
        player_ids = audit[PLAYER_COLUMNS].to_numpy(float)
        if not np.isfinite(player_ids).all() or np.any(player_ids <= 0) or np.any(player_ids != np.floor(player_ids)):
            raise ValueError(f"{split}: player IDs must be positive finite integers")
        split_keys, missing_appearances = set(), 0
        for column in PLAYER_COLUMNS:
            rows = audit[[*KEYS[:2], column]].rename(columns={column: "player_id"})
            rows["player_id"] = rows.player_id.astype(np.int64)
            slot_keys = list(map(tuple, rows.to_numpy()))
            split_keys.update(slot_keys)
            missing_appearances += sum(key not in source_keys for key in slot_keys)
        requests.update(split_keys)
        appearances[split] = dict(stints=len(audit), player_appearances=len(audit) * 10,
                                  missing_profile_appearances=missing_appearances)
        per_split[split] = split_keys
    training_keys = per_split["train"]
    vectors, rebuilt_state = profile_vectors(raw, requests, training_keys, plan)
    comparison = compare_values(saved_state, rebuilt_state)
    field_comparisons = {key: compare_values(saved_state.get(key), rebuilt_state.get(key), path=key)
                         for key in sorted(set(saved_state) | set(rebuilt_state))}
    ordered_keys = sorted(requests)
    matrix = np.stack([vectors[key] for key in ordered_keys]).astype(np.float32)

    # Independently align raw/cleaned observations to the requested exact keys.
    needed = pd.DataFrame(ordered_keys, columns=KEYS)
    matched_source = source.merge(needed, on=KEYS, how="inner", validate="one_to_one")
    requested_index = pd.MultiIndex.from_frame(needed)
    matched_index = pd.MultiIndex.from_frame(matched_source[KEYS])
    raw_numeric = matched_source[candidates].apply(pd.to_numeric, errors="coerce").astype(float)
    cleaned = clean_profiles(matched_source, candidates, raw_manifest["features"], minimum_minutes=30.)
    raw_aligned = raw_numeric.set_axis(matched_index).reindex(requested_index)
    clean_aligned = cleaned.set_axis(matched_index).reindex(requested_index)
    selected_raw = [name for name in names if name in candidates]
    derived = [name for name in names if name not in candidates]
    coverage = {}
    for split in SPLITS:
        keys = per_split[split]
        positions = np.array([i for i, key in enumerate(ordered_keys) if key in keys], dtype=np.int64)
        missing = sorted(keys - source_keys)
        coverage[split] = dict(appearances[split], unique_profile_keys=len(keys),
                              present_source_profiles=len(keys & source_keys), missing_source_profiles=len(missing),
                              missing_profile_keys=[dict(zip(KEYS, key)) for key in missing],
                              all_candidates_raw=_coverage(raw_aligned.to_numpy()[positions]),
                              all_candidates_after_cleanup=_coverage(clean_aligned.to_numpy()[positions]),
                              selected_source_raw=_coverage(raw_aligned[selected_raw].to_numpy()[positions]),
                              selected_source_after_cleanup=_coverage(clean_aligned[selected_raw].to_numpy()[positions]))
    phase_coverage = []
    for season, phase in sorted(set((key[0], key[1]) for key in requests)):
        keys = {key for key in requests if key[:2] == (season, phase)}
        phase_coverage.append(dict(season=season, season_type=phase, requested_profiles=len(keys),
                                   present_source_profiles=len(keys & source_keys),
                                   missing_source_profiles=len(keys - source_keys),
                                   training_profiles=len(keys & training_keys)))
    fingerprints = {"feature_plan": digest(plan_path), "raw_profiles": digest(raw / "profiles/profiles.parquet"),
                    "raw_feature_manifest": digest(raw / "profiles/feature_manifest.json"),
                    "prepared_feature_manifest": digest(data / "feature_manifest.json"),
                    "saved_preprocessing": digest(data / "preprocessing.json")}
    fingerprints.update({f"{split}_audit": digest(data / f"{split}_audit.parquet") for split in SPLITS})
    report = dict(status="passed" if comparison["matches"] else "failed", data_dir=str(data), raw_dir=str(raw),
                  integrity_only=True, model_predictions_read=False, model_test_performance_evaluated=False,
                  feature_order_matches=True, feature_count=len(names), source_candidate_count=len(candidates),
                  selected_source_feature_count=len(selected_raw), derived_features=derived,
                  raw_profiles=len(source), raw_duplicate_profile_keys=duplicate_keys,
                  requested_unique_profiles=len(requests), training_unique_profiles=len(training_keys),
                  saved_training_unique_profiles=saved_state["training_unique_profiles"],
                  summary_training_unique_profiles=summary["training_unique_profiles"],
                  training_counts_match=len(training_keys) == saved_state["training_unique_profiles"]
                                        == summary["training_unique_profiles"],
                  feature_timing="same_season_final", retrospective=True,
                  feature_timing_note="Season-final profiles include information after early-season stints; this is the declared retrospective contract.",
                  preprocessing_comparison=dict(absolute_tolerance=1e-6, relative_tolerance=1e-6,
                                                **comparison, fields=field_comparisons),
                  normalized_vectors=dict(shape=list(matrix.shape), dtype=str(matrix.dtype),
                                          all_finite=bool(np.isfinite(matrix).all()), minimum=float(matrix.min()),
                                          maximum=float(matrix.max())),
                  coverage=coverage, season_phase_coverage=phase_coverage, input_sha256=fingerprints)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "profile_vectors.npz", season=np.array([key[0] for key in ordered_keys]),
                        season_type=np.array([key[1] for key in ordered_keys]),
                        player_id=np.array([key[2] for key in ordered_keys], dtype=np.int64), vectors=matrix,
                        feature_names=np.array(names))
    (output / "state_reconstruction.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: report[key] for key in ("status", "feature_count", "raw_profiles", "requested_unique_profiles",
                                                  "training_unique_profiles", "training_counts_match", "normalized_vectors")}, indent=2))
    print("Saved:", output / "state_reconstruction.json")
    print("Saved:", output / "profile_vectors.npz")
    if not comparison["matches"] or not report["training_counts_match"]:
        raise ValueError("Saved preprocessing differs from the exact training-key reconstruction")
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

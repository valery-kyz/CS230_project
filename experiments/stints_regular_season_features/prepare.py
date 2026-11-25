"""Build regular-season-only player profiles with 55 frozen feature exclusions.

Every stint, target, split assignment and row position is preserved. A player's
regular-season profile is used for regular-season and playoff games alike.
Clipping, imputation and scaling are refitted on unique mapped training keys.
Missing regular-season profiles use training imputation and a zero presence
flag; playoff profiles never substitute for them.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from project.data_pipeline import features
from project.data_pipeline.prepare import KEYS, profile_vectors
from experiments.stints_attention_regression import rebuild_features as rebuild
from experiments.stints_attention_regression.data import check_audit_split_separation
from .feature_set import DEFAULT_FEATURE_SET, load_feature_set


REPO = Path(__file__).resolve().parents[2]
EXPERIMENT = Path(__file__).resolve().parent
FEATURE_PLAN = REPO / "project/data/feature_plan.json"
DEFAULT_DATA = REPO / "project/data/processed/stints_6seasons_shuffled_once_seed43"
DEFAULT_RAW = REPO / "project/data/raw_6seasons"
DEFAULT_OUTPUT = REPO / "project/data/processed/stints_6seasons_regular_profiles_452"
SOURCE_PHASE = "Regular Season"
SPLITS = rebuild.SPLITS
PLAYER_COLUMNS = rebuild.PLAYER_COLUMNS


def mapped_profile_keys(audit):
    keys = set()
    for column in PLAYER_COLUMNS:
        unique = audit[["season", column]].drop_duplicates()
        keys.update((season, SOURCE_PHASE, int(player)) for season, player in unique.itertuples(index=False, name=None))
    return keys


def _profile_audit(audit, source_keys):
    """Keep actual game phase and attach separate player-profile provenance."""
    annotated = audit.copy()
    added = ["profile_season_type"] + [column.removesuffix("_id") + "_has_regular_season_profile" for column in PLAYER_COLUMNS]
    if set(added) & set(audit):
        raise ValueError("Source already contains regular-profile annotations")
    annotated["profile_season_type"] = SOURCE_PHASE
    for column, flag in zip(PLAYER_COLUMNS, added[1:]):
        annotated[flag] = [(season, SOURCE_PHASE, int(player)) in source_keys
                           for season, player in audit[["season", column]].itertuples(index=False, name=None)]
    pd.testing.assert_frame_equal(annotated.drop(columns=added), audit)
    return annotated, added


def run(data_dir=DEFAULT_DATA, raw_dir=DEFAULT_RAW, output_dir=DEFAULT_OUTPUT,
        feature_set_path=DEFAULT_FEATURE_SET, chunk_rows=1024):
    data, raw, output = [Path(path).resolve() for path in (data_dir, raw_dir, output_dir)]
    feature_set_path = Path(feature_set_path).resolve()
    if output.exists():
        raise ValueError("Choose a fresh output directory; existing artifacts are preserved")
    if any(output == source or output.is_relative_to(source) or source.is_relative_to(output) for source in (data, raw)):
        raise ValueError("Keep output separate from raw and prepared inputs")
    if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows < 1:
        raise ValueError("chunk_rows must be a positive integer")
    spec = load_feature_set(feature_set_path)
    plan, manifest = rebuild._read(FEATURE_PLAN), rebuild._read(data / "feature_manifest.json")
    summary, old_state = rebuild._read(data / "summary.json"), rebuild._read(data / "preprocessing.json")
    original = spec["original_feature_names"]
    if (plan["feature_names"] != original or manifest["feature_names"] != original
            or old_state["feature_names"] != original):
        raise ValueError("Source feature plan, manifest and preprocessing must match the frozen original names")
    if summary.get("stint_policy") != "all" or summary.get("excluded_stints") != 0:
        raise ValueError("Require an all-stints source with zero exclusions")
    if manifest.get("cleaning_version") != features.CLEANING_POLICY:
        raise ValueError("Require the corrected profiles_v2 source dataset")
    # Reads small identity metadata only, including test integrity, never model performance.
    check_audit_split_separation(data)
    checked, _ = rebuild._read_audits(data, summary)
    audits = {split: pd.read_parquet(data / f"{split}_audit.parquet") for split in SPLITS}
    for split, audit in audits.items():
        pd.testing.assert_frame_equal(audit[rebuild.AUDIT_COLUMNS], checked[split])
        rebuild._check_archive(data / f"{split}.npz", audit, len(original))
    split_keys = {split: mapped_profile_keys(audit) for split, audit in audits.items()}
    requests, training_keys = set.union(*split_keys.values()), split_keys["train"]
    reduced_plan = dict(plan, feature_names=spec["feature_names"])
    source_files = [data / name for name in ("summary.json", "feature_manifest.json", "preprocessing.json")]
    source_files += [data / f"{split}{suffix}" for split in SPLITS for suffix in (".npz", "_audit.parquet")]
    if (data / "shuffle_order.npy").exists():
        source_files.append(data / "shuffle_order.npy")
    source_files += [raw / "profiles/profiles.parquet", raw / "profiles/feature_manifest.json", FEATURE_PLAN,
                     feature_set_path, Path(features.__file__), REPO / "project/data_pipeline/prepare.py"]
    hashes = {str(path): rebuild._digest(path) for path in source_files}
    vectors, state = profile_vectors(raw, requests, training_keys, reduced_plan)
    count = len(spec["feature_names"])
    if (set(vectors) != requests or state["feature_names"] != spec["feature_names"]
            or state["training_unique_profiles"] != len(training_keys)
            or any(value.shape != (count,) or value.dtype != np.float32 or not np.isfinite(value).all()
                   for value in vectors.values())):
        raise ValueError("Refitted vectors/preprocessing disagree with mapped training keys")
    source = pd.read_parquet(raw / "profiles/profiles.parquet")
    if source.duplicated(KEYS).any():
        raise ValueError("Duplicate raw player profile keys")
    source_keys = set(map(tuple, source[KEYS].to_numpy()))
    missing = sorted(requests - source_keys)
    presence_index = spec["feature_names"].index("has_season_profile")
    if any(float(vectors[key][presence_index]) != float(key in source_keys) for key in requests):
        raise ValueError("Missing-profile presence flags disagree with source coverage")
    missing_cases = []
    for season, phase, player in missing:
        names = source.loc[source.season.eq(season) & source.player_id.eq(player), "player_name"] if "player_name" in source else []
        missing_cases.append(dict(season=season, season_type=phase, player_id=player,
                                  player_name=str(next(iter(names), "")), in_training=bool((season, phase, player) in training_keys)))
    policy = dict(profile_source_policy=spec["profile_source_policy"], profile_season_type=SOURCE_PHASE,
                  missing_profile_policy=spec["missing_profile_policy"], feature_set_id=spec["feature_set_id"],
                  original_feature_count=len(original), feature_count=count,
                  excluded_feature_count=len(spec["excluded_feature_names"]),
                  excluded_feature_names=spec["excluded_feature_names"])
    output.mkdir(parents=True, exist_ok=False)
    reports = {}
    for split, audit in audits.items():
        # This temporary view changes only the lookup key. Saved audit phase stays actual.
        mapped = audit.assign(season_type=SOURCE_PHASE)
        reports[split] = rebuild._rewrite_archive(data / f"{split}.npz", output / f"{split}.npz",
                                                 mapped, vectors, count, chunk_rows)
        annotated, added = _profile_audit(audit, source_keys)
        annotated.to_parquet(output / f"{split}_audit.parquet", index=False)
        saved = pd.read_parquet(output / f"{split}_audit.parquet")
        pd.testing.assert_frame_equal(saved.drop(columns=added), audit)
        rebuild._check_archive(output / f"{split}.npz", audit, count)
        appearances_missing = sum(int((~annotated[column]).sum()) for column in added[1:])
        reports[split].update(rows=len(audit), actual_game_phase_counts=audit.season_type.value_counts().to_dict(),
            mapped_unique_profiles=len(split_keys[split]), missing_regular_profile_keys=len(split_keys[split] - source_keys),
            missing_regular_profile_appearances=appearances_missing,
            original_audit_columns_and_order_unchanged=True, row_keys_and_order_unchanged=True)
    if (data / "shuffle_order.npy").exists():
        shutil.copy2(data / "shuffle_order.npy", output / "shuffle_order.npy")
    shutil.copy2(feature_set_path, output / "feature_set.json")
    rebuild._write(output / "feature_plan.json", reduced_plan)
    rebuild._write(output / "feature_manifest.json", manifest | policy | dict(feature_names=spec["feature_names"]))
    rebuild._write(output / "preprocessing.json", state)
    rebuild._write(output / "summary.json", summary | policy | dict(training_unique_profiles=len(training_keys)))
    check_audit_split_separation(output)
    for path, expected in hashes.items():
        if rebuild._digest(path) != expected:
            raise ValueError(f"Source changed during preparation: {path}")
    if (data / "shuffle_order.npy").exists() and rebuild._digest(output / "shuffle_order.npy") != hashes[str(data / "shuffle_order.npy")]:
        raise ValueError("The saved one-time permutation changed")
    report = dict(status="complete", input_dir=str(data), raw_dir=str(raw), output_dir=str(output), **policy,
        requested_unique_profiles=len(requests), training_unique_profiles=len(training_keys),
        missing_regular_profile_keys=missing_cases, source_sha256=hashes, source_files_unchanged=True,
        preprocessing_refit_on_unique_mapped_training_profiles=True,
        source_candidate_count=len(plan["source_feature_names"]),
        missing_fraction_denominator=plan["missing_fraction_denominator"],
        source_stints=summary["source_stints"], retained_stints=sum(len(audit) for audit in audits.values()),
        excluded_stints=0, playoff_stints_retained=True, actual_game_phases_preserved=True,
        margins_context_duration_and_legacy_targets_unchanged=True,
        split_assignments_and_one_time_shuffle_order_unchanged=True, splits=reports,
        test_performance_evaluated=False,
        output_sha256={path.name: rebuild._digest(path) for path in sorted(output.iterdir()) if path.is_file()})
    rebuild._write(output / "build_report.json", report)
    print({key: report[key] for key in ("status", "feature_count", "excluded_feature_count", "retained_stints",
                                      "training_unique_profiles", "playoff_stints_retained")}, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--feature-set", type=Path, default=DEFAULT_FEATURE_SET)
    parser.add_argument("--chunk-rows", type=int, default=1024)
    args = parser.parse_args()
    run(args.data_dir, args.raw_dir, args.output_dir, args.feature_set, args.chunk_rows)


if __name__ == "__main__":
    main()

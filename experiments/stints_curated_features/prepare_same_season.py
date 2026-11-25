"""Prepare season-end Regular Season profiles on the frozen chronological splits."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd

from experiments.stints_game_split_vq32.prepare import (
    DEFAULT_PLAN,
    KEYS,
    SEEDS,
    profile_matrix,
)
from experiments.stints_unfiltered_bce import train as base
from experiments.stints_unfiltered_bce.prepare import SPLITS, fit_training_profiles


HERE = Path(__file__).resolve().parent
PRIOR_DATA = HERE.parent / "stints_game_split_vq32/data/chronological_game"
AUDIT = HERE.parents[1] / "project/data/integrity/stint_profile_coverage"
SELECTION = HERE / "selection/feature_sets.json"
OUTPUT = HERE / "outputs/same_season_final/data"
REGULAR_SEASON = "Regular Season"


def repaired_source(source_dir, ledger_path, curated_features, expected_recoveries):
    source = pd.read_parquet(source_dir / "profiles.parquet")
    ledger = pd.read_parquet(ledger_path)
    verified = ledger.loc[ledger.value.notna()].copy()
    if (len(verified) != expected_recoveries or verified.duplicated(KEYS + ["feature"]).any()
            or not verified.season_type.eq(REGULAR_SEASON).all()
            or not set(verified.feature) <= set(curated_features)
            or not verified.value.eq(0).all()
            or not verified.total_attempts.eq(0).all()
            or not verified.observed_games.gt(0).all()
            or not verified.observed_games.eq(verified.expected_games).all()):
        raise ValueError("Invalid or incomplete verified shot-count ledger")
    source = source.set_index(KEYS, verify_integrity=True)
    for feature, recovered in verified.groupby("feature", sort=False):
        index = pd.MultiIndex.from_frame(recovered[KEYS])
        if not index.isin(source.index).all() or not source.loc[index, feature].isna().all():
            raise ValueError(f"Recovery must fill an existing blank source cell for {feature}")
        source.loc[index, feature] = recovered.value.to_numpy()
    return source.reset_index(), verified


def prepare(output_dir=OUTPUT):
    output = Path(output_dir).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise ValueError(f"Choose a fresh dataset directory: {output}")
    if output.is_relative_to(PRIOR_DATA) or output.is_relative_to(AUDIT):
        raise ValueError("Write the rerun dataset separately from its frozen source files")

    stints_file = PRIOR_DATA / "stints_audit.parquet"
    prior_keys_file = PRIOR_DATA / "profile_keys.parquet"
    source_dir = AUDIT / "profiles"
    ledger_path = AUDIT / "curated_regular_missing_fields.parquet"
    audit_summary = AUDIT / "summary.json"
    sources = [stints_file, prior_keys_file, DEFAULT_PLAN, SELECTION, audit_summary, ledger_path,
               source_dir / "profiles.parquet", source_dir / "feature_manifest.json"]
    for seed in SEEDS:
        sources.extend(PRIOR_DATA / f"seed_{seed}" / name for name in (
            "feature_manifest.json", "preprocessing.json", *(f"{split}.npz" for split in SPLITS),
        ))
    hashes = {str(path): base.digest(path) for path in sources}
    plan = base.read_json(DEFAULT_PLAN)
    selection = base.read_json(SELECTION)
    if selection["original_feature_names"] != plan["feature_names"]:
        raise ValueError("The frozen feature selection and parent feature plan differ")
    curated = selection["feature_sets"]["120"]
    audit = base.read_json(audit_summary)["same_season_regular"]
    recovered_source, recoveries = repaired_source(
        source_dir, ledger_path, curated, audit["curated_120_proven_zero_counts"]
    )
    rows = pd.read_parquet(stints_file).sort_values("row_index").reset_index(drop=True)
    np.testing.assert_array_equal(rows.row_index, np.arange(len(rows)))
    season_map = rows[["profile_season", "season"]].drop_duplicates().set_index(
        "profile_season", verify_integrity=True
    ).season
    prior_keys = pd.read_parquet(prior_keys_file).sort_values("profile_index").reset_index(drop=True)
    retained_keys = prior_keys.assign(season=prior_keys.season.map(season_map))

    with tempfile.TemporaryDirectory(prefix=".same-season-", dir=output.parent) as temporary:
        working = Path(temporary)
        patched_dir = working / "source/profiles"
        patched_dir.mkdir(parents=True)
        recovered_source.to_parquet(patched_dir / "profiles.parquet", index=False)
        shutil.copyfile(source_dir / "feature_manifest.json", patched_dir / "feature_manifest.json")
        # This helper looks up the season and phase supplied in the profile columns.
        # Using the stint season here preserves all its cleaning and feature rules.
        values, lineups, keys, binary = profile_matrix(
            patched_dir.parent, rows.assign(profile_season=rows.season, profile_season_type=REGULAR_SEASON), plan
        )
        pd.testing.assert_frame_equal(keys[KEYS + ["profile_index"]], retained_keys[KEYS + ["profile_index"]])
        if len(keys) != audit["required_profiles"] or not keys.has_season_profile.all():
            raise ValueError("The season-end profiles must match every unchanged lineup identity")
        profile_lookup = keys.set_index(KEYS).profile_index
        raw_values = pd.DataFrame(values, columns=plan["feature_names"])
        surviving = sum(raw_values.loc[profile_lookup.loc[pd.MultiIndex.from_frame(block[KEYS])], feature]
                        .eq(0).sum() for feature, block in recoveries.groupby("feature"))
        staging = working / "data"
        staging.mkdir()
        keys.to_parquet(staging / "profile_keys.parquet", index=False)
        counts = {}
        for seed in SEEDS:
            parent = PRIOR_DATA / f"seed_{seed}"
            destination = staging / f"seed_{seed}"
            destination.mkdir()
            partitions = {split: base.load_partition(parent, split, len(keys)) for split in SPLITS}
            for split, part in partitions.items():
                indices = part["row_indices"]
                for lineup, expected in lineups.items():
                    np.testing.assert_array_equal(part[lineup], expected[indices])
                np.testing.assert_array_equal(part["target"], rows.target.to_numpy(np.float32)[indices])
                archive = parent / f"{split}.npz"
                copied = destination / archive.name
                shutil.copyfile(archive, copied)
                if base.digest(copied) != hashes[str(archive)]:
                    raise ValueError(f"Copied archive differs from the frozen partition: {archive}")
            np.testing.assert_array_equal(
                np.sort(np.concatenate([part["row_indices"] for part in partitions.values()])), np.arange(len(rows))
            )
            normalized, state = fit_training_profiles(
                values, lineups, partitions["train"]["row_indices"], plan["feature_names"], binary
            )
            previous_state = base.read_json(parent / "preprocessing.json")
            if state["training_profile_indices"] != previous_state["training_profile_indices"]:
                raise ValueError("The training-only fit must use the exact original profile indices")
            manifest = base.read_json(parent / "feature_manifest.json")
            manifest.update(feature_timing="same_season_final", profile_phase=REGULAR_SEASON,
                            profile_season_offset=0, intended_use="retrospective_analysis",
                            analysis_mode="conditional_on_observed_lineups_with_same_season_final_profiles",
                            recovery_ledger_sha256=hashes[str(ledger_path)])
            np.save(destination / "profiles.npy", normalized, allow_pickle=False)
            base.write_json(destination / "feature_manifest.json", manifest)
            base.write_json(destination / "preprocessing.json", state)
            base.load_profiles(destination)
            counts[str(seed)] = {"training_unique_profiles": state["training_unique_profiles"],
                                 "stints": {split: len(part["target"]) for split, part in partitions.items()}}

        if any(base.digest(path) != expected for path, expected in hashes.items()):
            raise ValueError("A frozen source changed during preparation")
        summary = {
            "feature_timing": "same_season_final", "intended_use": "retrospective_analysis",
            "profile_phase": REGULAR_SEASON, "cohort_seasons": sorted(rows.season.unique()),
            "stints": len(rows), "games": int(rows.game_id.nunique()), "required_profiles": len(keys),
            "missing_profiles": int((~keys.has_season_profile).sum()),
            "previously_missing_profiles": int((~prior_keys.has_season_profile).sum()),
            "recovered_source_counts": len(recoveries), "recovered_counts_after_cleaning": int(surviving),
            "curated_missing_values_before_imputation": int(raw_values[curated].isna().sum().sum()),
            "frozen_partitions_copied_byte_for_byte": True, "same_season_player_and_label_alignment_verified": True,
            "preprocessing_fit_on_unique_training_profiles_only": True, "seeds": counts,
            "source_sha256": hashes,
        }
        base.write_json(staging / "summary.json", summary)
        staging.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    summary = prepare(parser.parse_args().output_dir)
    print(f"Prepared {summary['stints']:,} stints with {summary['required_profiles']:,} profiles. "
          f"{summary['recovered_counts_after_cleaning']} recovered counts survived cleaning.")


if __name__ == "__main__":
    main()

"""Verify the season-end profile rebuild against the stint experiment cohort."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from project.data_pipeline.features import clean_profiles
from project.data_pipeline.verify_raw import PLAYER_IDS, PROFILE_KEYS
from project.download.catalog import build_queries
from project.download.profiles import load_cached, normalize_table

from .recover_counts import recover_cached_count_zeros, recover_count_zeros


OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[3]
RAW = ROOT / "project/data/raw_6seasons"
DATA = ROOT / "experiments/stints_game_split_vq32/data/chronological_game"
FEATURE_SELECTION = ROOT / "experiments/stints_curated_features/selection/feature_sets.json"
TRADITIONAL_BOX_SCORES = ROOT / "data_engineering/outputs/player_game_stats/player_game_stats.parquet"
REGULAR_SEASON = "Regular Season"
CORE_FIELDS = [f"base_pg_{field}" for field in ("GP", "MIN", "PTS", "FGA", "REB", "AST")]


def read_json(path):
    return json.loads(path.read_text())


def requested_profiles(stints, season_column, phase_column):
    players = stints.melt(
        id_vars=[season_column, phase_column], value_vars=PLAYER_IDS, value_name="player_id"
    ).rename(columns={season_column: "season", phase_column: "season_type"})
    if players[PROFILE_KEYS].isna().any().any() or not players.player_id.gt(0).all():
        raise ValueError("Stint lineups contain invalid profile keys")
    return players.groupby(PROFILE_KEYS, observed=True).size().rename("stint_slots").reset_index()


def feature_coverage(joined, names, metadata, cohort, feature_set):
    raw = joined[names].apply(pd.to_numeric, errors="coerce").astype(float)
    raw_missing = ~np.isfinite(raw)
    clean_missing = clean_profiles(joined, names, metadata).isna()
    weights = joined.stint_slots
    field_counts = pd.DataFrame({
        "raw_missing": raw_missing.sum(),
        "missing_after_cleaning": clean_missing.sum(),
        "raw_missing_stint_slots": raw_missing.mul(weights, axis=0).sum(),
        "missing_stint_slots_after_cleaning": clean_missing.mul(weights, axis=0).sum(),
    }).rename_axis("feature").reset_index().assign(cohort=cohort, feature_set=feature_set)
    summary = {
        "source_features": len(names),
        "cells": len(joined) * len(names),
        "raw_missing": int(raw_missing.to_numpy().sum()),
        "missing_after_cleaning": int(clean_missing.to_numpy().sum()),
        "profiles_with_all_raw_values": int((~raw_missing.any(axis=1)).sum()),
    }
    return summary, field_counts


def audit_source_gaps(joined, names, metadata):
    missing = ~np.isfinite(joined[names].apply(pd.to_numeric, errors="coerce").astype(float))
    rows, columns = np.nonzero(missing.to_numpy())
    gaps = joined.iloc[rows][PROFILE_KEYS + ["player_name", "stint_slots"]].reset_index(drop=True)
    gaps["feature"] = [names[column] for column in columns]
    gaps["family"] = gaps.feature.map({name: metadata[name]["family"] for name in names})
    queries = {(query.season, query.family): query for query in build_queries(
        sorted(joined.season.unique()), [REGULAR_SEASON], sorted(gaps.family.unique())
    )}
    gaps["reason"] = ""
    for key, group in gaps.groupby(["season", "family"]):
        query = queries[key]
        raw = load_cached(RAW / "cache/profiles", query)
        if raw is None:
            raise ValueError(f"Missing source cache for {key}")
        exclusions = []
        source, _, _ = normalize_table(raw, query, row_exclusions=exclusions)
        source = source.set_index("player_id")
        excluded_ids = {record["player_id"] for record in exclusions}
        for feature, feature_gaps in group.groupby("feature"):
            players = feature_gaps.player_id
            source_values = source[feature].reindex(players)
            if np.isfinite(source_values).any():
                raise ValueError(f"Finite source value missing from rebuilt profile: {key}, {feature}")
            gaps.loc[feature_gaps.index, "reason"] = np.select(
                [players.isin(source.index), players.isin(excluded_ids)],
                ["source_value_missing", "ambiguous_source_rows"],
                default="source_player_row_missing",
            )
    return gaps


def main():
    archive = read_json(OUTPUT / "six_season_raw_verification.json")
    collection = read_json(OUTPUT / "profiles/collection_report.json")
    manifest = read_json(OUTPUT / "profiles/feature_manifest.json")
    if (archive["status"] != "passed" or collection["status"] != "complete"
            or manifest["feature_timing"] != "same_season_final"):
        raise ValueError("Expected a verified six-season archive and complete season-end rebuild")

    stints = pd.read_parquet(DATA / "stints_audit.parquet", columns=[
        "game_id", "season", "season_type", "profile_season", "profile_season_type", *PLAYER_IDS
    ])
    profiles = pd.read_parquet(OUTPUT / "profiles/profiles.parquet")
    original = pd.read_parquet(RAW / "profiles/profiles.parquet")
    if not np.isfinite(original[CORE_FIELDS].astype(float)).all().all():
        raise ValueError("The six-season archive has missing basic statistics")
    archived_subset = original.loc[original.season.isin(stints.season), profiles.columns]
    pd.testing.assert_frame_equal(
        profiles.set_index(PROFILE_KEYS).sort_index(),
        archived_subset.set_index(PROFILE_KEYS).sort_index(),
        check_exact=True, check_dtype=False,
    )

    prior = requested_profiles(stints, "profile_season", "profile_season_type").merge(
        pd.read_parquet(DATA / "profile_keys.parquet"), on=PROFILE_KEYS, how="outer", validate="one_to_one"
    )
    if prior[["stint_slots", "has_season_profile"]].isna().any().any():
        raise ValueError("Saved previous-season profile keys do not match the stint lineups")
    missing_prior = prior.loc[~prior.has_season_profile].copy()
    if missing_prior.merge(original[PROFILE_KEYS], on=PROFILE_KEYS).shape[0]:
        raise ValueError("Missing previous-season profile exists in the archived NBA profiles")
    appearances = pd.read_parquet(RAW / "boxscores/player_game_stats.parquet", columns=[
        *PROFILE_KEYS, "minutes_seconds"
    ])
    played = appearances.loc[appearances.minutes_seconds.gt(0)].groupby(PROFILE_KEYS).size()
    missing_prior["prior_regular_season_games_in_archive"] = played.reindex(
        pd.MultiIndex.from_frame(missing_prior[PROFILE_KEYS]), fill_value=0
    ).to_numpy()
    playoff_keys = missing_prior[PROFILE_KEYS].assign(season_type="Playoffs")
    missing_prior["prior_playoff_games_in_archive"] = played.reindex(
        pd.MultiIndex.from_frame(playoff_keys), fill_value=0
    ).to_numpy()
    season_lookup = stints[["profile_season", "season"]].drop_duplicates().set_index("profile_season").season
    missing_prior["stint_season"] = missing_prior.season.map(season_lookup)
    missing_prior = missing_prior.merge(
        profiles.loc[profiles.season_type.eq(REGULAR_SEASON), ["season", "player_id", "player_name"]]
        .rename(columns={"season": "stint_season"}), on=["stint_season", "player_id"],
        how="left", validate="many_to_one",
    )

    plan = read_json(ROOT / "project/data/feature_plan.json")
    curated = read_json(FEATURE_SELECTION)["feature_sets"]["120"]
    measured = set(plan["source_feature_names"])
    feature_sets = {
        "model_507": [name for name in plan["feature_names"] if name in measured],
        "curated_120": [name for name in curated if name in measured],
    }
    metadata = manifest["features"]
    cohorts = {
        "same_season_same_phase": requested_profiles(stints, "season", "season_type"),
        "same_season_regular": requested_profiles(
            stints.assign(regular_phase=REGULAR_SEASON), "season", "regular_phase"
        ),
    }
    summary = {"feature_timing": manifest["feature_timing"], "intended_use": manifest["intended_use"],
               "six_season_archive": archive["counts"], "stints": len(stints),
               "games": int(stints.game_id.nunique()), "stint_slots": len(stints) * len(PLAYER_IDS),
               "reproduced_queries": collection["successful_queries"], "rebuilt_matches_archive": True,
               "previous_regular_season": {"required_profiles": len(prior),
                                           "missing_profiles": len(missing_prior),
                                           "missing_slots": int(missing_prior.stint_slots.sum()),
                                           "missing_profiles_with_regular_season_boxscores": int(
                                               missing_prior.prior_regular_season_games_in_archive.gt(0).sum()),
                                           "missing_profiles_with_playoff_boxscores": int(
                                               missing_prior.prior_playoff_games_in_archive.gt(0).sum())}}
    field_counts = []
    for cohort, keys in cohorts.items():
        joined = keys.merge(profiles, on=PROFILE_KEYS, how="left", validate="one_to_one", indicator=True)
        if not (joined._merge.eq("both").all() and joined.meta_profile_complete.eq(True).all()
                and np.isfinite(joined[CORE_FIELDS].astype(float)).all().all()):
            raise ValueError(f"{cohort} has missing profile records or basic statistics")
        summary[cohort] = {"required_profiles": len(keys), "matched_profiles": len(joined),
                           "matched_stint_slots": int(joined.stint_slots.sum()), "feature_coverage": {}}
        for feature_set, names in feature_sets.items():
            counts, fields = feature_coverage(joined, names, metadata, cohort, feature_set)
            summary[cohort]["feature_coverage"][feature_set] = counts
            field_counts.append(fields)
        if cohort == "same_season_regular":
            gaps = audit_source_gaps(joined, feature_sets["curated_120"], metadata)
            box_scores = pd.read_parquet(TRADITIONAL_BOX_SCORES, columns=[
                *PROFILE_KEYS, "game_id", "minutes_seconds", "fg3a", "fga"
            ])
            gap_keys = PROFILE_KEYS + ["feature"]
            box_recovery = recover_count_zeros(gaps, joined, box_scores).assign(recovery_source="box_scores")
            pending = gaps.merge(box_recovery[gap_keys], on=gap_keys, how="left", indicator=True)
            totals_recovery = recover_cached_count_zeros(
                pending.loc[pending._merge.eq("left_only")], joined, RAW / "cache/profiles"
            ).assign(recovery_source="season_totals")
            recovered = pd.concat([box_recovery, totals_recovery], ignore_index=True)
            gaps = gaps.merge(recovered, on=gap_keys, how="left", validate="one_to_one")
            summary[cohort].update({
                "curated_120_raw_gap_reasons": gaps.reason.value_counts().to_dict(),
                "curated_120_proven_zero_counts": len(recovered),
                "curated_120_recovery_sources": recovered.recovery_source.value_counts().to_dict(),
                "curated_120_raw_gaps_after_recovery": int(gaps.value.isna().sum()),
            })
            gaps.to_parquet(OUTPUT / "curated_regular_missing_fields.parquet", index=False)

    missing_prior.to_parquet(OUTPUT / "missing_prior_profiles.parquet", index=False)
    pd.concat(field_counts, ignore_index=True).to_parquet(OUTPUT / "feature_coverage.parquet", index=False)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

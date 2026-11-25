"""Independently audit complete-game separation and past-only player profiles."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from project.data_pipeline.features import clean_profiles, fit_preprocessor, transform
from experiments.stints_unfiltered_bce import train as base


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
POLICIES = ("random_game", "chronological_game")
SPLITS = ("train", "dev", "test")
KEYS = ["season", "season_type", "player_id"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def previous_season(season):
    first, second = str(season).split("-")
    require(len(first) == 4 and len(second) == 2 and int(second) == (int(first)+1)%100,
            "Invalid target season")
    return f"{int(first)-1:04d}-{int(first)%100:02d}"


def reconstruct_profiles(raw_dir, keys, plan):
    """Reconstruct raw prior-season rows from immutable source tables."""
    source = pd.read_parquet(raw_dir/"profiles/profiles.parquet")
    source["season"] = source.season.astype(str)
    source["season_type"] = source.season_type.astype(str)
    source["player_id"] = source.player_id.astype(np.int64)
    require(not source.duplicated(KEYS).any(), "Duplicate source player profile")
    manifest = base.read_json(raw_dir/"profiles/feature_manifest.json")
    candidates, names = plan["source_feature_names"], plan["feature_names"]
    requested = keys[KEYS]
    source = source.merge(requested, on=KEYS, how="inner", validate="one_to_one")
    source_index = pd.MultiIndex.from_frame(source[KEYS])
    requested_index = pd.MultiIndex.from_frame(requested)
    cleaned = clean_profiles(source, candidates, manifest["features"], minimum_minutes=30.)
    frame = cleaned.set_axis(source_index).reindex(requested_index)
    available = source_index.get_indexer(requested_index) >= 0
    frame["has_season_profile"] = available.astype(float)
    frame["season_stats_missing_fraction"] = frame[candidates].isna().sum(axis=1)/len(candidates)
    binary = [name for name in names if manifest["features"].get(name, {}).get("kind") == "position"
              or name.startswith("POSITION_") or name == "has_season_profile"]
    return frame[names].to_numpy(np.float32), available, binary


def verify(output_dir=HERE/"data", *, seeds=(42,43,44), write=True):
    root = Path(output_dir).resolve()
    record = base.read_json(root/"summary.json")
    for name, expected in record.get("source_sha256", {}).items():
        require(base.digest(Path(name)) == expected, "A prepared dataset source has changed")
    cohort_path = Path(record.get("cohort_path", ROOT/"experiments/stints_unfiltered_bce/data/stints_audit.parquet"))
    raw = Path(record.get("raw_dir", ROOT/"project/data/raw_6seasons"))
    plan_path = Path(record.get("plan_path", ROOT/"project/data/feature_plan.json"))
    plan = base.read_json(plan_path)
    source = pd.read_parquet(cohort_path).reset_index(drop=True)
    require(np.array_equal(source.row_index, np.arange(len(source))), "Source row identities changed")
    require(not source.duplicated(["game_id","stint_id"]).any(), "Duplicate source stints")
    names = plan["feature_names"]
    require(len(names) == len(set(names)) == 507, "Expected the original ordered 507 features")
    target = np.where(source.home_points > source.away_points, 1.,
                      np.where(source.home_points < source.away_points, 0., .5)).astype(np.float32)
    expected_seasons = source.season.astype(str).map(previous_season)
    source_columns = list(source.columns)
    policies, checksums, raw_reference, chronological_reference = {}, {}, None, None
    for policy in POLICIES:
        parent = root/policy
        audit = pd.read_parquet(parent/"stints_audit.parquet").reset_index(drop=True)
        pd.testing.assert_frame_equal(audit[source_columns], source, check_dtype=False)
        require(audit.profile_season.astype(str).equals(expected_seasons), "Feature source is not the previous season")
        require(audit.profile_season_type.eq("Regular Season").all(), "Feature source must be previous Regular Season")
        require(np.array_equal(audit.target.to_numpy(np.float32), target), "Source targets changed")
        keys = pd.read_parquet(parent/"profile_keys.parquet").sort_values("profile_index").reset_index(drop=True)
        require(np.array_equal(keys.profile_index, np.arange(len(keys))), "Incomplete profile row alignment")
        require(not keys.duplicated(KEYS).any() and keys.season_type.eq("Regular Season").all(), "Invalid prior-profile keys")
        values = np.load(parent/"raw_profiles.npy", allow_pickle=False)
        rebuilt, available, binary = reconstruct_profiles(raw, keys, plan)
        np.testing.assert_array_equal(values, rebuilt)
        np.testing.assert_array_equal(keys.has_season_profile.to_numpy(bool), available)
        if raw_reference is None:
            raw_reference = values
        else:
            np.testing.assert_array_equal(raw_reference, values)
        lookup = pd.MultiIndex.from_frame(keys[KEYS])
        expected_lineups = {}
        for side in ("home","away"):
            blocks = []
            for slot in range(1,6):
                requested = pd.MultiIndex.from_arrays([expected_seasons,
                    np.repeat("Regular Season",len(source)), source[f"{side}_player_{slot}_id"].astype(np.int64)])
                blocks.append(lookup.get_indexer(requested))
            expected_lineups[f"{side}_indices"] = np.column_stack(blocks).astype(np.int64)
        require(all((value >= 0).all() for value in expected_lineups.values()), "Missing lineup profile references")
        policy_result = {}
        for seed in seeds:
            directory = parent/f"seed_{seed}"
            profiles, manifest, state = base.load_profiles(directory)
            require(manifest["feature_names"] == names, "Feature ordering changed")
            require("previous" in manifest.get("feature_timing", ""), "Missing past-only feature timing contract")
            parts = {split:base.load_partition(directory,split,len(keys)) for split in SPLITS}
            all_rows = np.concatenate([part["row_indices"] for part in parts.values()])
            np.testing.assert_array_equal(np.sort(all_rows), np.arange(len(source)))
            game_sets, stats = {}, {}
            membership = np.full(len(source),-1,dtype=np.int8)
            for index, split in enumerate(SPLITS):
                part = parts[split]
                positions = part["row_indices"]
                membership[positions] = index
                current = source.iloc[positions]
                np.testing.assert_array_equal(part["target"], target[positions])
                for side,indices in expected_lineups.items():
                    np.testing.assert_array_equal(part[side], indices[positions])
                game_sets[split] = set(current.game_id.astype(str))
                stats[split] = dict(stints=len(current),games=len(game_sets[split]),
                    first_date=str(pd.to_datetime(current.game_date).min().date()),
                    last_date=str(pd.to_datetime(current.game_date).max().date()),
                    missing_profile_player_slots=int(sum((~available[part[side]]).sum() for side in expected_lineups)))
            assignments = pd.read_parquet(directory/"split_assignments.parquet").sort_values("row_index").reset_index(drop=True)
            pd.testing.assert_frame_equal(assignments[source_columns], source, check_dtype=False)
            np.testing.assert_array_equal(assignments.split.to_numpy(), np.array(SPLITS)[membership])
            for split, part in parts.items():
                np.testing.assert_array_equal(assignments.iloc[part["row_indices"]].array_index,
                                              np.arange(len(part["row_indices"])))
            declared = base.read_json(directory/"summary.json")["counts"]
            for split, actual in stats.items():
                require(declared[split]["examples"] == actual["stints"] and
                        declared[split]["games"] == actual["games"] and
                        declared[split]["date_min"] == actual["first_date"] and
                        declared[split]["date_max"] == actual["last_date"], "Declared partition counts/dates differ")
            for first,second in (("train","dev"),("train","test"),("dev","test")):
                require(not game_sets[first]&game_sets[second], f"{policy}/{seed}: game overlap")
            if policy == "chronological_game":
                for first,second in (("train","dev"),("dev","test")):
                    require(stats[first]["last_date"] < stats[second]["first_date"], "Chronological date overlap")
                if chronological_reference is None:
                    chronological_reference = membership
                else:
                    np.testing.assert_array_equal(chronological_reference, membership)
            else:
                games = np.array(sorted(source.game_id.astype(str).unique()))
                order = np.random.default_rng(seed).permutation(len(games))
                first,second = int(.7*len(games)),int(.7*len(games))+int(.15*len(games))
                for split,selected in zip(SPLITS,np.split(order,[first,second])):
                    require(game_sets[split] == set(games[selected]), "Random partition differs from unique-game shuffle")
            train_positions = parts["train"]["row_indices"]
            training_profiles = np.unique(np.concatenate([indices[train_positions].ravel() for indices in expected_lineups.values()]))
            np.testing.assert_array_equal(state["training_profile_indices"],training_profiles)
            recomputed = fit_preprocessor(values[training_profiles],names,binary,clip_percentiles=(3.,97.))
            for key,value in recomputed.items():
                require(state[key] == value, f"Normalizer is not train-only: {key}")
            np.testing.assert_array_equal(profiles, transform(values,recomputed))
            policy_result[str(seed)] = dict(splits=stats,no_game_overlap=True,all_source_stints_exactly_once=True,
                previous_season_features_only=True,normalization_recomputed_from_training_profiles=True,
                training_unique_profiles=len(training_profiles))
            for name in ("profiles.npy","feature_manifest.json","preprocessing.json","train.npz","dev.npz","test.npz","split_assignments.parquet","summary.json"):
                path = directory/name
                checksums[str(path)] = base.digest(path)
        policies[policy] = dict(seeds=policy_result)
        for name in ("stints_audit.parquet","profile_keys.parquet","raw_profiles.npy"):
            path = parent/name
            checksums[str(path)] = base.digest(path)
    result = dict(status="passed",source_stints=len(source),source_games=int(source.game_id.nunique()),
        feature_count=507,feature_timing="previous_season_regular_season",
        policies=policies,files_sha256=checksums,test_performance_evaluated=False)
    if write:
        base.write_json(root/"verification.json",result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=HERE/"data")
    args = parser.parse_args()
    result = verify(args.data_dir)
    print({key:value for key,value in result.items() if key not in {"files_sha256","policies"}})


if __name__ == "__main__":
    main()

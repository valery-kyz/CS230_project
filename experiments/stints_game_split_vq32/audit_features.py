"""Audit collected features without fitting models or changing frozen inputs."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from project.data_pipeline.features import clean_profiles
from experiments.stints_unfiltered_bce.train import digest, read_json, write_json
from experiments.stints_unfiltered_bce.network import StintMLP


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE/"data"
OUTPUT = HERE/"outputs/feature_regularization_audit"
POLICIES = ("random_game", "chronological_game")
SEEDS = (42,43,44)
KEYS = ["season", "season_type", "player_id"]


def duplicates(values, names):
    """Exact column duplicates, treating missingness as part of each feature."""
    groups = defaultdict(list)
    for j,name in enumerate(names):
        column = np.asarray(values[:,j],np.float64)
        valid = np.isfinite(column)
        payload = np.where(valid,column,0.).astype("<f8").tobytes()+valid.tobytes()
        groups[hashlib.sha256(payload).hexdigest()].append(name)
    return [group for group in groups.values() if len(group)>1]


def latent_axis_correlations(data,names,metadata):
    """Associate frozen encoder PC1 with training inputs, without outcome labels."""
    torch.set_num_threads(2)
    records,all_correlations=[],[]
    selected_names=["base_pg_AGE","base_pg_GP","base_pg_MIN","base_pg_PTS","base_pg_PLUS_MINUS",
        "advanced_OFF_RATING","advanced_DEF_RATING","advanced_NET_RATING","advanced_USG_PCT",
        "advanced_PIE","usage_USG_PCT","has_season_profile","season_stats_missing_fraction",
        "POSITION_G","POSITION_F","POSITION_C","bio_HEIGHT_INCHES","bio_WEIGHT"]
    for batch,run_name in ((256,"game_split_comparison"),(1024,"game_split_batch1024")):
        for policy in POLICIES:
            for seed in SEEDS:
                directory=data/policy/f"seed_{seed}"
                state=read_json(directory/"preprocessing.json")
                training=np.load(directory/"profiles.npy",allow_pickle=False)[state["training_profile_indices"]]
                checkpoint=HERE/"outputs"/run_name/policy/f"seed_{seed}"/"continuous/best.pt"
                saved=torch.load(checkpoint,weights_only=True,map_location="cpu")
                model=StintMLP(**saved["model_config"])
                model.load_state_dict(saved["state_dict"])
                model.eval()
                with torch.inference_mode():
                    encoded=model.encoder(torch.from_numpy(training)).numpy().astype(np.float64)
                centered=encoded-encoded.mean(axis=0)
                _,singular,vh=np.linalg.svd(centered,full_matrices=False)
                scores=centered@vh[0]
                x=training.astype(np.float64)-training.mean(axis=0,dtype=np.float64)
                denominator=np.sqrt(np.square(x).sum(axis=0)*np.square(scores).sum())
                correlations=np.divide(x.T@scores,denominator,out=np.zeros(len(names)),where=denominator>0)
                # Fix arbitrary PCA sign using a prespecified observed input,
                # rather than outcome labels or whichever feature ranks first.
                if correlations[names.index("base_pg_PTS")]<0:
                    scores=-scores
                    correlations=-correlations
                present=training[:,names.index("has_season_profile")]>0
                xp=training[present].astype(np.float64)-training[present].mean(axis=0,dtype=np.float64)
                sp=scores[present]-scores[present].mean()
                dp=np.sqrt(np.square(xp).sum(axis=0)*np.square(sp).sum())
                cp=np.divide(xp.T@sp,dp,out=np.zeros(len(names)),where=dp>0)
                rows=[]
                for j,name in enumerate(names):
                    rows.append(dict(batch=batch,policy=policy,seed=seed,feature=name,
                        family=metadata.get(name,{}).get("family","derived"),
                        metric=metadata.get(name,{}).get("metric",name),
                        correlation=float(correlations[j]) if denominator[j]>0 else None,
                        correlation_available_profiles_only=float(cp[j]) if dp[j]>0 else None))
                ranked=sorted((row for row in rows if row["correlation"] is not None),key=lambda row:-abs(row["correlation"]))
                families,metrics,distinct=set(),set(),[]
                for row in ranked:
                    if row["family"] in families or row["metric"] in metrics:continue
                    distinct.append(row)
                    families.add(row["family"])
                    metrics.add(row["metric"])
                    if len(distinct)==12:break
                records.append(dict(batch=batch,policy=policy,seed=seed,training_profiles=len(training),
                    selected_epoch=saved["epoch"],first_pc_variance_fraction=float(singular[0]**2/np.square(singular).sum()),
                    orientation="Positive correlation with base_pg_PTS; no labels used",
                    top_40=ranked[:40],top_distinct_family_and_metric=distinct,
                    prespecified={row["feature"]:row["correlation"] for row in rows if row["feature"] in selected_names},
                    prespecified_available_profiles_only={row["feature"]:row["correlation_available_profiles_only"] for row in rows if row["feature"] in selected_names},
                    checkpoint_sha256=digest(checkpoint)))
                all_correlations.extend(rows)
    return records,all_correlations


def run(data_dir=DATA, output_dir=OUTPUT):
    data,output = Path(data_dir).resolve(),Path(output_dir).resolve()
    if data == output or data.is_relative_to(output) or output.is_relative_to(data):
        raise ValueError("Keep audit output separate from prepared inputs")
    output.mkdir(parents=True,exist_ok=True)
    root_summary = read_json(data/"summary.json")
    raw = Path(root_summary["raw_dir"])
    plan = read_json(root_summary["plan_path"])
    metadata = read_json(raw/"profiles/feature_manifest.json")["features"]
    names,candidates = plan["feature_names"],plan["source_feature_names"]
    selected_source = [name for name in names if name in candidates]
    spec_path = HERE.parent/"stints_regular_season_features/feature_set.json"
    spec = read_json(spec_path)
    excluded = set(spec["excluded_feature_names"])
    keys = pd.read_parquet(data/"random_game/profile_keys.parquet").sort_values("profile_index").reset_index(drop=True)
    raw_values = np.load(data/"random_game/raw_profiles.npy",allow_pickle=False)
    source = pd.read_parquet(raw/"profiles/profiles.parquet")
    source = source.merge(keys[KEYS],on=KEYS,how="inner",validate="one_to_one")
    clean_zero = clean_profiles(source,candidates,metadata,minimum_minutes=0.)
    clean_thirty = clean_profiles(source,candidates,metadata,minimum_minutes=30.)
    numeric = source[selected_source].apply(pd.to_numeric,errors="coerce").to_numpy(float)
    zero = clean_zero[selected_source].to_numpy(float)
    thirty = clean_thirty[selected_source].to_numpy(float)
    low_mask = np.isfinite(zero)&~np.isfinite(thirty)
    invalid_mask = np.isfinite(numeric)&~np.isfinite(zero)
    feature_source = {name:j for j,name in enumerate(selected_source)}
    features=[]
    for j,name in enumerate(names):
        observed = raw_values[np.isfinite(raw_values[:,j]),j]
        before = source[name].to_numpy(float) if name in selected_source else None
        row = dict(feature=name,family=metadata.get(name,{}).get("family","derived"),
            kind=metadata.get(name,{}).get("kind","derived"),unit=metadata.get(name,{}).get("unit"),
            previous_flagged_55=name in excluded,
            all_requested_profiles=len(keys),raw_missing_fraction=float(np.isnan(raw_values[:,j]).mean()),
            observed_distinct=int(len(np.unique(observed))),observed_zero_fraction=float(np.mean(observed==0)) if len(observed) else None,
            min_observed=float(observed.min()) if len(observed) else None,
            max_observed=float(observed.max()) if len(observed) else None)
        if before is not None:
            k=feature_source[name]
            row.update(present_profiles=len(source),present_raw_missing_fraction=float(np.isnan(numeric[:,k]).mean()),
                present_cleaned_missing_fraction=float(np.isnan(thirty[:,k]).mean()),
                observations_masked_by_low_30_minutes=int(low_mask[:,k].sum()),
                observations_masked_by_other_cleaning=int(invalid_mask[:,k].sum()))
        features.append(row)
    feature_by_name={row["feature"]:row for row in features}
    prepared=[]
    partition_features=[]
    for policy in POLICIES:
        np.testing.assert_array_equal(raw_values,np.load(data/policy/"raw_profiles.npy",allow_pickle=False))
        for seed in SEEDS:
            directory=data/policy/f"seed_{seed}"
            state=read_json(directory/"preprocessing.json")
            z=np.load(directory/"profiles.npy",allow_pickle=False)
            tr=np.array(state["training_profile_indices"],np.int64)
            training=z[tr]
            std=training.std(axis=0,dtype=np.float64)
            valid=std>1e-10
            c=np.corrcoef(training[:,valid].astype(float),rowvar=False)
            indices=np.flatnonzero(valid)
            left,right=np.where(np.triu(np.abs(c)>=.995,k=1))
            correlated=[dict(first=names[indices[i]],second=names[indices[j]],correlation=float(c[i,j]))
                        for i,j in zip(left,right)]
            correlated.sort(key=lambda row:-abs(row["correlation"]))
            dup=duplicates(training,names)
            missing_index=names.index("season_stats_missing_fraction")
            for j,name in enumerate(names):
                row=feature_by_name[name]
                if policy=="random_game" and seed==42:
                    row.update(reference_training_profile_missing_fraction=float(np.isnan(raw_values[tr,j]).mean()),
                        reference_training_normalized_mean=float(training[:,j].mean(dtype=np.float64)),
                        reference_training_normalized_std=float(std[j]),
                        reference_training_normalized_max_abs=float(np.max(np.abs(training[:,j]))),
                        reference_training_clipping_lower=state["clipping_bounds"].get(name,[None,None])[0],
                        reference_training_clipping_upper=state["clipping_bounds"].get(name,[None,None])[1],
                        reference_training_constant=name in state["constant_features"])
            partitions=[]
            for split in ("train","dev","test"):
                with np.load(directory/f"{split}.npz",allow_pickle=False) as archive:
                    profiles=np.concatenate([archive["home_indices"].ravel(),archive["away_indices"].ravel()])
                    examples=len(archive["target"])
                counts=np.bincount(profiles,minlength=len(keys))
                present=keys.has_season_profile.to_numpy(bool)
                slot_missing=(counts[:,None]*np.isnan(raw_values)).sum(axis=0)/len(profiles)
                item=dict(policy=policy,seed=seed,partition=split,stints=examples,player_slots=len(profiles),
                    missing_prior_profile_slot_fraction=float(counts[~present].sum()/len(profiles)),
                    all_selected_feature_missing_slot_fraction=float(np.average(np.isnan(raw_values).mean(axis=1),weights=counts)),
                    normalized_all_finite=bool(np.isfinite(z[np.unique(profiles)]).all()),
                    normalized_max_abs=float(np.max(np.abs(z[np.unique(profiles)]))))
                partitions.append(item)
                partition_features.extend(dict(policy=policy,seed=seed,partition=split,feature=name,
                    missing_player_slot_fraction=float(slot_missing[j])) for j,name in enumerate(names))
            prepared.append(dict(policy=policy,seed=seed,training_unique_profiles=len(tr),
                training_exact_unique_normalized_rows=int(len(np.unique(training,axis=0))),
                all_missing_features=state["all_missing_features"],constant_features=state["constant_features"],
                clip_percentiles=state["clip_percentiles"],fixed_ranges=state["fixed_ranges"],binary_features=state["binary_features"],
                training_max_abs=float(np.abs(training).max()),training_abs_99_percentile=float(np.quantile(np.abs(training),.99)),
                training_nonconstant_std_min=float(std[valid].min()),training_nonconstant_std_max=float(std[valid].max()),
                missing_fraction_clipping=state["clipping_bounds"][names[missing_index]],
                missing_fraction_normalized_distinct=int(len(np.unique(training[:,missing_index]))),
                exact_duplicate_column_groups=dup,absolute_correlation_at_least_995_pairs=len(correlated),
                top_correlated_pairs=correlated[:40],partitions=partitions))
    families=Counter(row["family"] for row in features)
    kinds=Counter(row["kind"] for row in features)
    flagged_reasons=Counter(reason for name in excluded for reason in spec["exclusion_reasons"][name])
    latent,correlations=latent_axis_correlations(data,names,metadata)
    for row in features:
        if row["feature"] in excluded: row["previous_flag_reasons"]=";".join(spec["exclusion_reasons"][row["feature"]])
    summary=dict(status="complete",protocol="Read-only feature/preprocessing audit. No models fitted; no labels or predictions evaluated. Test feature/membership integrity and coverage only.",
        feature_count=len(names),source_candidates=len(candidates),feature_families=dict(families),feature_kinds=dict(kinds),
        requested_profiles=len(keys),available_prior_profiles=len(source),missing_prior_profiles=int((~keys.has_season_profile).sum()),
        missing_prior_profile_key_fraction=float((~keys.has_season_profile).mean()),
        available_profile_raw_missing_fraction=float(np.isnan(numeric).mean()),
        available_profile_validated_missing_fraction_without_30_minute_mask=float(np.isnan(zero).mean()),
        available_profile_cleaned_missing_fraction=float(np.isnan(thirty).mean()),
        feature_values_masked_by_low_30_minutes=int(low_mask.sum()),feature_values_masked_by_other_validation=int(invalid_mask.sum()),
        previous_flagged_feature_count=len(set(names)&excluded),previous_flag_reasons=dict(flagged_reasons),
        previous_flagged_feature_names=sorted(set(names)&excluded),
        exact_raw_duplicate_column_groups=duplicates(raw_values,names),prepared=prepared,latent_axes=latent,
        source_sha256={str(path.resolve()):digest(path) for path in [raw/"profiles/profiles.parquet",raw/"profiles/feature_manifest.json",Path(root_summary["plan_path"]),data/"summary.json",spec_path]})
    write_json(output/"features.json",summary)
    pd.DataFrame(features).to_csv(output/"features.csv",index=False)
    pd.DataFrame(partition_features).to_csv(output/"feature_missing_by_partition.csv",index=False)
    pd.DataFrame(correlations).to_csv(output/"latent_axis_correlations.csv",index=False)
    write_json(output/"latent_axis_correlations.json",dict(scope="Unique training-present player profiles only; frozen continuous encoder; no outcome labels",records=latent))
    top=sorted(features,key=lambda row:row["raw_missing_fraction"],reverse=True)
    lines=["# Collected-feature audit", "", "This audit preserves the complete current 507-feature input and all prepared/model artifacts. It evaluates feature coverage and preprocessing only; it does not fit models or evaluate test outcomes.", "",
        f"The current cohort requests **{len(keys):,} prior-season player profiles**; **{len(source):,} are available** and **{len(keys)-len(source):,} are missing**. Missing profiles remain included with the presence flag and training imputation.", "",
        "## Feature checks", "", "- Every prepared value is finite. No retained feature is wholly missing in training. The four binary indicators retain 0/1 variation.",
        "- Exactly one column is constant in every training partition: `shotloc_SHOT_BACKCOURT_FG_PCT`. The 3rd/97th percentile clipping turns its rare variation into zero. This is an uninformative column, not evidence that the other 506 inputs are zero.",
        "- `season_stats_missing_fraction` retains variation and clipping bounds [0, 1]. It is not accidentally collapsed by normalization.",
        "- Scaling is well behaved: training absolute 99th-percentile magnitudes are approximately 3, and maxima are below 6. Large raw units do not reach the model unscaled.",
        f"- All **{len(excluded)} columns** previously flagged by the frozen feature-reliability audit are still present in the requested 507-feature experiment. Many are sparse or unstable rare-event percentages; the full seven-plus-dribbles family was previously flagged. That is a credible feature-quality concern, not proof that these columns cause inactive neurons.", "",
        "## Missingness and cleanup", "",
        f"Among available profiles, raw source cells are **{100*np.isnan(numeric).mean():.2f}%** missing. Validation without the 30-minute threshold leaves **{100*np.isnan(zero).mean():.2f}%** missing; adding the exposure threshold leaves **{100*np.isnan(thirty).mean():.2f}%** missing. The 30-minute rule masks **{int(low_mask.sum()):,}** selected values; other validity checks mask **{int(invalid_mask.sum()):,}** additional finite raw values.", "",
        "The much larger missingness measured across all requested profile keys largely comes from players without a prior-season profile. Cell missingness over unique profiles and player-appearance-weighted missingness answer different questions.", "",
        "| Feature | Missing across requested keys | Missing among present profiles after cleanup | Previously flagged |", "| --- | ---: | ---: | --- |"]
    for row in top[:15]:
        lines.append(f"| `{row['feature']}` | {100*row['raw_missing_fraction']:.2f}% | {100*row.get('present_cleaned_missing_fraction',0):.2f}% | {'yes' if row['previous_flagged_55'] else 'no'} |")
    lines += ["", "## Prepared datasets", "", "| Policy | Seed | Training keys | Exact unique normalized vectors | Constant columns | Exact duplicate-column groups | Pairs with absolute correlation ≥ 0.995 | Max absolute input |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in prepared:
        lines.append(f"| {row['policy']} | {row['seed']} | {row['training_unique_profiles']} | {row['training_exact_unique_normalized_rows']} | {len(row['constant_features'])} | {len(row['exact_duplicate_column_groups'])} | {row['absolute_correlation_at_least_995_pairs']} | {row['training_max_abs']:.3f} |")
    lines += ["", "Exact duplicates and correlations are feature redundancy, not automatically invalid data. With all-prior-profile absence, many different player IDs legitimately map to the same imputed input vector.", "",
        "| Policy | Seed | Partition | Missing prior-profile player appearances | Missing selected-feature cells, appearance-weighted |", "| --- | ---: | --- | ---: | ---: |"]
    for row in prepared:
        for part in row["partitions"]:
            lines.append(f"| {part['policy']} | {part['seed']} | {part['partition']} | {100*part['missing_prior_profile_slot_fraction']:.2f}% | {100*part['all_selected_feature_missing_slot_fraction']:.2f}% |")
    lines += ["", "## Feature families", "", "| Family | Columns |", "| --- | ---: |"]
    lines.extend(f"| {family} | {count} |" for family,count in sorted(families.items()))
    lines += ["", "## What the learned axis tracks", "", "PCA scores use only unique training-present profiles passed through the frozen continuous encoder. The arbitrary sign is oriented toward higher `base_pg_PTS`. These are input-feature associations, not causal effects or a validation of player quality. The table selects one feature per distinct family and metric to avoid repeated age/game-count copies crowding the ranking.", "",
        "| Batch | Policy | Seed | Five strongest correlations from distinct families/metrics | Age | Games played | Minutes/game | Presence flag |", "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    for row in latent:
        top_text="; ".join(f"`{item['feature']}` {item['correlation']:+.3f}" for item in row["top_distinct_family_and_metric"][:5])
        pre=row["prespecified"]
        lines.append(f"| {row['batch']} | {row['policy']} | {row['seed']} | {top_text} | {pre['base_pg_AGE']:+.3f} | {pre['base_pg_GP']:+.3f} | {pre['base_pg_MIN']:+.3f} | {pre['has_season_profile']:+.3f} |")
    lines += ["", "[Full latent-axis correlations](latent_axis_correlations.csv) · [Per-fit PCA and selected associations](latent_axis_correlations.json)", "",
        "## Implications", "", "These data checks do not support a blanket explanation that missing or badly scaled inputs made the encoder one-dimensional. The inputs retain hundreds of nonconstant columns. They do expose redundancy, a useless clipped column, missing prior-season players, and the reintroduction of 55 previously flagged features. A controlled 452-versus-507 comparison on the same partitions can test whether the flagged columns hurt prediction. Removing only constant/duplicate features is a separate narrower control. Neither change should be assumed to cure ReLU death without a controlled regularization/activation experiment.", "",
        "[Per-feature audit](features.csv) · [Feature missingness by partition](feature_missing_by_partition.csv) · [Full diagnostics and provenance](features.json)", ""]
    (output/"features.md").write_text("\n".join(lines))
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=DATA)
    parser.add_argument("--output-dir",type=Path,default=OUTPUT)
    args=parser.parse_args()
    result=run(args.data_dir,args.output_dir)
    print({key:result[key] for key in ("status","feature_count","requested_profiles","available_prior_profiles","previous_flagged_feature_count")})


if __name__=="__main__":
    main()

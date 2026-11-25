"""Filter existing whole-game partitions; refit preprocessing on retained train."""
from __future__ import annotations

import argparse
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from project.data_pipeline.features import fit_preprocessor,transform
from experiments.stints_unfiltered_bce import train as base


HERE=Path(__file__).resolve().parent
PARENT=HERE.parent/"stints_game_split_vq32/data"
DATA=HERE/"data"
POLICIES=("random_game","chronological_game")
SEEDS=(42,43,44)
SPLITS=("train","dev","test")


def filter_partition(partition,durations):
    mask=np.asarray(durations)[partition["row_indices"]]>20.
    return {name:values[mask] for name,values in partition.items()},np.flatnonzero(mask)


def training_preprocessing(raw_profiles,partitions,parent_state):
    training=np.unique(np.concatenate([partitions["train"][name].ravel() for name in ("home_indices","away_indices")]))
    state=fit_preprocessor(raw_profiles[training],parent_state["feature_names"],parent_state["binary_features"],clip_percentiles=(3.,97.))
    state["training_profile_indices"]=training.tolist()
    return transform(raw_profiles,state),state


def counts(audit,part):
    rows=audit.iloc[part["row_indices"]]
    return dict(examples=len(rows),games=int(rows.game_id.nunique()),
        date_min=str(pd.to_datetime(rows.game_date).min().date()),date_max=str(pd.to_datetime(rows.game_date).max().date()),
        wins=int((part["target"]==1).sum()),ties=int((part["target"]==.5).sum()),losses=int((part["target"]==0).sum()),
        minimum_duration_seconds=float(rows.duration_seconds.min()),maximum_duration_seconds=float(rows.duration_seconds.max()))


def prepare(output_dir=DATA,parent_dir=PARENT,*,seeds=SEEDS):
    output,parent=Path(output_dir).resolve(),Path(parent_dir).resolve()
    if output.exists():raise ValueError("Preserve completed datasets; choose a fresh output directory")
    if output==parent or output.is_relative_to(parent) or parent.is_relative_to(output):raise ValueError("Keep filtered data separate from its parent")
    provenance={}
    summary=dict(status="complete",parent_dir=str(parent),duration_policy="duration_seconds > 20",cutoff_seconds=20.,
        cutoff_inclusive=False,split_membership_and_relative_order_preserved=True,
        preprocessing_fit="unique profiles referenced by retained training stints only",policies={})
    output.parent.mkdir(parents=True,exist_ok=True)
    reference=None
    with tempfile.TemporaryDirectory(prefix=".gt20-",dir=output.parent) as temporary:
        staging=Path(temporary)/"dataset"
        staging.mkdir()
        for policy in POLICIES:
            source=parent/policy
            audit=pd.read_parquet(source/"stints_audit.parquet").sort_values("row_index").reset_index(drop=True)
            if not np.array_equal(audit.row_index,np.arange(len(audit))):raise ValueError("Require original contiguous audit row IDs")
            durations=audit.duration_seconds.to_numpy(float)
            if not np.isfinite(durations).all() or (durations<0).any():raise ValueError("Invalid source durations")
            eligible=durations>20.
            if reference is None:reference=audit.copy()
            else:pd.testing.assert_frame_equal(audit,reference)
            directory=staging/policy
            directory.mkdir()
            for name in ("stints_audit.parquet","profile_keys.parquet","raw_profiles.npy"):
                path=source/name
                provenance[str(path)]=base.digest(path)
                if name=="raw_profiles.npy":
                    raw=np.load(path,allow_pickle=False)
                    np.save(directory/name,raw,allow_pickle=False)
                else:
                    frame=audit.copy() if name=="stints_audit.parquet" else pd.read_parquet(path)
                    if name=="stints_audit.parquet":frame["eligible_gt20"]=eligible
                    frame.to_parquet(directory/name,index=False)
            policy_summary=dict(source_stints=len(audit),retained_stints=int(eligible.sum()),
                excluded_under20=int((durations<20).sum()),excluded_exact20=int((durations==20).sum()),
                seasons=sorted(audit.season.astype(str).unique().tolist()),seeds={})
            for seed in seeds:
                original=source/f"seed_{seed}"
                prepared=directory/f"seed_{seed}"
                prepared.mkdir()
                parent_state=base.read_json(original/"preprocessing.json")
                manifest=base.read_json(original/"feature_manifest.json")
                partitions,positions,originals={},{},{}
                for split in SPLITS:
                    originals[split]=base.load_partition(original,split,len(raw))
                    partitions[split],positions[split]=filter_partition(originals[split],durations)
                    if not len(partitions[split]["target"]):raise ValueError("Filtering produced an empty partition")
                normalized,state=training_preprocessing(raw,partitions,parent_state)
                np.save(prepared/"profiles.npy",normalized,allow_pickle=False)
                base.write_json(prepared/"preprocessing.json",state)
                base.write_json(prepared/"feature_manifest.json",manifest|dict(duration_policy="duration_seconds > 20",cutoff_inclusive=False))
                assignments=[]
                split_counts={}
                for split,part in partitions.items():
                    np.savez_compressed(prepared/f"{split}.npz",**part)
                    selected=audit.iloc[part["row_indices"]].copy()
                    selected["split"]=split
                    selected["array_index"]=np.arange(len(selected),dtype=np.int64)
                    selected["parent_array_index"]=positions[split]
                    assignments.append(selected)
                    split_counts[split]=counts(audit,part)
                pd.concat(assignments).sort_values("row_index").to_parquet(prepared/"split_assignments.parquet",index=False)
                record=dict(source_stints=len(audit),retained_stints=int(eligible.sum()),excluded_stints=int((~eligible).sum()),
                    duration_policy="duration_seconds > 20",cutoff_inclusive=False,policy=policy,seed=seed,
                    counts=split_counts,training_unique_profiles=len(state["training_profile_indices"]),
                    parent_dir=str(original),parent_sha256=base.provenance(original,include_test=True))
                base.write_json(prepared/"summary.json",record)
                policy_summary["seeds"][str(seed)]=record
                for name in ("profiles.npy","preprocessing.json","feature_manifest.json","train.npz","dev.npz","test.npz"):
                    provenance[str(original/name)]=base.digest(original/name)
            summary["policies"][policy]=policy_summary
        summary["source_sha256"]=provenance
        summary["source_stints"]=len(reference)
        summary["retained_stints"]=int((reference.duration_seconds>20).sum())
        summary["source_games"]=int(reference.game_id.nunique())
        summary["seasons"]=sorted(reference.season.astype(str).unique().tolist())
        if any(base.digest(Path(path))!=expected for path,expected in provenance.items()):raise ValueError("Parent sources changed during preparation")
        base.write_json(staging/"summary.json",summary)
        staging.rename(output)
    return verify(output,seeds=seeds)


def verify(data_dir=DATA,*,seeds=SEEDS):
    root=Path(data_dir).resolve()
    summary=base.read_json(root/"summary.json")
    parent=Path(summary["parent_dir"])
    for path,expected in summary["source_sha256"].items():
        if base.digest(Path(path))!=expected:raise ValueError("A filtered-data parent changed")
    files={str(root/"summary.json"):base.digest(root/"summary.json")}
    result={}
    for policy in POLICIES:
        audit=pd.read_parquet(root/policy/"stints_audit.parquet")
        original_audit=pd.read_parquet(parent/policy/"stints_audit.parquet")
        pd.testing.assert_frame_equal(audit[original_audit.columns],original_audit)
        raw=np.load(root/policy/"raw_profiles.npy",allow_pickle=False)
        np.testing.assert_array_equal(raw,np.load(parent/policy/"raw_profiles.npy",allow_pickle=False))
        duration=audit.duration_seconds.to_numpy()
        retained=np.flatnonzero(duration>20.)
        np.testing.assert_array_equal(audit.eligible_gt20,duration>20.)
        per_seed={}
        for seed in seeds:
            directory=root/policy/f"seed_{seed}"
            values,manifest,state=base.load_profiles(directory)
            if manifest.get("feature_timing")!="previous_season_regular_season":raise ValueError("Feature timing changed")
            parts={name:base.load_partition(directory,name,len(raw)) for name in SPLITS}
            np.testing.assert_array_equal(np.sort(np.concatenate([part["row_indices"] for part in parts.values()])),retained)
            assignment=pd.read_parquet(directory/"split_assignments.parquet").set_index("row_index")
            game_sets={}
            for split,part in parts.items():
                parent_part=base.load_partition(parent/policy/f"seed_{seed}",split,len(raw))
                expected,positions=filter_partition(parent_part,duration)
                for key in part:np.testing.assert_array_equal(part[key],expected[key])
                selected=audit.iloc[part["row_indices"]]
                if not selected.duration_seconds.gt(20).all():raise ValueError("The strict cutoff was not applied")
                expected_target=np.where(selected.home_points>selected.away_points,1.,np.where(selected.home_points<selected.away_points,0.,.5)).astype(np.float32)
                np.testing.assert_array_equal(part["target"],expected_target)
                current=assignment.loc[part["row_indices"]]
                np.testing.assert_array_equal(current.parent_array_index,positions)
                np.testing.assert_array_equal(current.array_index,np.arange(len(positions)))
                if not current.split.eq(split).all():raise ValueError("Assignments changed membership")
                game_sets[split]=set(selected.game_id)
            if any(game_sets[a]&game_sets[b] for a,b in (("train","dev"),("train","test"),("dev","test"))):raise ValueError("Games cross partitions")
            if policy=="chronological_game":
                for a,b in (("train","dev"),("dev","test")):
                    if audit.iloc[parts[a]["row_indices"]].game_date.max()>=audit.iloc[parts[b]["row_indices"]].game_date.min():raise ValueError("Chronological boundaries changed")
            parent_state=base.read_json(parent/policy/f"seed_{seed}/preprocessing.json")
            rebuilt,expected_state=training_preprocessing(raw,parts,parent_state)
            if state!=expected_state:raise ValueError("Preprocessing was not fitted on retained training profiles")
            np.testing.assert_array_equal(values,rebuilt)
            per_seed[str(seed)]={split:counts(audit,part) for split,part in parts.items()}
            declared=base.read_json(directory/"summary.json")
            if per_seed[str(seed)]!=declared["counts"]:raise ValueError("Declared filtered cohort counts differ")
            for name in ("profiles.npy","preprocessing.json","feature_manifest.json","train.npz","dev.npz","test.npz","summary.json","split_assignments.parquet"):
                files[str(directory/name)]=base.digest(directory/name)
        result[policy]=per_seed
        for name in ("stints_audit.parquet","raw_profiles.npy","profile_keys.parquet"):
            files[str(root/policy/name)]=base.digest(root/policy/name)
    report=dict(status="passed",source_stints=summary["source_stints"],retained_stints=summary["retained_stints"],
        seasons=summary["seasons"],duration_policy="duration_seconds > 20",policies=result,files_sha256=files,test_performance_evaluated=False)
    base.write_json(root/"verification.json",report)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=DATA)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    result=verify(args.output_dir) if args.verify else prepare(args.output_dir)
    print({key:value for key,value in result.items() if key not in {"files_sha256","policies"}})

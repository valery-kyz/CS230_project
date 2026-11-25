"""Measure frozen encoder geometry on training-present player profiles only."""
from __future__ import annotations

import argparse
from collections import defaultdict
import math
from pathlib import Path

import numpy as np
import torch

from experiments.stints_unfiltered_bce import train as base
from .model import model_class


HERE=Path(__file__).resolve().parent
OUTPUT=HERE/"outputs/feature_comparison"
FAMILIES=("nonlinear_additive","interaction_mlp")


def require(condition,message):
    if not condition:raise ValueError(message)


def geometry(values):
    """Centered PCA on distinct training keys, not repeated stint appearances."""
    x=np.asarray(values,np.float64)
    require(x.ndim==2 and len(x)>1 and x.shape[1]>0 and np.isfinite(x).all(),"Require finite profile states")
    centered=x-x.mean(0)
    singular=np.linalg.svd(centered,compute_uv=False)
    energy=np.square(singular)
    total=float(energy.sum())
    if total:
        probabilities=energy/total
        positive=probabilities[probabilities>0]
        first=float(probabilities[0])
        rank=float(np.exp(-(positive*np.log(positive)).sum()))
        stable_rank=float(total/energy[0])
    else:
        first,rank,stable_rank=None,0.,0.
    sd=x.std(0)
    return dict(profiles=len(x),width=x.shape[1],first_pc_variance_fraction=first,
        effective_rank=rank,stable_rank=stable_rank,dead_units=int((x==0).all(0).sum()),
        always_positive_units=int((x>0).all(0).sum()),
        exact_constant_units=int((x==x[0]).all(0).sum()),
        nonconstant_units=int((sd>0).sum()),standard_deviations=sd.tolist(),
        state_variance_trace=float(np.square(sd).sum()))


def verify_lock(root):
    path=root/"frozen_models.json"
    require(path.exists(),"Finish and freeze the complete experiment before this audit")
    lock=base.read_json(path)
    require(lock.get("all_models_frozen_before_test") is True,"Missing global freeze declaration")
    for field in ("files_sha256","code_sha256"):
        for name,checksum in lock[field].items():
            require(base.digest(Path(name))==checksum,"A frozen experiment artifact changed: "+name)
    return base.digest(path)


def run(run_root=OUTPUT):
    root=Path(run_root).resolve()
    lock_sha=verify_lock(root)
    matrix=base.read_json(root/"matrix.json")
    data=Path(matrix["data_dir"])
    selection=base.read_json(matrix["selection_manifest"])
    original=selection["original_feature_names"]
    require(base.digest(Path(matrix["selection_manifest"]))==matrix["selection_manifest_sha256"],"Selection manifest changed")
    torch.set_num_threads(2)
    cache={}
    records=[]
    for policy in matrix["policies"]:
        for count in matrix["counts"]:
            names=selection["feature_sets"][str(count)]
            indices=[original.index(name) for name in names]
            for family in FAMILIES:
                for seed in matrix["seeds"]:
                    output=root/policy/f"features_{count}"/family/f"seed_{seed}"
                    checkpoint=output/"best.pt"
                    require(checkpoint.exists(),"Missing neural checkpoint: "+str(checkpoint))
                    before=base.digest(checkpoint)
                    saved=torch.load(checkpoint,weights_only=True,map_location="cpu")
                    config=base.read_json(output/"config.json")
                    measured=base.read_json(output/"metrics.json")
                    require(config["selected_feature_names"]==names and config["feature_count"]==count,"Checkpoint feature set differs")
                    key=(policy,seed)
                    if key not in cache:
                        directory=data/policy/f"seed_{seed}"
                        profiles,manifest,preprocessing=base.load_profiles(directory)
                        require(manifest["feature_names"]==original,"Parent feature ordering differs")
                        # Read training IDs only. No dev or test arrays enter PCA.
                        with np.load(directory/"train.npz",allow_pickle=False) as archive:
                            training=np.unique(np.concatenate([archive[name].ravel() for name in ("home_indices","away_indices")]))
                        np.testing.assert_array_equal(training,preprocessing["training_profile_indices"])
                        present=profiles[training,original.index("has_season_profile")]>0
                        cache[key]=(profiles[training],present,training)
                    profiles,present,training=cache[key]
                    selected=np.ascontiguousarray(profiles[:,indices])
                    model=model_class(family)(**saved["model_config"])
                    model.load_state_dict(saved["state_dict"])
                    model.eval()
                    with torch.inference_mode():
                        hidden=model.encoder[:2](torch.from_numpy(selected))
                        encoded=model.encoder[2:](hidden)
                    hidden,encoded=hidden.numpy(),encoded.numpy()
                    row=dict(policy=policy,feature_count=count,model_family=family,seed=seed,
                        selected_epoch=saved["epoch"],last_epoch=measured["last_epoch"],
                        training_profile_keys=len(training),available_prior_profile_keys=int(present.sum()),
                        checkpoint_sha256=before,hidden=geometry(hidden),output=geometry(encoded),
                        hidden_available_profiles_only=geometry(hidden[present]),
                        output_available_profiles_only=geometry(encoded[present]))
                    require(base.digest(checkpoint)==before,"Audit changed a checkpoint")
                    records.append(row)
    groups=defaultdict(list)
    for row in records:groups[(row["policy"],row["feature_count"],row["model_family"])].append(row)
    grouped=[]
    for (policy,count,family),rows in groups.items():
        group=dict(policy=policy,feature_count=count,model_family=family,seeds=[row["seed"] for row in rows],
                   selected_epochs=[row["selected_epoch"] for row in rows])
        for layer in ("hidden","output","hidden_available_profiles_only","output_available_profiles_only"):
            group[layer]={}
            for field in ("first_pc_variance_fraction","effective_rank","dead_units","nonconstant_units","always_positive_units"):
                values=[row[layer][field] for row in rows if row[layer][field] is not None]
                group[layer][field+"_mean"]=float(np.mean(values)) if values else None
                group[layer][field+"_min"]=float(np.min(values)) if values else None
                group[layer][field+"_max"]=float(np.max(values)) if values else None
        grouped.append(group)
    require(verify_lock(root)==lock_sha,"Global freeze changed during this audit")
    result=dict(protocol="Frozen selected neural encoders; centered PCA of unique season/phase/player keys referenced by TRAIN only. No model fitting, outcome labels, dev/test inference, or feature selection.",
        training_profile_scope="Each training-present player-profile key once, not repeated lineup appearances; absent prior profiles retain their imputed rows. Available-prior-only geometry is also provided.",
        frozen_models_sha256=lock_sha,selection_manifest_sha256=matrix["selection_manifest_sha256"],
        test_arrays_opened=False,dev_arrays_opened=False,checkpoints_modified=False,records=records,groups=grouped)
    base.write_json(root/"representation_diagnostics.json",result)
    lines=["# Encoder geometry after curated feature selection","",
        "This read-only audit evaluates frozen, dev-selected neural checkpoints using **training-profile inputs only**. It does not fit a model, choose features, or inspect dev/test outcomes. All original frozen hashes are verified before and after the audit.","",
        "Each training-present season/phase/player key appears once. Repeated stint appearances do not weight PCA. Missing prior-season profiles remain imputed rows; an available-prior-only analysis is included to distinguish missing-profile clustering from compression among observed players.","",
        "Effective rank is the exponential entropy of centered PCA variance fractions. One dominant direction gives effective rank near one. Dead ReLU units are exactly zero for every profile in the stated scope. These geometric summaries do not establish predictive quality or causal synergy; **dev/test performance remains the model criterion**.","",
        "## Mean geometry across initialization seeds","",
        "| Split | Features | Model | Hidden 64D first-PC variance | Hidden effective rank | Hidden inactive | Output 32D first-PC variance | Output effective rank | Output inactive | Selected epochs |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for group in grouped:
        h,o=group["hidden"],group["output"]
        pct=lambda value:"constant" if value is None else f"{100*value:.3f}%"
        lines.append(f"| {group['policy']} | {group['feature_count']} | {group['model_family']} | {pct(h['first_pc_variance_fraction_mean'])} | {h['effective_rank_mean']:.3f} | {h['dead_units_mean']:.2f} | {pct(o['first_pc_variance_fraction_mean'])} | {o['effective_rank_mean']:.3f} | {o['dead_units_mean']:.2f} | {group['selected_epochs']} |")
    lines += ["","## Available prior profiles only","",
        "| Split | Features | Model | Output first-PC variance | Output effective rank | Output inactive |","| --- | ---: | --- | ---: | ---: | ---: |"]
    for group in grouped:
        o=group["output_available_profiles_only"]
        lines.append(f"| {group['policy']} | {group['feature_count']} | {group['model_family']} | {pct(o['first_pc_variance_fraction_mean'])} | {o['effective_rank_mean']:.3f} | {o['dead_units_mean']:.2f} |")
    lines += ["","Feature counts have different input widths but retain the same 64→32 encoder architecture and matrix L2. A low-dimensional representation can still overfit, and more active dimensions can preserve noise. These diagnostics describe the selected representations; they do not replace the additive-baseline comparison.","",
        "[Per-fit measurements and checkpoint hashes](representation_diagnostics.json) · [Primary comparison](RESULTS.md)",""]
    (root/"representation_diagnostics.md").write_text("\n".join(lines))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root",type=Path,default=OUTPUT)
    args=parser.parse_args()
    result=run(args.run_root)
    print(dict(neural_fits=len(result["records"]),groups=len(result["groups"]),test_arrays_opened=False,checkpoints_modified=False))


if __name__=="__main__":main()

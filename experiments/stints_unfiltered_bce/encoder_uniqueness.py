"""Count exact and rounded stint identities after player layers, before pooling.

All five transformed player vectors are retained on each side. Outcomes and
model predictions are not needed; this is a descriptive frozen-checkpoint audit.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .input_conflicts import identity_groups
from .network import StintMLP
from .train import ROOT, digest, load_profiles, provenance, read_json, write_json


SPLITS = ("train","dev","test")
STAGES = ("input_507","linear_64","relu_64","linear_32","relu_32")


def load_lineups(directory,profile_count):
    """Read lineup membership and source identities, never the target arrays."""
    parts = []
    for code,name in enumerate(SPLITS):
        with np.load(Path(directory)/f"{name}.npz",allow_pickle=False) as archive:
            if set(archive.files) != {"home_indices","away_indices","row_indices","target"}:
                raise ValueError("Unexpected stint archive fields")
            part = {key:archive[key] for key in ("home_indices","away_indices","row_indices")}
        rows = part["row_indices"]
        if (rows.ndim != 1 or not len(rows) or rows.dtype != np.int64
                or np.any(rows<0) or len(np.unique(rows)) != len(rows)):
            raise ValueError("Invalid source stint identities")
        for side in ("home_indices","away_indices"):
            indices = part[side]
            if (indices.dtype != np.int64 or indices.shape != (len(rows),5)
                    or np.any(indices<0) or np.any(indices>=profile_count)):
                raise ValueError("Require five valid player-profile indices on each side")
        parts.append(part | dict(split_codes=np.full(len(rows),code,np.int8)))
    arrays = {key:np.concatenate([part[key] for part in parts]) for key in parts[0]}
    if not np.array_equal(np.sort(arrays["row_indices"]),np.arange(len(arrays["row_indices"]))):
        raise ValueError("Require every original source stint exactly once")
    return arrays


def encoded_stages(model,profiles):
    """Apply only encoder layers, computing every distinct input profile once."""
    if (profiles.dtype != np.float32 or profiles.ndim != 2 or profiles.shape[1] != 507
            or not np.isfinite(profiles).all() or not len(profiles)):
        raise ValueError("Require finite float32 507-feature profiles")
    if model.config["encoder_hidden_dim"] != 64 or model.config["embedding_dim"] != 32:
        raise ValueError("Require the frozen 507→64→32 player encoder")
    model.eval()
    unique,aliases = np.unique(profiles,axis=0,return_inverse=True)
    result = dict(input_507=profiles)
    current = torch.from_numpy(unique)
    with torch.inference_mode():
        for name,layer in zip(STAGES[1:],model.encoder):
            current = layer(current)
            values = current.cpu().numpy()
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite player encoder output")
            result[name] = values[aliases].copy()
    return result


def count_stage(values,home,away,split_codes):
    keys,ids,unique_players = identity_groups(values,home,away)
    codes = np.asarray(split_codes)
    if codes.shape != ids.shape or not np.issubdtype(codes.dtype,np.integer) or not np.isin(codes,(0,1,2)).all():
        raise ValueError("Require aligned train/dev/test membership")
    train_ids = np.unique(ids[codes==0])
    per_split = {}
    for code,name in enumerate(SPLITS):
        current = ids[codes==code]
        per_split[name] = dict(examples=len(current),unique_stints=len(np.unique(current)),
            rows_seen_in_train=int(np.isin(current,train_ids).sum()))
    counts = np.bincount(ids,minlength=len(keys))
    return dict(unique_stints=len(keys),unique_player_vectors=unique_players,
        zero_player_vectors=int(np.all(values==0,axis=1).sum()),
        zero_activation_fraction=float(np.mean(values==0)),
        repeated_groups=int(np.sum(counts>1)),rows_in_repeated_groups=int(counts[counts>1].sum()),
        per_split=per_split)


def audit_seed(data_dir,model_root,selection,seed,decimals):
    directory = data_dir/f"seed_{seed}"
    checkpoint = model_root/selection["selected_configuration"]/f"seed_{seed}"/"best.pt"
    before = digest(checkpoint)
    if before != selection["checkpoint_sha256"][str(seed)]:
        raise ValueError("The selected frozen checkpoint changed")
    saved = torch.load(checkpoint,weights_only=True,map_location="cpu")
    profiles,manifest,state = load_profiles(directory)
    if (saved["input_sha256"] != provenance(directory) or saved["feature_names"] != manifest["feature_names"]
            or saved["preprocessing"] != state or saved.get("checkpoint_metric") != "dev_bce"):
        raise ValueError("Frozen checkpoint and prepared stint data differ")
    network = StintMLP(**saved["model_config"])
    network.load_state_dict(saved["state_dict"],strict=True)
    arrays = load_lineups(directory,len(profiles))
    home,away,codes = [arrays[key] for key in ("home_indices","away_indices","split_codes")]
    results,previous = {},None
    for name,values in encoded_stages(network,profiles).items():
        measured = count_stage(values,home,away,codes)
        if previous is not None and measured["unique_stints"] > previous:
            raise ValueError("A deterministic player layer split an existing exact input group")
        previous = measured["unique_stints"]
        measured["width"] = values.shape[1]
        measured["rounded"] = {str(precision):count_stage(np.round(values,decimals=precision),home,away,codes)
                               for precision in decimals}
        results[name] = measured
    if digest(checkpoint) != before:
        raise ValueError("Frozen checkpoint was modified")
    return dict(seed=seed,checkpoint=str(checkpoint),checkpoint_sha256=before,best_epoch=saved["epoch"],
        input_sha256=provenance(directory,include_test=True),examples=len(home),profile_rows=len(profiles),
        stages=results,source_rows_sha256=hashlib.sha256(arrays["row_indices"].tobytes()).hexdigest())


def report(output,results,decimals):
    lines = ["# Stint uniqueness through the player encoder, before pooling","",
        "The selected fixed-statistics-only model processes each player as **507 → Linear64 → ReLU → Linear32 → ReLU**. No learned player-ID inputs are included. The saved checkpoint is used in CPU float32 evaluation mode without retraining. Only encoder layers execute; team pooling and the scoring head never execute.","",
        "The audit retains the original **120,086 unfiltered stints**, matching the earlier 110,278-input audit. It does not substitute the later six-season ≥60-second cohort. Each stint remains two separate unordered multisets of **five individual player vectors**. Home and away remain distinct; swapping them does not merge identities. Equal actual vectors alias even if player-profile IDs differ. Each distinct normalized player profile is encoded once and reused.","",
        "## Exact float32 uniqueness","",
        "| Checkpoint seed | Epoch | Original 507D | After first ReLU, 5×64 per team | After second ReLU, 5×32 per team | Distinct inputs merged |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in results:
        stages = row["stages"]
        original = stages["input_507"]["unique_stints"]
        first,second = [stages[key]["unique_stints"] for key in ("relu_64","relu_32")]
        lines.append(f"| {row['seed']} | {row['best_epoch']} | {original:,} | {first:,} | {second:,} | {original-second:,} |")
    lines += ["","Lower dimensionality does not require exact collisions: a continuous 32D vector can still distinguish thousands of observed player profiles. Exact uniqueness alone does not measure similarity or model quality.","",
        "## Player vectors and activation sparsity","",
        "| Seed | Unique original profiles | Unique 64D vectors | All-zero 64D profiles | Unique 32D vectors | All-zero 32D profiles | Zero activations, 64D / 32D |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in results:
        raw,a,b = [row["stages"][key] for key in ("input_507","relu_64","relu_32")]
        lines.append(f"| {row['seed']} | {raw['unique_player_vectors']:,} | {a['unique_player_vectors']:,} | {a['zero_player_vectors']} | {b['unique_player_vectors']:,} | {b['zero_player_vectors']} | {a['zero_activation_fraction']:.2%} / {b['zero_activation_fraction']:.2%} |")
    lines += ["","## Rounding sensitivity, still before pooling","",
        "These are arbitrary per-coordinate rounding bins in each layer's **raw activation units**. Scaling differs across layers and checkpoints, so equal precision is not equal semantic similarity. Rounding is applied to each player vector before canonicalizing the two five-player sets. These counts do not define learned basketball archetypes or a distance-based neighborhood.","",
        "| Seed | Decimal places | 507D | First ReLU64 | Second ReLU32 |","| --- | ---: | ---: | ---: | ---: |"]
    for row in results:
        for precision in decimals:
            values = [row["stages"][key]["rounded"][str(precision)]["unique_stints"] for key in ("input_507","relu_64","relu_32")]
            lines.append(f"| {row['seed']} | {precision} | "+" | ".join(f"{value:,}" for value in values)+" |")
    lines += ["","This is a label-free descriptive audit. Train/dev/test lineup memberships are included only to count representations and overlaps. Outcome arrays are never loaded. No checkpoints, preprocessing, partitions, or labels are fitted or modified. Selection uses the previously frozen dev-selected configuration, not these uniqueness counts.","",
        "Reproduce from repository root:","","```bash",
        ".venv/bin/python -m experiments.stints_unfiltered_bce.encoder_uniqueness","```","",
        "[All stage metrics and source hashes](summary.json) · [Main counts](comparison.csv)",""]
    (output/"RESULTS.md").write_text("\n".join(lines))


def run_audit(data_dir=ROOT/"data",model_root=ROOT/"outputs",output_dir=ROOT/"outputs/encoder_uniqueness",*,
              seeds=(42,43,44),decimals=(3,2,1)):
    data_dir,model_root,output = [Path(path).resolve() for path in (data_dir,model_root,output_dir)]
    if (output == data_dir or output.is_relative_to(data_dir) or data_dir.is_relative_to(output)
            or output == model_root or model_root.is_relative_to(output)):
        raise ValueError("Keep the audit separate from prepared data and model ancestors")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a fresh audit output directory")
    if (not seeds or len(seeds) != len(set(seeds)) or not decimals or len(decimals) != len(set(decimals))
            or any(isinstance(value,bool) or not isinstance(value,int) or value < 0 for value in (*seeds,*decimals))):
        raise ValueError("Require distinct nonnegative seeds and decimal precisions")
    torch.set_num_threads(2)
    selection = read_json(model_root/"selection.json")
    results = []
    for seed in seeds:
        row = audit_seed(data_dir,model_root,selection,seed,decimals)
        results.append(row)
        print(f"seed={seed}: "+" → ".join(f"{row['stages'][key]['unique_stints']:,}" for key in (
            "input_507","relu_64","relu_32")),flush=True)
    output.mkdir(parents=True,exist_ok=True)
    write_json(output/"summary.json",dict(scope="individual player vectors before team pooling",labels_loaded=False,
        source_rows_filtered=False,selection_file=str(model_root/"selection.json"),
        selection_sha256=digest(model_root/"selection.json"),decimal_places=list(decimals),seeds=results))
    pd.DataFrame([dict(seed=row["seed"],stage=name,**{key:value for key,value in measured.items()
        if key not in {"rounded","per_split"}}) for row in results for name,measured in row["stages"].items()]).to_csv(
        output/"comparison.csv",index=False)
    report(output,results,decimals)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=ROOT/"data")
    parser.add_argument("--model-root",type=Path,default=ROOT/"outputs")
    parser.add_argument("--output-dir",type=Path,default=ROOT/"outputs/encoder_uniqueness")
    parser.add_argument("--seeds",type=int,nargs="+",default=[42,43,44])
    parser.add_argument("--decimals",type=int,nargs="+",default=[3,2,1])
    args = parser.parse_args()
    run_audit(args.data_dir,args.model_root,args.output_dir,seeds=tuple(args.seeds),decimals=tuple(args.decimals))


if __name__ == "__main__":
    main()

"""Three frozen VQ fits followed by label-free pre-pooling combination counts."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.stints_unfiltered_bce import train as base
from . import train


SEEDS = (42,43,44)
DATA = base.ROOT/"data"
PARENTS = base.ROOT/"outputs"
OUTPUT = train.EXPERIMENT/"outputs/vq32"


def parent_path(model_root,selection,seed):
    path = model_root/selection["selected_configuration"]/f"seed_{seed}"
    if base.digest(path/"best.pt") != selection["checkpoint_sha256"][str(seed)]:
        raise ValueError("Previously selected baseline checkpoint changed")
    return path


def fit_one(root,data_dir,parents,config,seed):
    selection = base.read_json(parents/"selection.json")
    directory = data_dir/f"seed_{seed}"
    output = root/f"seed_{seed}"
    values = config | dict(seed=seed)
    parent = parent_path(parents,selection,seed)
    if (output/"metrics.json").exists():
        saved = base.read_json(output/"config.json")
        if (saved["training"] != values or saved["input_sha256"] != base.provenance(directory)
                or saved["parent_checkpoint_sha256"] != base.digest(parent/"best.pt")):
            raise ValueError("Completed VQ fit differs from requested inputs or initialization")
    else:
        train.run(directory,output,parent,values)


def freeze(root,data_dir,parents,config):
    selection = base.read_json(parents/"selection.json")
    if {p.parent.name for p in root.glob("seed_*/metrics.json")} != {f"seed_{seed}" for seed in SEEDS}:
        raise ValueError("Complete all three VQ fits before test evaluation")
    files = {str(parents/"selection.json"):base.digest(parents/"selection.json")}
    for seed in SEEDS:
        output = root/f"seed_{seed}"
        saved = base.read_json(output/"config.json")
        metrics = base.read_json(output/"metrics.json")
        parent = parent_path(parents,selection,seed)
        if (saved["training"] != (config | dict(seed=seed))
                or saved["input_sha256"] != base.provenance(data_dir/f"seed_{seed}")
                or saved["parent_checkpoint_sha256"] != base.digest(parent/"best.pt")
                or saved.get("profile_count") != config["num_prototypes"] or saved.get("uses_player_ids") is not False
                or saved.get("uses_fixed_player_statistics") is not True
                or saved.get("test_used_during_training") is not False
                or saved.get("checkpoint_metric") != "dev_bce"
                or not isinstance(metrics.get("best_epoch"),int)
                or not isinstance(metrics.get("test_evaluated"),bool)):
            raise ValueError("VQ fit provenance or completion metadata differs")
        for path in (output/"best.pt",output/"config.json",parent/"best.pt"):
            files[str(path)] = base.digest(path)
    path = root/"frozen_models.json"
    if path.exists():
        if base.read_json(path)["files_sha256"] != files:
            raise ValueError("Frozen VQ study files changed")
    else:
        base.write_json(path,dict(runs=3,files_sha256=files,selection=f"per-fit dev BCE, all{config['num_prototypes']}codesoccupied",
            all_models_frozen_before_test=True))


def run(output_dir=None,data_dir=DATA,parent_model_root=PARENTS,config=None,*,parallel=True,evaluate_test=True):
    config = train.configuration(config)
    if output_dir is None:
        output_dir = train.EXPERIMENT/f"outputs/vq{config['num_prototypes']}"
    root,data_dir,parents = [Path(path).resolve() for path in (output_dir,data_dir,parent_model_root)]
    selection_path = parents/"selection.json"
    selection = base.read_json(selection_path)
    if not set(SEEDS).issubset(selection["seeds"]):
        raise ValueError("Missing matching frozen baseline seeds")
    matrix = dict(config=config,seeds=list(SEEDS),expected_runs=3,data_dir=str(data_dir),
        parent_model_root=str(parents),baseline_selection_sha256=base.digest(selection_path),
        profile_count=config["num_prototypes"],profile_width=32,source_stints_filtered=False,scope="before team pooling",
        test_requested=evaluate_test)
    if root == parents or parents.is_relative_to(root) or root == data_dir or root.is_relative_to(data_dir) or data_dir.is_relative_to(root):
        raise ValueError("Keep study outputs separate from source data and parent checkpoints")
    root.mkdir(parents=True,exist_ok=True)
    if (root/"matrix.json").exists():
        old = base.read_json(root/"matrix.json")
        if {k:v for k,v in old.items() if k!="test_requested"} != {k:v for k,v in matrix.items() if k!="test_requested"}:
            raise ValueError("VQ study configuration differs")
        matrix["test_requested"] = bool(evaluate_test or old.get("test_requested"))
    base.write_json(root/"matrix.json",matrix)
    if parallel:
        workers = []
        try:
            for seed in SEEDS:
                log = (root/f"seed_{seed}_training.log").open("a")
                process = subprocess.Popen([sys.executable,"-u","-m","experiments.stints_vector_quantized.run",
                    "--worker",str(seed),"--output-dir",str(root)],cwd=base.ROOT.parents[1],stdout=log,stderr=subprocess.STDOUT)
                workers.append((process,log))
            previous = -1
            while any(process.poll() is None for process,_ in workers):
                count = len(list(root.glob("seed_*/metrics.json")))
                if count != previous:
                    print(f"Completed VQ fits: {count}/3",flush=True)
                    previous = count
                if any(process.poll() not in (0,None) for process,_ in workers):
                    raise RuntimeError("VQ worker failed; inspect its training log")
                time.sleep(1)
            if any(process.returncode != 0 for process,_ in workers):
                raise RuntimeError("VQ worker failed")
        finally:
            for process,log in workers:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
                log.close()
    else:
        for seed in SEEDS:
            fit_one(root,data_dir,parents,config,seed)
    freeze(root,data_dir,parents,config)
    from .audit import audit_run
    for seed in SEEDS:
        output = root/f"seed_{seed}"
        # No label reads or pooling occur in this audit, even for held-out inputs.
        combinations = audit_run(data_dir/f"seed_{seed}",output)
        base.write_json(output/"combinations.json",combinations)
        print(f"seed={seed}: {combinations['original_unique_stints']:,} → "
              f"{combinations['unique_stints']:,} unique matchups; "
              f"{combinations['distinct_quantized_vectors']}/{config['num_prototypes']} player vectors",flush=True)
    if evaluate_test:
        for seed in SEEDS:
            output = root/f"seed_{seed}"
            if not base.read_json(output/"metrics.json")["test_evaluated"]:
                train.evaluate_test(data_dir/f"seed_{seed}",output)
        freeze(root,data_dir,parents,config)
    from .report import run as report
    return report(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--data-dir",type=Path,default=DATA)
    parser.add_argument("--parent-model-root",type=Path,default=PARENTS)
    parser.add_argument("--epochs",type=int,default=100)
    parser.add_argument("--num-prototypes",type=int,default=32)
    parser.add_argument("--sequential",action="store_true")
    parser.add_argument("--no-test",action="store_true")
    parser.add_argument("--worker",type=int,choices=list(SEEDS))
    args = parser.parse_args()
    if args.worker is not None:
        if args.output_dir is None:
            parser.error("--worker requires --output-dir")
        matrix = base.read_json(args.output_dir/"matrix.json")
        fit_one(args.output_dir.resolve(),Path(matrix["data_dir"]),Path(matrix["parent_model_root"]),matrix["config"],args.worker)
    else:
        result = run(args.output_dir,args.data_dir,args.parent_model_root,
                     dict(epochs=args.epochs,num_prototypes=args.num_prototypes),
                     parallel=not args.sequential,evaluate_test=not args.no_test)
        print({k:v for k,v in result.items() if isinstance(v,(str,int))})


if __name__ == "__main__":
    main()
